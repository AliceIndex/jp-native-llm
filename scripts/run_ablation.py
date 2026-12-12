"""Ablation study runner and automatic Markdown/JSON report generator."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Tuple

import torch

from scripts.eval_zero_pronoun import eval_proposed, load_benchmark_data
from scripts.train_compare import (
    evaluate_proposed,
    load_config,
    set_seed,
    stream_texts,
)
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


@dataclass(frozen=True)
class AblationCondition:
    """Definition of a single ablation experiment condition."""

    key: str
    label: str
    description: str
    use_ortho_reg: bool
    use_asymmetric_rope: bool
    use_pointer_copy: bool


ABLATION_CONDITIONS: Tuple[AblationCondition, ...] = (
    AblationCondition(
        key="full",
        label="Full Proposed (`full`)",
        description="全提案機構を有効化（直交正則化 + 非対称RoPE + 文脈内Pointer）",
        use_ortho_reg=True,
        use_asymmetric_rope=True,
        use_pointer_copy=True,
    ),
    AblationCondition(
        key="no_ortho",
        label="w/o Orthogonal Reg (`no_ortho`)",
        description="空間間の直交正則化ロスを無効化（`use_ortho_reg=False`）",
        use_ortho_reg=False,
        use_asymmetric_rope=True,
        use_pointer_copy=True,
    ),
    AblationCondition(
        key="sym_rope",
        label="w/o Asymmetric RoPE (`sym_rope`)",
        description="非対称RoPEを無効化し、全次元に標準対称RoPEを適用（`use_asymmetric_rope=False`）",
        use_ortho_reg=True,
        use_asymmetric_rope=False,
        use_pointer_copy=True,
    ),
    AblationCondition(
        key="no_pointer",
        label="w/o Pointer Copy (`no_pointer`)",
        description="文脈内Pointer機構をバイパスし、LM Headのみで`<SUBJ>`を予測（`use_pointer_copy=False`）",
        use_ortho_reg=True,
        use_asymmetric_rope=True,
        use_pointer_copy=False,
    ),
)


def _prepare_corpus_slice(
    cfg: Dict[str, Any],
    steps: int,
    micro_bs: int,
    accum_steps: int,
    warmup_limit: int = 2000,
) -> Tuple[List[str], List[str], List[str]]:
    """Materialize identical validation, warmup, and training texts from the stream."""
    val_texts, train_stream = stream_texts(cfg)
    train_iter = iter(train_stream)

    warmup_docs: List[str] = []
    for _ in range(warmup_limit):
        doc = next(train_iter, None)
        if doc is None:
            break
        warmup_docs.append(doc)

    needed_train_docs = steps * accum_steps * micro_bs
    train_docs: List[str] = []
    for _ in range(needed_train_docs):
        doc = next(train_iter, None)
        if doc is None:
            break
        train_docs.append(doc)

    if not train_docs:
        raise RuntimeError("No training documents could be retrieved from the corpus stream.")

    return val_texts, warmup_docs, train_docs


def _run_single_condition(
    cond: AblationCondition,
    cfg: Dict[str, Any],
    steps: int,
    seed: int,
    val_texts: List[str],
    warmup_docs: List[str],
    train_docs: List[str],
    zp_cases: List[Dict[str, Any]],
    nc_pairs: List[Dict[str, str]],
    device: torch.device,
) -> Dict[str, Any]:
    """Train and evaluate one ablation condition, then free model/optimizer memory."""
    set_seed(seed)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    tok_cfg = cfg["tokenizer"]
    loss_cfg = cfg["loss"]

    micro_bs = int(train_cfg["micro_batch_size"])
    accum_steps = int(train_cfg["grad_accum_steps"])
    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = int(tok_cfg["max_vocab_size"])
    hidden_size = int(model_cfg["hidden_size"])

    vocab_path = tok_cfg.get("vocab_path")
    if vocab_path and Path(vocab_path).exists():
        tokenizer = ProposedIMETokenizer(
            max_vocab_size=vocab_size,
            split_mode=str(tok_cfg["split_mode"]),
            vocab_path=str(vocab_path),
        )
    else:
        tokenizer = ProposedIMETokenizer(
            max_vocab_size=vocab_size,
            split_mode=str(tok_cfg["split_mode"]),
            freeze_vocab=False,
        )
        for vt in val_texts:
            tokenizer.encode_single(vt, max_len=max_seq_len)
        for doc in warmup_docs:
            tokenizer.encode_single(doc, max_len=max_seq_len)

    model = ProposedJapaneseLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        ffn_size=int(model_cfg["ffn_size"]),
        fact_ratio=float(model_cfg["fact_ratio"]),
        social_ratio=float(model_cfg["social_ratio"]),
        modality_ratio=float(model_cfg["modality_ratio"]),
        theta_fact=float(model_cfg["theta_fact"]),
        theta_social=float(model_cfg["theta_social"]),
        use_ortho_reg=cond.use_ortho_reg,
        use_asymmetric_rope=cond.use_asymmetric_rope,
        use_pointer_copy=cond.use_pointer_copy,
    ).to(device)

    criterion = JapaneseCompositeLoss(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        lambda_ortho=float(loss_cfg["lambda_ortho"]),
        lambda_subj=float(loss_cfg["lambda_subj"]),
        use_ortho_reg=cond.use_ortho_reg,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    log_interval = max(1, min(50, steps // 5)) if steps >= 5 else 1
    start_time = time.time()
    model.train()
    doc_cursor = 0
    num_docs = len(train_docs)
    final_train_loss = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(accum_steps):
            batch_texts: List[str] = []
            for _ in range(micro_bs):
                batch_texts.append(train_docs[doc_cursor % num_docs])
                doc_cursor += 1

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                batch = tokenizer.batch_encode(
                    batch_texts, max_len=max_seq_len, device=device, is_training=True
                )
                out = model(batch)
                loss_dict = criterion(
                    out.logits,
                    out.hidden_states,
                    batch.input_ids,
                    arg_targets=batch.arg_targets,
                    arg_logits=out.arg_logits,
                    arg_positions=out.arg_positions,
                )
                loss = loss_dict["loss"] / accum_steps

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
        optimizer.step()
        final_train_loss = step_loss

        if step % log_interval == 0 or step == steps:
            elapsed = time.time() - start_time
            print(
                f"[{cond.key}] step={step}/{steps} train_loss={final_train_loss:.4f} elapsed={elapsed:.1f}s"
            )

    val_loss, val_bpc = evaluate_proposed(
        model, tokenizer, val_texts, max_seq_len, micro_bs, device
    )
    tokenizer.freeze_vocab = True
    eval_metrics = eval_proposed(model, tokenizer, zp_cases, nc_pairs, device)
    elapsed_sec = round(time.time() - start_time, 2)
    val_ppl = round(math.exp(min(val_loss, 20.0)), 4)

    result: Dict[str, Any] = {
        "key": cond.key,
        "label": cond.label,
        "description": cond.description,
        "flags": {
            "use_ortho_reg": cond.use_ortho_reg,
            "use_asymmetric_rope": cond.use_asymmetric_rope,
            "use_pointer_copy": cond.use_pointer_copy,
        },
        "zero_pronoun_accuracy": float(eval_metrics["zero_pronoun_accuracy"]),
        "zero_pronoun_seq_accuracy": float(eval_metrics["zero_pronoun_seq_accuracy"]),
        "sim_v_fact": float(eval_metrics["sim_v_fact"]),
        "sim_v_social_modality": float(eval_metrics["sim_v_social_modality"]),
        "disentanglement_gap": float(eval_metrics["disentanglement_gap"]),
        "train_loss": round(final_train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_bpc": round(val_bpc, 4),
        "val_ppl": val_ppl,
        "elapsed_sec": elapsed_sec,
    }

    del model, optimizer, criterion
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def compute_deltas(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate each condition with deltas relative to the 'full' baseline condition."""
    full_row = next((r for r in results if r["key"] == "full"), results[0])
    full_acc = full_row["zero_pronoun_accuracy"]
    full_gap = full_row["disentanglement_gap"]

    annotated: List[Dict[str, Any]] = []
    for row in results:
        item = dict(row)
        item["delta_accuracy"] = round(row["zero_pronoun_accuracy"] - full_acc, 4)
        item["delta_gap"] = round(row["disentanglement_gap"] - full_gap, 4)
        annotated.append(item)
    return annotated


def _fmt_delta(val: float, is_full: bool) -> str:
    if is_full:
        return "0.0000 (ref)"
    return f"{val:+.4f}"


def generate_markdown_report(
    results: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> str:
    """Build the Markdown ablation report matching the repository's report style."""
    annotated = compute_deltas(results)
    full_row = next((r for r in annotated if r["key"] == "full"), annotated[0])
    ablated = [r for r in annotated if r["key"] != "full"]

    # Identify largest negative impacts (or smallest if positive) for accuracy and gap
    acc_most_impacted = min(ablated, key=lambda r: r["delta_accuracy"]) if ablated else full_row
    gap_most_impacted = min(ablated, key=lambda r: r["delta_gap"]) if ablated else full_row

    datasets_desc = "\n".join(
        f"  - `{d['name']}`: **{int(round(d['prob'] * 100))}%**"
        for d in metadata["datasets"]
    )

    lines: List[str] = [
        "# 日本語ネイティブLLMアーキテクチャ 第3回実験レポート：アブレーション実験（要素別寄与度の定量検証）",
        "",
        f"- **実験環境**: {metadata['platform']} / PyTorch {metadata['torch_version']} / {metadata['device_name']}",
        f"- **実行日時**: {metadata['timestamp']}",
        "- **学習データセット（混合ストリーム）**:",
        datasets_desc,
        f"- **評価ベンチマーク**: `{metadata['benchmark_path']}`",
        f"- **共通ハイパーパラメータ**: Steps = **{metadata['steps']}** / Seed = **{metadata['seed']}** / "
        f"次元配分 = `V_fact: {metadata['d_fact']} / V_social: {metadata['d_social']} / V_modality: {metadata['d_modality']}` "
        f"（計 {metadata['hidden_size']}次元）",
        "",
        "---",
        "",
        "## 1. 実験概要",
        "",
        "本実験では、提案モデル（3空間分離Transformer・非対称RoPE・`V_social` 節末Pointer機構）を構成する各コンポーネントの寄与度を定量的に切り分けるため、同一のランダムシード・同一の混合コーパスストリーム・同一ステップ数の条件下で4パターンのアブレーション比較を実施した。",
        "",
        "### 検証条件（4パターン）",
        "",
    ]

    for idx, r in enumerate(annotated, start=1):
        lines.append(f"{idx}. **{r['label']}**: {r['description']}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 定量比較テーブル",
            "",
            "| 条件名 | `zero_pronoun_accuracy` | `Δ Accuracy` | `disentanglement_gap` | `Δ Gap` | `Train Loss` | `Val Loss` | `Val BPC` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for r in annotated:
        is_full = r["key"] == "full"
        lines.append(
            f"| **{r['label']}** | "
            f"{r['zero_pronoun_accuracy']:.4f} | "
            f"{_fmt_delta(r['delta_accuracy'], is_full)} | "
            f"{r['disentanglement_gap']:.4f} | "
            f"{_fmt_delta(r['delta_gap'], is_full)} | "
            f"{r['train_loss']:.4f} | "
            f"{r['val_loss']:.4f} | "
            f"{r['val_bpc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. コンポーネント別寄与度分析（自動サマリー）",
            "",
            f"- **ゼロ代名詞復元（`zero_pronoun_accuracy`）への最大寄与コンポーネント**: "
            f"**{acc_most_impacted['label']}**（Full比 `{acc_most_impacted['delta_accuracy']:+.4f}`、"
            f"`{full_row['zero_pronoun_accuracy']:.4f} → {acc_most_impacted['zero_pronoun_accuracy']:.4f}`）",
            f"- **3空間の表現分離（`disentanglement_gap`）への最大寄与コンポーネント**: "
            f"**{gap_most_impacted['label']}**（Full比 `{gap_most_impacted['delta_gap']:+.4f}`、"
            f"`{full_row['disentanglement_gap']:.4f} → {gap_most_impacted['disentanglement_gap']:.4f}`）",
            "",
            "### 各機構の定量的インパクト詳細",
            "",
        ]
    )

    for r in ablated:
        acc_dir = "低下" if r["delta_accuracy"] < 0 else ("向上" if r["delta_accuracy"] > 0 else "変化なし")
        gap_dir = "低下" if r["delta_gap"] < 0 else ("拡大" if r["delta_gap"] > 0 else "変化なし")
        lines.append(
            f"- **{r['label']}**: "
            f"`zero_pronoun_accuracy` は `{r['delta_accuracy']:+.4f}`（{acc_dir}）、"
            f"`disentanglement_gap` は `{r['delta_gap']:+.4f}`（{gap_dir}）、"
            f"`Train Loss` は `{r['train_loss']:.4f}`（Full: `{full_row['train_loss']:.4f}`）となった。"
        )

    lines.append("")
    return "\n".join(lines)


def save_ablation_outputs(
    results: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    md_output_path: str,
    json_output_path: str,
) -> Tuple[Path, Path]:
    """Write Markdown report and raw JSON results to disk."""
    annotated = compute_deltas(results)
    md_text = generate_markdown_report(annotated, metadata)

    md_path = Path(md_output_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    json_path = Path(json_output_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "results": annotated,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way ablation study and generate report.")
    parser.add_argument("--steps", type=int, default=500, help="Training steps per condition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default="reports/03_ablation_study_report.md",
        help="Output Markdown report path",
    )
    parser.add_argument(
        "--json_output",
        type=str,
        default="reports/03_ablation_results.json",
        help="Output JSON results path",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/proposed_135m.yaml",
        help="Base model/training YAML config",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="data/eval_benchmark_ja.json",
        help="Evaluation benchmark JSON path",
    )
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    cfg = load_config(args.config)
    cfg["seed"] = int(args.seed)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    micro_bs = int(train_cfg["micro_batch_size"])
    accum_steps = int(train_cfg["grad_accum_steps"])

    print(f"[ablation] Preparing shared stream (steps={args.steps}, seed={args.seed}, device={device})...")
    val_texts, warmup_docs, train_docs = _prepare_corpus_slice(
        cfg, steps=args.steps, micro_bs=micro_bs, accum_steps=accum_steps
    )
    zp_cases, nc_pairs, bench_src = load_benchmark_data(args.benchmark)

    results: List[Dict[str, Any]] = []
    for cond in ABLATION_CONDITIONS:
        print(f"\n=== Running Ablation Condition: {cond.label} ===")
        res = _run_single_condition(
            cond=cond,
            cfg=cfg,
            steps=args.steps,
            seed=args.seed,
            val_texts=val_texts,
            warmup_docs=warmup_docs,
            train_docs=train_docs,
            zp_cases=zp_cases,
            nc_pairs=nc_pairs,
            device=device,
        )
        results.append(res)

    hidden_size = int(model_cfg["hidden_size"])
    d_fact = int(hidden_size * float(model_cfg["fact_ratio"]))
    d_social = int(hidden_size * float(model_cfg["social_ratio"]))
    d_modality = hidden_size - d_fact - d_social

    metadata: Dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": f"{platform.system()} {platform.release()}",
        "torch_version": torch.__version__,
        "device_name": device_name,
        "steps": int(args.steps),
        "seed": int(args.seed),
        "config_path": args.config,
        "benchmark_path": bench_src,
        "datasets": cfg.get("data", {}).get("datasets", []),
        "hidden_size": hidden_size,
        "d_fact": d_fact,
        "d_social": d_social,
        "d_modality": d_modality,
    }

    md_path, json_path = save_ablation_outputs(
        results=results,
        metadata=metadata,
        md_output_path=args.output,
        json_output_path=args.json_output,
    )
    print(f"\n[ablation] Saved Markdown report to {md_path}")
    print(f"[ablation] Saved JSON results to {json_path}")


if __name__ == "__main__":
    main()
