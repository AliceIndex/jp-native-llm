"""Colab/GPU scale-up training, checkpoint/resume, crossover tracking, and curve plotting."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import platform
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
class AmpConfig:
    """Mixed-precision configuration selected for the active device."""

    enabled: bool
    dtype: torch.dtype
    use_scaler: bool
    label: str


@dataclass(frozen=True)
class ScaleupCondition:
    """Model condition definition for scale-up comparison."""

    key: str
    label: str
    use_ortho_reg: bool
    use_asymmetric_rope: bool
    use_pointer_copy: bool


CONDITIONS: Dict[str, ScaleupCondition] = {
    "full": ScaleupCondition(
        key="full",
        label="Full Proposed (`full`)",
        use_ortho_reg=True,
        use_asymmetric_rope=True,
        use_pointer_copy=True,
    ),
    "hybrid": ScaleupCondition(
        key="hybrid",
        label="Hybrid Asymmetric RoPE (`hybrid`)",
        use_ortho_reg=True,
        use_asymmetric_rope=True,
        use_pointer_copy=True,
    ),
    "sym_rope": ScaleupCondition(
        key="sym_rope",
        label="w/o Asymmetric RoPE (`sym_rope`)",
        use_ortho_reg=True,
        use_asymmetric_rope=False,
        use_pointer_copy=True,
    ),
}


def select_amp_config(
    device: torch.device,
    bf16_supported_override: Optional[bool] = None,
) -> AmpConfig:
    """Auto-select bfloat16 (A100/L4) or float16+GradScaler (T4) or float32 (CPU)."""
    if device.type != "cuda":
        return AmpConfig(enabled=False, dtype=torch.float32, use_scaler=False, label="float32 (CPU)")

    bf16_ok = (
        bf16_supported_override
        if bf16_supported_override is not None
        else bool(torch.cuda.is_bf16_supported())
    )
    if bf16_ok:
        return AmpConfig(enabled=True, dtype=torch.bfloat16, use_scaler=False, label="bfloat16")
    return AmpConfig(
        enabled=True,
        dtype=torch.float16,
        use_scaler=True,
        label="float16 + GradScaler",
    )


def _create_grad_scaler(enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a Cosine Annealing LR scheduler with linear warmup."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(max(float(current_step - warmup_steps) / float(decay_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def find_latest_checkpoint(cond_ckpt_dir: Path) -> Optional[Path]:
    """Return the highest-step checkpoint file in cond_ckpt_dir, if any."""
    if not cond_ckpt_dir.exists():
        return None
    best_step = -1
    best_path: Optional[Path] = None
    for p in cond_ckpt_dir.glob("checkpoint_step*.pt"):
        match = re.search(r"checkpoint_step(\d+)\.pt$", p.name)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_path = p
    return best_path


def save_checkpoint(
    cond_ckpt_dir: Path,
    step: int,
    model: ProposedJapaneseLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    tokenizer: ProposedIMETokenizer,
    cfg: Dict[str, Any],
) -> Path:
    """Persist full training state and tokenizer vocabulary for seamless resume."""
    cond_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cond_ckpt_dir / f"checkpoint_step{step}.pt"
    tokenizer.save_vocab(str(cond_ckpt_dir / "vocab.json"))
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": _capture_rng_state(),
            "config": cfg,
        },
        ckpt_path,
    )
    return ckpt_path


def load_checkpoint(
    ckpt_path: Path,
    model: ProposedJapaneseLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    device: torch.device,
) -> int:
    """Restore model, optimizer, scheduler, scaler, and RNG states from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    _restore_rng_state(ckpt.get("rng_state"))
    return int(ckpt["step"])


def load_metrics_history(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def save_metrics_history(path: Path, history: Dict[str, List[Dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_stream_iterator(
    cfg: Dict[str, Any],
    warmup_limit: int = 2000,
) -> Tuple[List[str], List[str], Any]:
    val_texts, train_stream = stream_texts(cfg)
    train_iter = iter(train_stream)
    warmup_docs: List[str] = []
    for _ in range(warmup_limit):
        doc = next(train_iter, None)
        if doc is None:
            break
        warmup_docs.append(doc)
    return val_texts, warmup_docs, train_iter


def _run_condition_scaleup(
    cond: ScaleupCondition,
    cfg: Dict[str, Any],
    steps: int,
    eval_interval: int,
    save_interval: int,
    micro_bs: int,
    accum_steps: int,
    warmup_ratio: float,
    seed: int,
    checkpoint_dir: Path,
    resume: bool,
    history_path: Path,
    history: Dict[str, List[Dict[str, Any]]],
    zp_cases: List[Dict[str, Any]],
    nc_pairs: List[Dict[str, str]],
    device: torch.device,
    amp_cfg: AmpConfig,
) -> List[Dict[str, Any]]:
    """Train one condition with periodic evaluation, checkpointing, and resume support."""
    set_seed(seed)
    model_cfg = cfg["model"]
    tok_cfg = cfg["tokenizer"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]

    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = int(tok_cfg["max_vocab_size"])
    hidden_size = int(model_cfg["hidden_size"])

    cond_ckpt_dir = checkpoint_dir / cond.key
    latest_ckpt = find_latest_checkpoint(cond_ckpt_dir) if resume else None
    vocab_file = cond_ckpt_dir / "vocab.json"

    val_texts, warmup_docs, train_iter = _build_stream_iterator(cfg)

    fixed_vocab_path = tok_cfg.get("vocab_path")
    if fixed_vocab_path and Path(fixed_vocab_path).exists():
        tokenizer = ProposedIMETokenizer(
            max_vocab_size=vocab_size,
            split_mode=str(tok_cfg["split_mode"]),
            vocab_path=str(fixed_vocab_path),
        )
    elif latest_ckpt is not None and vocab_file.exists():
        tokenizer = ProposedIMETokenizer.load_vocab(
            str(vocab_file), freeze_vocab=False, expected_vocab_size=vocab_size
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
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_steps=steps, warmup_ratio=warmup_ratio
    )
    scaler = _create_grad_scaler(enabled=amp_cfg.use_scaler)

    start_step = 0
    if latest_ckpt is not None:
        start_step = load_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler, device)
        print(f"[{cond.key}] Resumed from {latest_ckpt} at step {start_step}/{steps}")
        docs_to_skip = start_step * accum_steps * micro_bs
        for _ in range(docs_to_skip):
            if next(train_iter, None) is None:
                break
    else:
        history[cond.key] = []

    cond_history = [r for r in history.get(cond.key, []) if int(r["step"]) <= start_step]
    history[cond.key] = cond_history

    if start_step >= steps:
        print(f"[{cond.key}] Already completed {start_step}/{steps} steps.")
        del model, optimizer, scheduler, criterion
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cond_history

    start_time = time.time()
    model.train()

    for step in range(start_step + 1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(accum_steps):
            batch_texts: List[str] = []
            for _ in range(micro_bs):
                doc = next(train_iter, None)
                if doc is None:
                    _, _, train_iter = _build_stream_iterator(cfg)
                    doc = next(train_iter)
                batch_texts.append(doc)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_cfg.dtype,
                enabled=amp_cfg.enabled,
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

            if amp_cfg.use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if amp_cfg.use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
            optimizer.step()

        scheduler.step()

        if step % eval_interval == 0 or step == steps:
            val_loss, val_bpc = evaluate_proposed(
                model, tokenizer, val_texts, max_seq_len, micro_bs, device
            )
            tokenizer.freeze_vocab = True
            eval_metrics = eval_proposed(model, tokenizer, zp_cases, nc_pairs, device)
            tokenizer.freeze_vocab = False
            model.train()

            val_ppl = round(math.exp(min(val_loss, 20.0)), 4)
            current_lr = float(optimizer.param_groups[0]["lr"])
            elapsed = round(time.time() - start_time, 2)

            row = {
                "condition": cond.key,
                "step": step,
                "lr": round(current_lr, 8),
                "train_loss": round(step_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_bpc": round(val_bpc, 4),
                "val_ppl": val_ppl,
                "zero_pronoun_accuracy": float(eval_metrics["zero_pronoun_accuracy"]),
                "zero_pronoun_seq_accuracy": float(eval_metrics["zero_pronoun_seq_accuracy"]),
                "sim_v_fact": float(eval_metrics["sim_v_fact"]),
                "sim_v_social_modality": float(eval_metrics["sim_v_social_modality"]),
                "disentanglement_gap": float(eval_metrics["disentanglement_gap"]),
                "elapsed_sec": elapsed,
            }
            cond_history.append(row)
            history[cond.key] = cond_history
            save_metrics_history(history_path, history)
            print(
                f"[{cond.key}] step={step}/{steps} lr={current_lr:.2e} "
                f"train_loss={step_loss:.4f} val_ppl={val_ppl:.2f} "
                f"zp_acc={row['zero_pronoun_accuracy']:.4f} "
                f"gap={row['disentanglement_gap']:.4f}"
            )

        if step % save_interval == 0 or step == steps:
            ckpt_path = save_checkpoint(
                cond_ckpt_dir, step, model, optimizer, scheduler, scaler, tokenizer, cfg
            )
            print(f"[{cond.key}] Saved checkpoint: {ckpt_path}")

    del model, optimizer, scheduler, criterion
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return cond_history


def generate_scaleup_plot(
    history: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Plot val_ppl, zero_pronoun accuracy, and disentanglement_gap curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    styles = {
        "full": {"label": "Full Proposed", "color": "#1f77b4", "marker": "o"},
        "hybrid": {"label": "Hybrid Asymmetric RoPE", "color": "#2ca02c", "marker": "^"},
        "sym_rope": {"label": "w/o Asymmetric RoPE (sym_rope)", "color": "#d62728", "marker": "s"},
    }

    for key, rows in history.items():
        if not rows:
            continue
        st = styles.get(key, {"label": key, "color": None, "marker": "^"})
        steps = [r["step"] for r in rows]
        axes[0].plot(
            steps, [r["val_ppl"] for r in rows], marker=st["marker"], color=st["color"], label=st["label"]
        )
        axes[1].plot(
            steps,
            [r["zero_pronoun_accuracy"] for r in rows],
            marker=st["marker"],
            color=st["color"],
            linestyle="-",
            label=f"{st['label']} (Slot)",
        )
        axes[1].plot(
            steps,
            [r["zero_pronoun_seq_accuracy"] for r in rows],
            marker=st["marker"],
            color=st["color"],
            linestyle="--",
            alpha=0.7,
            label=f"{st['label']} (Seq)",
        )
        axes[2].plot(
            steps,
            [r["disentanglement_gap"] for r in rows],
            marker=st["marker"],
            color=st["color"],
            label=st["label"],
        )

    axes[0].set_title("Validation Perplexity (val_ppl)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("PPL (lower is better)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Zero-Pronoun Accuracy")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Accuracy (higher is better)")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("3-Subspace Disentanglement Gap")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Gap (higher is better)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def analyze_crossovers(
    full_rows: List[Dict[str, Any]],
    sym_rows: List[Dict[str, Any]],
) -> Dict[str, Optional[int]]:
    """Detect the first step where Full Proposed surpasses sym_rope on key metrics."""
    sym_by_step = {int(r["step"]): r for r in sym_rows}
    ppl_crossover: Optional[int] = None
    acc_crossover: Optional[int] = None
    seq_crossover: Optional[int] = None

    for r in full_rows:
        step = int(r["step"])
        sr = sym_by_step.get(step)
        if sr is None:
            continue
        if ppl_crossover is None and r["val_ppl"] < sr["val_ppl"]:
            ppl_crossover = step
        if acc_crossover is None and r["zero_pronoun_accuracy"] > sr["zero_pronoun_accuracy"]:
            acc_crossover = step
        if seq_crossover is None and r["zero_pronoun_seq_accuracy"] > sr["zero_pronoun_seq_accuracy"]:
            seq_crossover = step

    return {
        "val_ppl_crossover_step": ppl_crossover,
        "zero_pronoun_accuracy_crossover_step": acc_crossover,
        "zero_pronoun_seq_accuracy_crossover_step": seq_crossover,
    }


def generate_scaleup_report(
    history: Dict[str, List[Dict[str, Any]]],
    metadata: Dict[str, Any],
    output_path: Path,
    plot_path: Path,
) -> Path:
    """Generate the Markdown report summarizing scale-up curves and crossovers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    full_rows = history.get("full", [])
    sym_rows = history.get("sym_rope", [])

    lines: List[str] = [
        "# 日本語ネイティブLLMアーキテクチャ 第4回実験レポート：スケールアップ学習と収束逆転（Crossover）検証",
        "",
        f"- **実験環境**: {metadata['platform']} / PyTorch {metadata['torch_version']} / {metadata['device_name']} (`{metadata['amp_label']}`)",
        f"- **実行日時**: {metadata['timestamp']}",
        f"- **学習設定**: Steps = **{metadata['steps']}** / Eval Interval = **{metadata['eval_interval']}** / "
        f"Micro BS = **{metadata['micro_batch_size']}** / Grad Accum = **{metadata['grad_accum_steps']}** / "
        f"Warmup = **{metadata['warmup_ratio']:.0%}** (Cosine Annealing) / Seed = **{metadata['seed']}**",
        f"- **評価ベンチマーク**: `{metadata['benchmark_path']}`",
        "",
        "---",
        "",
        "## 1. 最終ステップ & ベストステップ比較サマリー",
        "",
        "### 1.1 最終ステップのスコア",
        "",
        "| 条件名 | Final Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    ordered_keys = [k for k in ("full", "hybrid", "sym_rope") if k in history] + [
        k for k in history if k not in ("full", "hybrid", "sym_rope")
    ]
    for key in ordered_keys:
        rows = history.get(key, [])
        if not rows:
            continue
        last = rows[-1]
        label = CONDITIONS[key].label if key in CONDITIONS else key
        lines.append(
            f"| **{label}** | {last['step']} | {last['val_ppl']:.2f} | {last['val_bpc']:.4f} | "
            f"{last['zero_pronoun_accuracy']:.4f} | {last['zero_pronoun_seq_accuracy']:.4f} | "
            f"{last['disentanglement_gap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 1.2 ベストステップのスコア（`checkpoint_best.pt`：`zp_acc` 優先＋`disentanglement_gap` タイブレーク）",
            "",
            "| 条件名 | Best Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for key in ordered_keys:
        rows = history.get(key, [])
        if not rows:
            continue
        best = max(rows, key=lambda r: (r["zero_pronoun_accuracy"], r["disentanglement_gap"]))
        label = CONDITIONS[key].label if key in CONDITIONS else key
        lines.append(
            f"| **{label}** | {best['step']} | {best['val_ppl']:.2f} | {best['val_bpc']:.4f} | "
            f"{best['zero_pronoun_accuracy']:.4f} | {best['zero_pronoun_seq_accuracy']:.4f} | "
            f"{best['disentanglement_gap']:.4f} |"
        )

    lines.extend(["", "---", "", "## 2. 収束逆転（Crossover）自動判定", ""])

    if full_rows and sym_rows:
        crossovers = analyze_crossovers(full_rows, sym_rows)
        ppl_c = crossovers["val_ppl_crossover_step"]
        acc_c = crossovers["zero_pronoun_accuracy_crossover_step"]
        seq_c = crossovers["zero_pronoun_seq_accuracy_crossover_step"]

        lines.append(
            f"- **`val_ppl` 逆転（Full < sym_rope）**: "
            + (f"**Step {ppl_c}** で `Full Proposed` が `sym_rope` を下回り逆転達成。" if ppl_c else "今回のステップ範囲内では未逆転（`sym_rope` が先行）。")
        )
        lines.append(
            f"- **`zero_pronoun_accuracy` 優位（Full > sym_rope）**: "
            + (f"**Step {acc_c}** 以降で `Full Proposed` が上回った。" if acc_c else "今回のステップ範囲内では `sym_rope` を上回るステップは未観測。")
        )
        lines.append(
            f"- **`zero_pronoun_seq_accuracy` 優位（Full > sym_rope）**: "
            + (f"**Step {seq_c}** 以降で `Full Proposed` が上回った。" if seq_c else "今回のステップ範囲内では `sym_rope` を上回るステップは未観測。")
        )
    else:
        lines.append("- 単一条件のみの実行であるため、2条件間の逆転判定はスキップされました。")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. 学習曲線プロット",
            "",
            f"![Scale-up Learning Curves](./{plot_path.name})",
            "",
            "---",
            "",
            "## 4. ステップ別推移ログ",
            "",
            "| 条件名 | Step | LR | `train_loss` | `val_ppl` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for key in ordered_keys:
        for r in history.get(key, []):
            lines.append(
                f"| `{key}` | {r['step']} | {r['lr']:.2e} | {r['train_loss']:.4f} | "
                f"{r['val_ppl']:.2f} | {r['zero_pronoun_accuracy']:.4f} | "
                f"{r['zero_pronoun_seq_accuracy']:.4f} | {r['disentanglement_gap']:.4f} |"
            )

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale-up training & crossover evaluation.")
    parser.add_argument("--condition", choices=["full", "sym_rope", "both"], default="both")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_dir", type=str, default="outputs/scaleup_checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_report", type=str, default="reports/04_colab_scaleup_report.md")
    parser.add_argument("--output_plot", type=str, default="reports/04_colab_scaleup_curves.png")
    parser.add_argument("--config", type=str, default="configs/proposed_135m.yaml")
    parser.add_argument("--benchmark", type=str, default="data/eval_benchmark_ja.json")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    amp_cfg = select_amp_config(device)
    print(f"[scaleup] Device={device_name} | Precision={amp_cfg.label}")

    cfg = load_config(args.config)
    cfg["seed"] = int(args.seed)
    train_cfg = cfg["training"]

    micro_bs = (
        int(args.micro_batch_size)
        if args.micro_batch_size is not None
        else int(train_cfg["micro_batch_size"])
    )
    accum_steps = (
        int(args.grad_accum_steps)
        if args.grad_accum_steps is not None
        else int(train_cfg["grad_accum_steps"])
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    history_path = checkpoint_dir / "metrics_history.json"
    history = load_metrics_history(history_path) if args.resume else {}

    zp_cases, nc_pairs, bench_src = load_benchmark_data(args.benchmark)
    target_keys = ["full", "sym_rope"] if args.condition == "both" else [args.condition]

    for key in target_keys:
        print(f"\n=== Scale-up Condition: {CONDITIONS[key].label} ===")
        _run_condition_scaleup(
            cond=CONDITIONS[key],
            cfg=cfg,
            steps=args.steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            micro_bs=micro_bs,
            accum_steps=accum_steps,
            warmup_ratio=args.warmup_ratio,
            seed=args.seed,
            checkpoint_dir=checkpoint_dir,
            resume=args.resume,
            history_path=history_path,
            history=history,
            zp_cases=zp_cases,
            nc_pairs=nc_pairs,
            device=device,
            amp_cfg=amp_cfg,
        )

    plot_path = generate_scaleup_plot(history, Path(args.output_plot))
    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": f"{platform.system()} {platform.release()}",
        "torch_version": torch.__version__,
        "device_name": device_name,
        "amp_label": amp_cfg.label,
        "steps": int(args.steps),
        "eval_interval": int(args.eval_interval),
        "micro_batch_size": micro_bs,
        "grad_accum_steps": accum_steps,
        "warmup_ratio": float(args.warmup_ratio),
        "seed": int(args.seed),
        "benchmark_path": bench_src,
    }
    report_path = generate_scaleup_report(history, metadata, Path(args.output_report), plot_path)
    print(f"\n[scaleup] Saved metrics history: {history_path}")
    print(f"[scaleup] Saved curves plot: {plot_path}")
    print(f"[scaleup] Saved Markdown report: {report_path}")


if __name__ == "__main__":
    main()
