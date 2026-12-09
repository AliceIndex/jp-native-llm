"""Streaming training and character-level BPC comparison script (RTX 3060 optimized)."""

import argparse
import csv
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import interleave_datasets, load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import yaml

from src.constants import FIELD_ID, IGNORE_INDEX, PAD_ID, SUBJ_ID
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def compute_bpc(total_nats: float, total_chars: int) -> float:
    """Compute Bits-per-Character (BPC) from total cross-entropy nats and raw character count."""
    if total_chars <= 0:
        raise ValueError(f"total_chars must be positive, got {total_chars}")
    return total_nats / (total_chars * math.log(2.0))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


FALLBACK_DATASETS: List[Dict[str, Any]] = [
    {
        "name": "izumi-lab/wikipedia-ja-20230720",
        "split": "train",
        "text_column": "text",
        "prob": 1.0,
    },
    {
        "name": "globis-university/aozorabunko-clean",
        "split": "train",
        "text_column": "text",
        "prob": 1.0,
    },
]


def _resolve_dataset_entries(ds_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Resolve `data.datasets` list or legacy single-dataset config into a uniform list."""
    if "datasets" in ds_cfg and ds_cfg["datasets"]:
        entries: List[Dict[str, Any]] = []
        raw_list = ds_cfg["datasets"]
        default_prob = 1.0 / len(raw_list)
        for item in raw_list:
            name = item.get("name") or item.get("dataset_name")
            if not name:
                raise ValueError(f"Dataset entry missing 'name': {item}")
            entries.append(
                {
                    "name": str(name),
                    "split": str(item.get("split", "train")),
                    "text_column": str(item.get("text_column", "text")),
                    "prob": float(item.get("prob", default_prob)),
                }
            )
        return entries

    single_name = ds_cfg.get("dataset_name") or ds_cfg.get("name")
    if not single_name:
        raise ValueError("Config must specify either 'data.datasets' or 'dataset.name' / 'dataset_name'.")
    return [
        {
            "name": str(single_name),
            "split": str(ds_cfg.get("split", "train")),
            "text_column": str(ds_cfg.get("text_column", "text")),
            "prob": 1.0,
        }
    ]


def format_dialogue_session(row: Dict[str, Any], text_col: str = "conversations") -> str:
    """Concatenate multi-turn dialogue utterances in chronological order into one session text."""
    turns = row.get(text_col)
    if isinstance(turns, str):
        return turns
    if not isinstance(turns, list):
        return str(turns or "")

    utterances: List[str] = []
    for idx, turn in enumerate(turns):
        if isinstance(turn, dict):
            val = turn.get("value") or turn.get("text") or turn.get("utterance") or ""
        else:
            val = str(turn or "")
        val = val.strip()
        if not val:
            continue
        # Strip roleplay system prompt header in JINIAC/real-persona-chat first turn
        if idx == 0 and val.startswith("あなたはチャットボットです。") and "\n\n" in val:
            val = val.split("\n\n", 1)[1].strip()
        if val:
            utterances.append(val)
    return "\n".join(utterances)


def _load_and_normalize_stream(entry: Dict[str, Any]) -> Any:
    """Load a streaming HF dataset, validate its text column, and normalize schema to 'text'."""
    name = entry["name"]
    split = entry["split"]
    text_col = entry["text_column"]

    try:
        ds = load_dataset(name, split=split, streaming=True)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" in str(exc) and name == "nu-dialogue/real-persona-chat":
            name = "JINIAC/real-persona-chat"
            text_col = "conversations"
            ds = load_dataset(name, split=split, streaming=True)
        else:
            raise

    col_names = getattr(ds, "column_names", None)
    if col_names is not None and text_col not in col_names:
        raise KeyError(f"Column '{text_col}' not found in '{name}' (available: {list(col_names)})")

    # Peek first row to verify stream readability and column presence when column_names is None
    first_row = next(iter(ds))
    if not isinstance(first_row, dict) or text_col not in first_row:
        avail = list(first_row.keys()) if isinstance(first_row, dict) else type(first_row)
        raise KeyError(f"Column '{text_col}' not found in '{name}' (available: {avail})")

    if text_col in ("conversations", "utterances") or isinstance(first_row.get(text_col), list):
        ds = ds.map(lambda row, col=text_col: {"text": format_dialogue_session(row, col)})
        if hasattr(ds, "select_columns"):
            ds = ds.select_columns(["text"])
    elif hasattr(ds, "select_columns"):
        ds = ds.select_columns([text_col])
        if text_col != "text" and hasattr(ds, "rename_column"):
            ds = ds.rename_column(text_col, "text")
    elif text_col != "text" and hasattr(ds, "map"):
        ds = ds.map(lambda row, col=text_col: {"text": row.get(col) or ""})

    return ds


def build_interleaved_stream(cfg: Dict[str, Any]) -> Any:
    """Build an interleaved streaming dataset from config, with automatic fallback."""
    ds_cfg = cfg.get("data") or cfg.get("dataset")
    if not ds_cfg:
        raise KeyError("Config must contain 'data' or 'dataset' section.")

    entries = _resolve_dataset_entries(ds_cfg)
    seed = int(cfg.get("seed", 42))

    loaded_streams: List[Any] = []
    loaded_probs: List[float] = []
    for entry in entries:
        try:
            stream = _load_and_normalize_stream(entry)
            loaded_streams.append(stream)
            loaded_probs.append(max(float(entry["prob"]), 0.0))
        except Exception as exc:
            print(f"[dataset] Warning: failed to load '{entry['name']}' ({exc}); skipping.")

    if not loaded_streams:
        print("[dataset] Warning: all configured datasets failed; attempting public Japanese fallbacks.")
        for fb in FALLBACK_DATASETS:
            try:
                stream = _load_and_normalize_stream(fb)
                loaded_streams.append(stream)
                loaded_probs.append(float(fb["prob"]))
                print(f"[dataset] Fallback loaded: '{fb['name']}'")
                break
            except Exception as exc:
                print(f"[dataset] Warning: fallback '{fb['name']}' failed ({exc}).")

    if not loaded_streams:
        raise RuntimeError("Failed to load any configured or fallback Japanese dataset.")

    if len(loaded_streams) == 1:
        return loaded_streams[0]

    total_prob = sum(loaded_probs)
    if total_prob <= 0:
        probs = [1.0 / len(loaded_streams)] * len(loaded_streams)
    else:
        probs = [p / total_prob for p in loaded_probs]

    return interleave_datasets(
        loaded_streams,
        probabilities=probs,
        seed=seed,
        stopping_strategy="all_exhausted",
    )


def stream_texts(cfg: Dict[str, Any]) -> Tuple[List[str], Iterable[str]]:
    ds_cfg = cfg.get("data") or cfg.get("dataset")
    if not ds_cfg:
        raise KeyError("Config must contain 'data' or 'dataset' section.")

    ds = build_interleaved_stream(cfg)
    max_chars = int(ds_cfg.get("max_chars_per_doc", 1200))
    val_count = int(ds_cfg.get("val_samples", 64))
    skip_count = int(ds_cfg.get("skip_train_samples", 200))

    val_texts: List[str] = []
    iterator = iter(ds)
    while len(val_texts) < val_count:
        row = next(iterator, None)
        if row is None:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 80:
            val_texts.append(txt[:max_chars])

    skipped = 0
    while skipped < skip_count:
        if next(iterator, None) is None:
            break
        skipped += 1

    def _train_gen() -> Iterable[str]:
        for row in iterator:
            txt = (row.get("text") or "").strip()
            if len(txt) >= 80:
                yield txt[:max_chars]

    return val_texts, _train_gen()


@torch.no_grad()
def evaluate_proposed(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    val_texts: List[str],
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_chars = 0

    for i in range(0, len(val_texts), batch_size):
        chunk = val_texts[i : i + batch_size]
        batch = tokenizer.batch_encode(chunk, max_len=max_seq_len, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(batch)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_targets = batch.input_ids[:, 1:].clone()
        excluded = (
            (shift_targets == PAD_ID)
            | (shift_targets == SUBJ_ID)
            | (shift_targets == FIELD_ID)
        )
        shift_targets[excluded] = IGNORE_INDEX
        valid_count = int((shift_targets != IGNORE_INDEX).sum().item())
        nats = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_targets.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).item()
        total_nats += nats
        total_tokens += valid_count
        total_chars += sum(batch.raw_char_counts)

    model.train()
    val_loss = total_nats / max(total_tokens, 1)
    val_bpc = compute_bpc(total_nats, total_chars)
    return val_loss, val_bpc


@torch.no_grad()
def evaluate_baseline(
    model: BaselineLlamaLM,
    tokenizer: Any,
    val_texts: List[str],
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    pad_id: int,
) -> Tuple[float, float]:
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_chars = 0

    for i in range(0, len(val_texts), batch_size):
        chunk = val_texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(input_ids)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = input_ids[:, 1:].clone()
        shift_targets[shift_targets == pad_id] = IGNORE_INDEX
        valid_count = int((shift_targets != IGNORE_INDEX).sum().item())
        nats = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_targets.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).item()
        total_nats += nats
        total_tokens += valid_count
        total_chars += sum(max(len(t), 1) for t in chunk)

    model.train()
    val_loss = total_nats / max(total_tokens, 1)
    val_bpc = compute_bpc(total_nats, total_chars)
    return val_loss, val_bpc


def train_model(
    mode_name: str,
    cfg: Dict[str, Any],
    max_steps_override: Optional[int],
    eval_interval_override: Optional[int],
    device: torch.device,
) -> List[Dict[str, Any]]:
    set_seed(int(cfg["seed"]))
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    max_steps = max_steps_override if max_steps_override is not None else int(train_cfg["max_steps"])
    micro_bs = int(train_cfg["micro_batch_size"])
    accum_steps = int(train_cfg["grad_accum_steps"])
    eval_interval = (
        eval_interval_override if eval_interval_override is not None else int(train_cfg["eval_interval"])
    )
    save_interval = int(train_cfg["save_interval"])
    max_seq_len = int(model_cfg["max_seq_len"])

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    val_texts, train_stream = stream_texts(cfg)
    train_iter = iter(train_stream)

    if mode_name == "proposed":
        tok_cfg = cfg["tokenizer"]
        vocab_size = int(tok_cfg["max_vocab_size"])
        vocab_path = tok_cfg.get("vocab_path")
        if vocab_path and Path(vocab_path).exists():
            tokenizer = ProposedIMETokenizer(
                max_vocab_size=vocab_size,
                split_mode=str(tok_cfg["split_mode"]),
                vocab_path=str(vocab_path),
            )
            print(f"[proposed] Loaded fixed vocabulary from {vocab_path} (vocab_size={tokenizer.vocab_size})")
        else:
            tokenizer = ProposedIMETokenizer(
                max_vocab_size=vocab_size,
                split_mode=str(tok_cfg["split_mode"]),
                freeze_vocab=False,
            )
            # Pre-warm vocabulary on validation texts + first 2,000 training stream articles
            for vt in val_texts:
                tokenizer.encode_single(vt, max_len=max_seq_len)
            warmup_docs = 0
            for _ in range(2000):
                doc = next(train_iter, None)
                if doc is None:
                    break
                tokenizer.encode_single(doc, max_len=max_seq_len)
                warmup_docs += 1
            print(f"[proposed] Warmed up vocabulary with {warmup_docs} stream docs (vocab_size={tokenizer.vocab_size})")
        use_ortho_reg = bool(model_cfg.get("use_ortho_reg", True))
        use_asymmetric_rope = bool(model_cfg.get("use_asymmetric_rope", True))
        use_pointer_copy = bool(model_cfg.get("use_pointer_copy", True))
        model = ProposedJapaneseLM(
            vocab_size=vocab_size,
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            num_heads=int(model_cfg["num_heads"]),
            ffn_size=int(model_cfg["ffn_size"]),
            fact_ratio=float(model_cfg["fact_ratio"]),
            social_ratio=float(model_cfg["social_ratio"]),
            modality_ratio=float(model_cfg["modality_ratio"]),
            theta_fact=float(model_cfg["theta_fact"]),
            theta_social=float(model_cfg["theta_social"]),
            use_ortho_reg=use_ortho_reg,
            use_asymmetric_rope=use_asymmetric_rope,
            use_pointer_copy=use_pointer_copy,
        ).to(device)
        loss_cfg = cfg["loss"]
        criterion = JapaneseCompositeLoss(
            vocab_size=vocab_size,
            hidden_size=int(model_cfg["hidden_size"]),
            lambda_ortho=float(loss_cfg["lambda_ortho"]),
            lambda_subj=float(loss_cfg["lambda_subj"]),
            use_ortho_reg=use_ortho_reg,
            fact_ratio=float(model_cfg["fact_ratio"]),
            social_ratio=float(model_cfg["social_ratio"]),
            modality_ratio=float(model_cfg["modality_ratio"]),
        ).to(device)
        params = list(model.parameters())
    else:
        hf_tok = AutoTokenizer.from_pretrained(cfg["tokenizer"]["pretrained_name"])
        if hf_tok.pad_token is None:
            hf_tok.pad_token = hf_tok.eos_token
        pad_id = int(hf_tok.pad_token_id)
        vocab_size = len(hf_tok)
        model = BaselineLlamaLM(
            vocab_size=vocab_size,
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            num_heads=int(model_cfg["num_heads"]),
            ffn_size=int(model_cfg["ffn_size"]),
        ).to(device)
        params = list(model.parameters())

    optimizer = torch.optim.AdamW(
        params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    metrics: List[Dict[str, Any]] = []
    start_time = time.time()
    model.train()

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_loss_subj = 0.0

        for _ in range(accum_steps):
            batch_texts = [next(train_iter) for _ in range(micro_bs)]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                if mode_name == "proposed":
                    batch = tokenizer.batch_encode(
                        batch_texts, max_len=max_seq_len, device=device, is_training=True
                    )
                    out = model(batch)
                    loss_dict = criterion(
                        out.logits,
                        out.hidden_states,
                        batch.input_ids,
                        subj_target_ids=batch.subj_targets,
                        subj_logits=out.subj_logits,
                    )
                    loss = loss_dict["loss"] / accum_steps
                    step_loss_subj += float(loss_dict["loss_subj"].item()) / accum_steps
                else:
                    enc = hf_tok(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_seq_len,
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(device)
                    logits = model(input_ids)
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_targets = input_ids[:, 1:].clone()
                    shift_targets[shift_targets == pad_id] = IGNORE_INDEX
                    loss = (
                        F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)).float(),
                            shift_targets.view(-1),
                            ignore_index=IGNORE_INDEX,
                        )
                        / accum_steps
                    )

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
        optimizer.step()

        if step % eval_interval == 0 or step == max_steps:
            if mode_name == "proposed":
                val_loss, val_bpc = evaluate_proposed(
                    model, tokenizer, val_texts, max_seq_len, micro_bs, device
                )
            else:
                val_loss, val_bpc = evaluate_baseline(
                    model, hf_tok, val_texts, max_seq_len, micro_bs, device, pad_id
                )
            elapsed = time.time() - start_time
            row = {
                "model": mode_name,
                "step": step,
                "train_loss": round(step_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_bpc": round(val_bpc, 4),
                "elapsed_sec": round(elapsed, 2),
            }
            metrics.append(row)
            extra = f" loss_subj={step_loss_subj:.4f}" if mode_name == "proposed" else ""
            print(
                f"[{mode_name}] step={step} train_loss={step_loss:.4f}{extra} "
                f"val_loss={val_loss:.4f} val_bpc={val_bpc:.4f} elapsed={elapsed:.1f}s"
            )

        if step % save_interval == 0 or step == max_steps:
            ckpt_path = out_dir / f"model_step{step}.pt"
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            if mode_name == "proposed":
                tokenizer.save_vocab(str(out_dir / "vocab.json"))

    return metrics


def save_metrics_and_plot(all_metrics: List[Dict[str, Any]]) -> None:
    out_root = Path("outputs")
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "comparison_metrics.csv"

    fieldnames = ["model", "step", "train_loss", "val_loss", "val_bpc", "elapsed_sec"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for model_name in ("baseline", "proposed"):
        rows = [r for r in all_metrics if r["model"] == model_name]
        if not rows:
            continue
        steps = [r["step"] for r in rows]
        axes[0].plot(steps, [r["val_loss"] for r in rows], marker="o", label=model_name)
        axes[1].plot(steps, [r["val_bpc"] for r in rows], marker="o", label=model_name)

    axes[0].set_title("Token-level Validation Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Val Loss (Nats)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Character-level Validation BPC")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Val BPC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_root / "comparison_bpc.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare Baseline vs Proposed LM.")
    parser.add_argument("--mode", choices=["all", "baseline", "proposed"], default="all")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_metrics: List[Dict[str, Any]] = []
    if args.mode in ("all", "baseline"):
        all_metrics.extend(
            train_model(
                "baseline",
                load_config("configs/baseline_135m.yaml"),
                args.max_steps,
                args.eval_interval,
                device,
            )
        )
    if args.mode in ("all", "proposed"):
        all_metrics.extend(
            train_model(
                "proposed",
                load_config("configs/proposed_135m.yaml"),
                args.max_steps,
                args.eval_interval,
                device,
            )
        )

    if all_metrics:
        save_metrics_and_plot(all_metrics)


if __name__ == "__main__":
    main()
