"""Streaming training and character-level BPC comparison script (RTX 3060 optimized)."""

import argparse
import csv
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import load_dataset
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


def stream_texts(cfg: Dict[str, Any]) -> Tuple[List[str], Iterable[str]]:
    ds_cfg = cfg["dataset"]
    ds = load_dataset(ds_cfg["name"], split=ds_cfg["split"], streaming=True)
    text_col = ds_cfg["text_column"]
    max_chars = int(ds_cfg["max_chars_per_doc"])
    val_count = int(ds_cfg["val_samples"])
    skip_count = int(ds_cfg["skip_train_samples"])

    val_texts: List[str] = []
    iterator = iter(ds)
    while len(val_texts) < val_count:
        row = next(iterator)
        txt = (row.get(text_col) or "").strip()
        if len(txt) >= 80:
            val_texts.append(txt[:max_chars])

    skipped = 0
    while skipped < skip_count:
        next(iterator)
        skipped += 1

    def _train_gen() -> Iterable[str]:
        for row in iterator:
            txt = (row.get(text_col) or "").strip()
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
        tokenizer = ProposedIMETokenizer(
            max_vocab_size=int(tok_cfg["max_vocab_size"]),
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

        vocab_size = int(tok_cfg["max_vocab_size"])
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
        ).to(device)
        loss_cfg = cfg["loss"]
        criterion = JapaneseCompositeLoss(
            vocab_size=vocab_size,
            hidden_size=int(model_cfg["hidden_size"]),
            lambda_ortho=float(loss_cfg["lambda_ortho"]),
            lambda_subj=float(loss_cfg["lambda_subj"]),
        ).to(device)
        params = list(model.parameters()) + list(criterion.subj_predictor.parameters())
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

        for _ in range(accum_steps):
            batch_texts = [next(train_iter) for _ in range(micro_bs)]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                if mode_name == "proposed":
                    batch = tokenizer.batch_encode(batch_texts, max_len=max_seq_len, device=device)
                    out = model(batch)
                    loss_dict = criterion(out.logits, out.hidden_states, batch.input_ids)
                    loss = loss_dict["loss"] / accum_steps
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
            print(
                f"[{mode_name}] step={step} train_loss={step_loss:.4f} "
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
