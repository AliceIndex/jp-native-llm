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

from src.constants import FIELD_ID, GA_ID, IGNORE_INDEX, NI_ID, PAD_ID, WO_ID
from src.data.pretokenized_cache import (
    PretokenizedDatasetCache,
    evaluate_cached_val,
    strip_slots_from_tensors,
)
from src.data.stream_loader import (
    FALLBACK_DATASETS,
    build_interleaved_stream as _build_interleaved_stream,
    format_dialogue_session,
    resolve_dataset_entries as _resolve_dataset_entries,
    stream_texts as _stream_texts,
)
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM, extract_first_person_token_ids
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


def _load_and_normalize_stream(entry: Dict[str, Any]) -> Any:
    """Delegate streaming normalization to src.data.stream_loader using train_compare.load_dataset."""
    from src.data.stream_loader import load_and_normalize_stream

    return load_and_normalize_stream(entry, dataset_loader=load_dataset)


def build_interleaved_stream(cfg: Dict[str, Any]) -> Any:
    """Build an interleaved streaming dataset from config, with automatic fallback."""
    return _build_interleaved_stream(cfg, dataset_loader=load_dataset)


def stream_texts(cfg: Dict[str, Any]) -> Tuple[List[str], Iterable[str]]:
    """Split mixed streaming corpus into deterministic validation texts and a training stream."""
    return _stream_texts(cfg, dataset_loader=load_dataset)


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
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(batch)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_targets = batch.input_ids[:, 1:].clone()
        excluded = (
            (shift_targets == PAD_ID)
            | (shift_targets == GA_ID)
            | (shift_targets == WO_ID)
            | (shift_targets == NI_ID)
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
    train_tokens_path: Optional[str] = None,
    val_tokens_path: Optional[str] = None,
    strip_slots: bool = False,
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

    pretok_cache: Optional[PretokenizedDatasetCache] = None
    cache_cursor = 0
    val_texts: List[str] = []
    train_iter: Any = None

    if mode_name == "proposed":
        tok_cfg = cfg["tokenizer"]
        vocab_size = int(tok_cfg["max_vocab_size"])
        vocab_path = tok_cfg.get("vocab_path")

        cand_train = Path(train_tokens_path) if train_tokens_path else Path("data/train_tokens.pt")
        cand_val = Path(val_tokens_path) if val_tokens_path else Path("data/val_tokens.pt")
        if cand_train.is_file() and cand_val.is_file():
            loaded_cache = PretokenizedDatasetCache.load_split_pt(cand_train, cand_val)
            meta_vocab = (loaded_cache.metadata or {}).get("vocab_size")
            if meta_vocab is None or int(meta_vocab) == vocab_size or train_tokens_path is not None:
                loaded_cache.pin_for_cuda()
                pretok_cache = loaded_cache
                print(
                    f"[proposed] Loaded pre-tokenized .pt cache: train={pretok_cache.num_train_docs} "
                    f"val={pretok_cache.num_val_docs} (strip_slots={strip_slots})"
                )

        if vocab_path and Path(vocab_path).exists():
            tokenizer = ProposedIMETokenizer(
                max_vocab_size=vocab_size,
                split_mode=str(tok_cfg["split_mode"]),
                vocab_path=str(vocab_path),
            )
            print(f"[proposed] Loaded fixed vocabulary from {vocab_path} (vocab_size={tokenizer.vocab_size})")
        else:
            if pretok_cache is None:
                val_texts, train_stream = stream_texts(cfg)
                train_iter = iter(train_stream)
            tokenizer = ProposedIMETokenizer(
                max_vocab_size=vocab_size,
                split_mode=str(tok_cfg["split_mode"]),
                freeze_vocab=False,
            )
            if pretok_cache is None:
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

        if pretok_cache is None and train_iter is None:
            val_texts, train_stream = stream_texts(cfg)
            train_iter = iter(train_stream)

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
            rope_mode=model_cfg.get("rope_mode"),
            gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", False)),
            first_person_token_ids=extract_first_person_token_ids(tokenizer.token_to_id),
        ).to(device)
        loss_cfg = cfg["loss"]
        criterion = JapaneseCompositeLoss(
            vocab_size=vocab_size,
            hidden_size=int(model_cfg["hidden_size"]),
            lambda_ortho=float(loss_cfg["lambda_ortho"]),
            lambda_arg=float(loss_cfg.get("lambda_arg", loss_cfg.get("lambda_subj", 0.15))),
            use_ortho_reg=use_ortho_reg,
            ortho_warmup_steps=int(loss_cfg.get("ortho_warmup_steps", 0)),
            total_steps=max_steps,
            ortho_late_boost=float(loss_cfg.get("ortho_late_boost", 1.0)),
            arg_drop_loss_weight=float(
                loss_cfg.get("arg_drop_loss_weight", loss_cfg.get("subj_drop_loss_weight", 1.0))
            ),
            fact_ratio=float(model_cfg["fact_ratio"]),
            social_ratio=float(model_cfg["social_ratio"]),
            modality_ratio=float(model_cfg["modality_ratio"]),
        ).to(device)
        params = list(model.parameters())
    else:
        val_texts, train_stream = stream_texts(cfg)
        train_iter = iter(train_stream)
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
        step_loss_arg = 0.0

        for _ in range(accum_steps):
            if mode_name == "proposed" and pretok_cache is not None:
                batch, cache_cursor = pretok_cache.get_train_batch(
                    cache_cursor, micro_bs, device, strip_slots=strip_slots
                )
            else:
                batch_texts = [next(train_iter) for _ in range(micro_bs)]

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                if mode_name == "proposed":
                    if pretok_cache is None:
                        batch = tokenizer.batch_encode(
                            batch_texts, max_len=max_seq_len, device=device, is_training=True
                        )
                        if strip_slots:
                            s_ids, s_roles, s_ph, s_cl = strip_slots_from_tensors(
                                batch.input_ids,
                                batch.role_ids,
                                batch.phrase_span_ids,
                                batch.clause_span_ids,
                            )
                            batch.input_ids = s_ids
                            batch.role_ids = s_roles
                            batch.phrase_span_ids = s_ph
                            batch.clause_span_ids = s_cl
                            batch.arg_targets = None
                    out = model(batch)
                    loss_dict = criterion(
                        out.logits,
                        out.hidden_states,
                        batch.input_ids,
                        arg_targets=batch.arg_targets,
                        arg_logits=out.arg_logits,
                        arg_positions=out.arg_positions,
                        current_step=step,
                    )
                    loss = loss_dict["loss"] / accum_steps
                    step_loss_arg += float(loss_dict["loss_arg"].item()) / accum_steps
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
                if pretok_cache is not None:
                    val_loss, val_bpc = evaluate_cached_val(
                        model,
                        pretok_cache,
                        micro_bs,
                        device,
                        amp_enabled=(device.type == "cuda"),
                        strip_slots=strip_slots,
                    )
                else:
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
            extra = f" loss_arg={step_loss_arg:.4f}" if mode_name == "proposed" else ""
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
    parser.add_argument("--baseline_config", type=str, default="configs/baseline_135m.yaml")
    parser.add_argument("--proposed_config", type=str, default="configs/proposed_135m.yaml")
    parser.add_argument("--train_tokens", type=str, default=None)
    parser.add_argument("--val_tokens", type=str, default=None)
    parser.add_argument("--strip_slots", action="store_true")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_metrics: List[Dict[str, Any]] = []
    if args.mode in ("all", "baseline"):
        all_metrics.extend(
            train_model(
                "baseline",
                load_config(args.baseline_config),
                args.max_steps,
                args.eval_interval,
                device,
            )
        )
    if args.mode in ("all", "proposed"):
        all_metrics.extend(
            train_model(
                "proposed",
                load_config(args.proposed_config),
                args.max_steps,
                args.eval_interval,
                device,
                train_tokens_path=args.train_tokens,
                val_tokens_path=args.val_tokens,
                strip_slots=bool(args.strip_slots),
            )
        )

    if all_metrics:
        save_metrics_and_plot(all_metrics)


if __name__ == "__main__":
    main()
