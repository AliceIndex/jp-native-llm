"""Pre-tokenize mixed Japanese corpus stream into compact train_tokens.pt and val_tokens.pt files."""

import argparse
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.data.pretokenized_cache import PretokenizedDatasetCache, _parallel_encode_texts
from src.data.stream_loader import stream_texts


def prepare_dataset_files(
    cfg: Dict[str, Any],
    train_output: Path = Path("data/train_tokens.pt"),
    val_output: Path = Path("data/val_tokens.pt"),
    train_docs: int = 20000,
    val_docs: Optional[int] = None,
    vocab_path_override: Optional[str] = None,
    max_seq_len_override: Optional[int] = None,
    arg_drop_prob: float = 0.5,
    seed: int = 42,
    num_workers: Optional[int] = None,
    texts_override: Optional[Tuple[List[str], List[str]]] = None,
) -> PretokenizedDatasetCache:
    """Encode train/val documents with fixed vocab_v2.json and save compact .pt tensor files."""
    t0 = time.time()
    tok_cfg = cfg["tokenizer"]
    model_cfg = cfg["model"]
    vocab_size = int(tok_cfg["max_vocab_size"])
    split_mode = str(tok_cfg["split_mode"])
    vocab_path = str(vocab_path_override or tok_cfg["vocab_path"])
    max_seq_len = int(max_seq_len_override or model_cfg["max_seq_len"])

    if texts_override is not None:
        val_texts, train_text_list = texts_override
    else:
        run_cfg = dict(cfg)
        run_cfg["seed"] = int(seed)
        if val_docs is not None:
            ds_section = dict(run_cfg.get("data") or run_cfg.get("dataset") or {})
            ds_section["val_samples"] = int(val_docs)
            run_cfg["data"] = ds_section
        val_texts, train_stream = stream_texts(run_cfg)
        train_text_list = []
        for doc in train_stream:
            train_text_list.append(doc)
            if len(train_text_list) % 10000 == 0:
                print(
                    f"[prepare_dataset] Streamed {len(train_text_list)}/{train_docs} train docs...",
                    flush=True,
                )
            if len(train_text_list) >= train_docs:
                break

    train_dict = _parallel_encode_texts(
        train_text_list,
        vocab_path=vocab_path,
        max_vocab_size=vocab_size,
        split_mode=split_mode,
        max_len=max_seq_len,
        is_training=True,
        seed=seed,
        num_workers=num_workers,
        arg_drop_prob=arg_drop_prob,
    )
    val_dict = _parallel_encode_texts(
        val_texts,
        vocab_path=vocab_path,
        max_vocab_size=vocab_size,
        split_mode=split_mode,
        max_len=max_seq_len,
        is_training=False,
        seed=seed,
        num_workers=1,
        arg_drop_prob=0.0,
    )

    cache = PretokenizedDatasetCache(
        train_input_ids=train_dict["input_ids"],
        train_role_ids=train_dict["role_ids"],
        train_phrase_span_ids=train_dict["phrase_span_ids"],
        train_clause_span_ids=train_dict["clause_span_ids"],
        train_arg_targets=train_dict["arg_targets"],
        train_raw_char_counts=train_dict["raw_char_counts"],
        val_input_ids=val_dict["input_ids"],
        val_role_ids=val_dict["role_ids"],
        val_phrase_span_ids=val_dict["phrase_span_ids"],
        val_clause_span_ids=val_dict["clause_span_ids"],
        val_raw_char_counts=val_dict["raw_char_counts"],
        metadata={
            "vocab_size": vocab_size,
            "split_mode": split_mode,
            "vocab_path": vocab_path,
            "max_seq_len": max_seq_len,
            "num_train_docs": len(train_text_list),
            "num_val_docs": len(val_texts),
            "arg_drop_prob": float(arg_drop_prob),
            "seed": int(seed),
        },
    )
    train_pt, val_pt = cache.save_split_pt(train_output, val_output)
    elapsed = time.time() - t0
    train_mb = train_pt.stat().st_size / (1024.0 * 1024.0)
    val_mb = val_pt.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[prepare_dataset] Saved {cache.num_train_docs} train docs -> {train_pt} ({train_mb:.2f} MB), "
        f"{cache.num_val_docs} val docs -> {val_pt} ({val_mb:.2f} MB) in {elapsed:.1f}s"
    )
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-tokenize Japanese corpus into compact train_tokens.pt and val_tokens.pt."
    )
    parser.add_argument("--config", type=str, default="configs/proposed_135m.yaml")
    parser.add_argument("--vocab_path", type=str, default=None)
    parser.add_argument("--train_docs", type=int, default=20000)
    parser.add_argument("--val_docs", type=int, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--train_output", type=str, default="data/train_tokens.pt")
    parser.add_argument("--val_output", type=str, default="data/val_tokens.pt")
    parser.add_argument("--arg_drop_prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    prepare_dataset_files(
        cfg=cfg,
        train_output=Path(args.train_output),
        val_output=Path(args.val_output),
        train_docs=args.train_docs,
        val_docs=args.val_docs,
        vocab_path_override=args.vocab_path,
        max_seq_len_override=args.max_seq_len,
        arg_drop_prob=args.arg_drop_prob,
        seed=args.seed,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
