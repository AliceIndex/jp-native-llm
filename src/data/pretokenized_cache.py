"""Parallel pre-tokenization and disk caching for high-throughput GPU training."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.constants import FIELD_ID, IGNORE_INDEX, PAD_ID, SUBJ_ID
from src.contracts import ModelInputBatch
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer

_WORKER_TOKENIZER: Optional[ProposedIMETokenizer] = None
_WORKER_MAX_LEN: int = 512


def _init_worker(vocab_path: str, max_vocab_size: int, split_mode: str, max_len: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_MAX_LEN
    _WORKER_TOKENIZER = ProposedIMETokenizer(
        max_vocab_size=max_vocab_size,
        split_mode=split_mode,
        vocab_path=vocab_path,
    )
    _WORKER_MAX_LEN = max_len


def _encode_chunk_worker(args: Tuple[List[str], bool, int]) -> Dict[str, Any]:
    texts, is_training, chunk_seed = args
    assert _WORKER_TOKENIZER is not None
    random.seed(chunk_seed)
    return _encode_texts_to_dict(_WORKER_TOKENIZER, texts, _WORKER_MAX_LEN, is_training)


def _encode_texts_to_dict(
    tokenizer: ProposedIMETokenizer,
    texts: List[str],
    max_len: int,
    is_training: bool,
) -> Dict[str, Any]:
    n = len(texts)
    input_ids = torch.full((n, max_len), PAD_ID, dtype=torch.int64)
    role_ids = torch.zeros((n, max_len), dtype=torch.uint8)
    phrase_span_ids = torch.zeros((n, max_len), dtype=torch.int32)
    clause_span_ids = torch.zeros((n, max_len), dtype=torch.int32)
    subj_targets = torch.full((n, max_len), IGNORE_INDEX, dtype=torch.int64)
    raw_char_counts: List[int] = []

    for i, text in enumerate(texts):
        enc = tokenizer.encode_single(text, max_len=max_len, is_training=is_training)
        length = len(enc["ids"])
        input_ids[i, :length] = torch.tensor(enc["ids"], dtype=torch.int64)
        role_ids[i, :length] = torch.tensor(enc["roles"], dtype=torch.uint8)
        phrase_span_ids[i, :length] = torch.tensor(enc["phrases"], dtype=torch.int32)
        clause_span_ids[i, :length] = torch.tensor(enc["clauses"], dtype=torch.int32)
        subj_targets[i, :length] = torch.tensor(enc["subj_targets"], dtype=torch.int64)
        raw_char_counts.append(int(enc["raw_char_count"]))

    return {
        "input_ids": input_ids,
        "role_ids": role_ids,
        "phrase_span_ids": phrase_span_ids,
        "clause_span_ids": clause_span_ids,
        "subj_targets": subj_targets,
        "raw_char_counts": raw_char_counts,
    }


def _parallel_encode_texts(
    texts: List[str],
    vocab_path: str,
    max_vocab_size: int,
    split_mode: str,
    max_len: int,
    is_training: bool,
    seed: int,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    if not texts:
        return _encode_texts_to_dict(
            ProposedIMETokenizer(max_vocab_size=max_vocab_size, split_mode=split_mode, vocab_path=vocab_path),
            [],
            max_len,
            is_training,
        )

    workers = num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
    if workers <= 1 or len(texts) < 64:
        random.seed(seed)
        tok = ProposedIMETokenizer(
            max_vocab_size=max_vocab_size, split_mode=split_mode, vocab_path=vocab_path
        )
        return _encode_texts_to_dict(tok, texts, max_len, is_training)

    chunk_size = max(1, math.ceil(len(texts) / workers))
    chunks = [
        (texts[i : i + chunk_size], is_training, seed + idx)
        for idx, i in enumerate(range(0, len(texts), chunk_size))
    ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(vocab_path, max_vocab_size, split_mode, max_len),
    ) as pool:
        parts = list(pool.map(_encode_chunk_worker, chunks))

    return {
        "input_ids": torch.cat([p["input_ids"] for p in parts], dim=0),
        "role_ids": torch.cat([p["role_ids"] for p in parts], dim=0),
        "phrase_span_ids": torch.cat([p["phrase_span_ids"] for p in parts], dim=0),
        "clause_span_ids": torch.cat([p["clause_span_ids"] for p in parts], dim=0),
        "subj_targets": torch.cat([p["subj_targets"] for p in parts], dim=0),
        "raw_char_counts": [c for p in parts for c in p["raw_char_counts"]],
    }


@dataclass
class PretokenizedDatasetCache:
    """In-memory pre-tokenized tensor cache for zero-CPU-overhead training loops."""

    train_input_ids: torch.Tensor
    train_role_ids: torch.Tensor
    train_phrase_span_ids: torch.Tensor
    train_clause_span_ids: torch.Tensor
    train_subj_targets: torch.Tensor
    train_raw_char_counts: List[int]
    val_input_ids: torch.Tensor
    val_role_ids: torch.Tensor
    val_phrase_span_ids: torch.Tensor
    val_clause_span_ids: torch.Tensor
    val_raw_char_counts: List[int]
    metadata: Optional[Dict[str, Any]] = None
    pinned: bool = False

    def pin_for_cuda(self) -> None:
        if self.pinned or not torch.cuda.is_available():
            return
        self.train_input_ids = self.train_input_ids.pin_memory()
        self.train_role_ids = self.train_role_ids.pin_memory()
        self.train_phrase_span_ids = self.train_phrase_span_ids.pin_memory()
        self.train_clause_span_ids = self.train_clause_span_ids.pin_memory()
        self.train_subj_targets = self.train_subj_targets.pin_memory()
        self.pinned = True

    @property
    def num_train_docs(self) -> int:
        return int(self.train_input_ids.shape[0])

    @property
    def num_val_docs(self) -> int:
        return int(self.val_input_ids.shape[0])

    def get_train_batch(
        self,
        cursor: int,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[ModelInputBatch, int]:
        n = self.num_train_docs
        if cursor + batch_size <= n:
            idx = slice(cursor, cursor + batch_size)
            next_cursor = cursor + batch_size
            raw_counts = self.train_raw_char_counts[cursor : cursor + batch_size]
        else:
            indices = [(cursor + k) % n for k in range(batch_size)]
            idx = indices  # type: ignore[assignment]
            next_cursor = (cursor + batch_size) % n
            raw_counts = [self.train_raw_char_counts[i] for i in indices]

        non_blocking = device.type == "cuda"
        batch = ModelInputBatch(
            input_ids=self.train_input_ids[idx].to(device, non_blocking=non_blocking),
            role_ids=self.train_role_ids[idx].to(device, non_blocking=non_blocking),
            phrase_span_ids=self.train_phrase_span_ids[idx].to(device, non_blocking=non_blocking),
            clause_span_ids=self.train_clause_span_ids[idx].to(device, non_blocking=non_blocking),
            raw_char_counts=raw_counts,
            subj_targets=self.train_subj_targets[idx].to(device, non_blocking=non_blocking),
        )
        return batch, next_cursor

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "train_input_ids": self.train_input_ids,
                "train_role_ids": self.train_role_ids,
                "train_phrase_span_ids": self.train_phrase_span_ids,
                "train_clause_span_ids": self.train_clause_span_ids,
                "train_subj_targets": self.train_subj_targets,
                "train_raw_char_counts": self.train_raw_char_counts,
                "val_input_ids": self.val_input_ids,
                "val_role_ids": self.val_role_ids,
                "val_phrase_span_ids": self.val_phrase_span_ids,
                "val_clause_span_ids": self.val_clause_span_ids,
                "val_raw_char_counts": self.val_raw_char_counts,
                "metadata": self.metadata or {},
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "PretokenizedDatasetCache":
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            train_input_ids=data["train_input_ids"],
            train_role_ids=data["train_role_ids"],
            train_phrase_span_ids=data["train_phrase_span_ids"],
            train_clause_span_ids=data["train_clause_span_ids"],
            train_subj_targets=data["train_subj_targets"],
            train_raw_char_counts=data["train_raw_char_counts"],
            val_input_ids=data["val_input_ids"],
            val_role_ids=data["val_role_ids"],
            val_phrase_span_ids=data["val_phrase_span_ids"],
            val_clause_span_ids=data["val_clause_span_ids"],
            val_raw_char_counts=data["val_raw_char_counts"],
            metadata=data.get("metadata"),
        )


@torch.no_grad()
def evaluate_cached_val(
    model: torch.nn.Module,
    cache: PretokenizedDatasetCache,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    amp_enabled: bool = True,
) -> Tuple[float, float]:
    """Evaluate validation loss and BPC directly from pre-tokenized cache tensors."""
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_chars = 0
    non_blocking = device.type == "cuda"

    for i in range(0, cache.num_val_docs, batch_size):
        sl = slice(i, i + batch_size)
        batch = ModelInputBatch(
            input_ids=cache.val_input_ids[sl].to(device, non_blocking=non_blocking),
            role_ids=cache.val_role_ids[sl].to(device, non_blocking=non_blocking),
            phrase_span_ids=cache.val_phrase_span_ids[sl].to(device, non_blocking=non_blocking),
            clause_span_ids=cache.val_clause_span_ids[sl].to(device, non_blocking=non_blocking),
            raw_char_counts=cache.val_raw_char_counts[sl],
        )
        with torch.amp.autocast(
            device.type, dtype=amp_dtype, enabled=(amp_enabled and device.type == "cuda")
        ):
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
    val_bpc = total_nats / (max(total_chars, 1) * math.log(2.0))
    return val_loss, val_bpc


def compute_vocab_hash(vocab_path: str, length: int = 8) -> str:
    """Return the leading hex digits of SHA-256 for a vocabulary file."""
    path = Path(vocab_path)
    if not path.is_file():
        return "nofile"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def resolve_cache_path(
    cache_dir: Path,
    cfg: Dict[str, Any],
    needed_train_docs: int,
    seed: int,
) -> Path:
    """Build a vocab_size-, vocab-hash-, and split_mode-isolated pre-tokenized cache file path."""
    tok_cfg = cfg["tokenizer"]
    model_cfg = cfg["model"]
    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = int(tok_cfg["max_vocab_size"])
    split_mode = str(tok_cfg["split_mode"])
    vocab_path = str(tok_cfg.get("vocab_path", ""))
    vocab_hash = compute_vocab_hash(vocab_path) if vocab_path else "nofile"
    return cache_dir / (
        f"pretok_v{vocab_size}_{vocab_hash}_{split_mode}"
        f"_n{needed_train_docs}_seq{max_seq_len}_seed{seed}.pt"
    )


def build_or_load_pretokenized_cache(
    cfg: Dict[str, Any],
    needed_train_docs: int,
    seed: int,
    cache_dir: Path,
    num_workers: Optional[int] = None,
) -> PretokenizedDatasetCache:
    """Load pre-tokenized .pt cache if present, else stream and tokenize in parallel."""
    from scripts.train_compare import stream_texts

    tok_cfg = cfg["tokenizer"]
    model_cfg = cfg["model"]
    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = int(tok_cfg["max_vocab_size"])
    split_mode = str(tok_cfg["split_mode"])
    vocab_path = str(tok_cfg["vocab_path"])

    cache_path = resolve_cache_path(cache_dir, cfg, needed_train_docs, seed)
    if cache_path.exists():
        print(f"[cache] Loading pre-tokenized cache: {cache_path}")
        cache = PretokenizedDatasetCache.load(cache_path)
        if cache.metadata:
            cached_vocab = cache.metadata.get("vocab_size")
            cached_mode = cache.metadata.get("split_mode")
            cached_seq = cache.metadata.get("max_seq_len")
            if cached_vocab is not None and int(cached_vocab) != vocab_size:
                raise ValueError(
                    f"Cache vocab_size mismatch at {cache_path}: expected {vocab_size}, got {cached_vocab}"
                )
            if cached_mode is not None and str(cached_mode) != split_mode:
                raise ValueError(
                    f"Cache split_mode mismatch at {cache_path}: expected {split_mode}, got {cached_mode}"
                )
            if cached_seq is not None and int(cached_seq) != max_seq_len:
                raise ValueError(
                    f"Cache max_seq_len mismatch at {cache_path}: expected {max_seq_len}, got {cached_seq}"
                )
        cache.pin_for_cuda()
        return cache

    t0 = time.time()
    workers = num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
    print(
        f"[cache] Streaming {needed_train_docs} train docs & tokenizing in parallel "
        f"(workers={workers}, seq_len={max_seq_len})..."
    )
    val_texts, train_stream = stream_texts(cfg)
    train_docs: List[str] = []
    for doc in train_stream:
        train_docs.append(doc)
        if len(train_docs) >= needed_train_docs:
            break

    train_dict = _parallel_encode_texts(
        train_docs,
        vocab_path=vocab_path,
        max_vocab_size=vocab_size,
        split_mode=split_mode,
        max_len=max_seq_len,
        is_training=True,
        seed=seed,
        num_workers=workers,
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
    )

    cache = PretokenizedDatasetCache(
        train_input_ids=train_dict["input_ids"],
        train_role_ids=train_dict["role_ids"],
        train_phrase_span_ids=train_dict["phrase_span_ids"],
        train_clause_span_ids=train_dict["clause_span_ids"],
        train_subj_targets=train_dict["subj_targets"],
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
            "needed_train_docs": needed_train_docs,
            "seed": seed,
        },
    )
    cache.save(cache_path)
    cache.pin_for_cuda()
    print(f"[cache] Built and saved {cache_path} ({cache.num_train_docs} docs) in {time.time() - t0:.1f}s")
    return cache
