"""Parallel pre-tokenization and compact .pt caching for high-throughput GPU training."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from src.constants import FIELD_ID, GA_ID, IGNORE_INDEX, NI_ID, PAD_ID, WO_ID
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


def _encode_chunk_worker(args: Tuple[List[str], bool, int, float]) -> Dict[str, Any]:
    texts, is_training, chunk_seed, arg_drop_prob = args
    assert _WORKER_TOKENIZER is not None
    random.seed(chunk_seed)
    return _encode_texts_to_dict(
        _WORKER_TOKENIZER,
        texts,
        _WORKER_MAX_LEN,
        is_training,
        arg_drop_prob=arg_drop_prob,
    )


def _encode_texts_to_dict(
    tokenizer: ProposedIMETokenizer,
    texts: List[str],
    max_len: int,
    is_training: bool,
    arg_drop_prob: float = 0.5,
) -> Dict[str, Any]:
    """Encode texts into compact integer tensors (int32/int16/uint8) for disk and RAM efficiency."""
    n = len(texts)
    input_ids = torch.full((n, max_len), PAD_ID, dtype=torch.int32)
    role_ids = torch.zeros((n, max_len), dtype=torch.uint8)
    phrase_span_ids = torch.zeros((n, max_len), dtype=torch.int16)
    clause_span_ids = torch.zeros((n, max_len), dtype=torch.int16)
    arg_targets = torch.full((n, max_len, 3), IGNORE_INDEX, dtype=torch.int32)
    raw_char_counts = torch.zeros((n,), dtype=torch.int32)

    for i, text in enumerate(texts):
        enc = tokenizer.encode_single(
            text, max_len=max_len, is_training=is_training, arg_drop_prob=arg_drop_prob
        )
        length = len(enc["ids"])
        input_ids[i, :length] = torch.tensor(enc["ids"], dtype=torch.int32)
        role_ids[i, :length] = torch.tensor(enc["roles"], dtype=torch.uint8)
        phrase_span_ids[i, :length] = torch.tensor(enc["phrases"], dtype=torch.int32).clamp(
            0, 32767
        ).to(torch.int16)
        clause_span_ids[i, :length] = torch.tensor(enc["clauses"], dtype=torch.int32).clamp(
            0, 32767
        ).to(torch.int16)
        if is_training:
            arg_targets[i, :length] = torch.tensor(enc["arg_targets"], dtype=torch.int32)
        raw_char_counts[i] = int(enc["raw_char_count"])

    return {
        "input_ids": input_ids,
        "role_ids": role_ids,
        "phrase_span_ids": phrase_span_ids,
        "clause_span_ids": clause_span_ids,
        "arg_targets": arg_targets,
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
    arg_drop_prob: float = 0.5,
) -> Dict[str, Any]:
    if not texts:
        return _encode_texts_to_dict(
            ProposedIMETokenizer(
                max_vocab_size=max_vocab_size, split_mode=split_mode, vocab_path=vocab_path
            ),
            [],
            max_len,
            is_training,
            arg_drop_prob=arg_drop_prob,
        )

    workers = num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
    if workers <= 1 or len(texts) < 64:
        random.seed(seed)
        tok = ProposedIMETokenizer(
            max_vocab_size=max_vocab_size, split_mode=split_mode, vocab_path=vocab_path
        )
        return _encode_texts_to_dict(
            tok, texts, max_len, is_training, arg_drop_prob=arg_drop_prob
        )

    chunk_size = max(1, math.ceil(len(texts) / workers))
    chunks = [
        (texts[i : i + chunk_size], is_training, seed + idx, arg_drop_prob)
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
        "arg_targets": torch.cat([p["arg_targets"] for p in parts], dim=0),
        "raw_char_counts": torch.cat([p["raw_char_counts"] for p in parts], dim=0),
    }


def strip_slots_from_tensors(
    input_ids: torch.Tensor,
    role_ids: torch.Tensor,
    phrase_span_ids: torch.Tensor,
    clause_span_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized dynamic removal of <GA>/<WO>/<NI>/<FIELD> slots with left-repacking."""
    keep = (
        (input_ids != GA_ID)
        & (input_ids != WO_ID)
        & (input_ids != NI_ID)
        & (input_ids != FIELD_ID)
    )
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
    kept_len = keep.sum(dim=1)
    seq_len = input_ids.shape[1]
    valid_pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < kept_len.unsqueeze(1)

    new_input_ids = torch.gather(input_ids, 1, order).masked_fill(~valid_pos, PAD_ID)
    new_role_ids = torch.gather(role_ids, 1, order).masked_fill(~valid_pos, 0)
    new_phrase_span_ids = torch.gather(phrase_span_ids, 1, order).masked_fill(~valid_pos, 0)
    new_clause_span_ids = torch.gather(clause_span_ids, 1, order).masked_fill(~valid_pos, 0)
    return new_input_ids, new_role_ids, new_phrase_span_ids, new_clause_span_ids


def _load_pt_dict(path: Path, mmap: bool = True) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def _to_char_count_list(counts: Union[torch.Tensor, List[int]], idx: Any) -> List[int]:
    if isinstance(counts, torch.Tensor):
        return [int(x) for x in counts[idx].tolist()]
    if isinstance(idx, slice):
        return [int(x) for x in counts[idx]]
    return [int(counts[i]) for i in idx]


@dataclass
class PretokenizedDatasetCache:
    """Compact pre-tokenized tensor cache for zero-CPU-overhead GPU training loops."""

    train_input_ids: torch.Tensor
    train_role_ids: torch.Tensor
    train_phrase_span_ids: torch.Tensor
    train_clause_span_ids: torch.Tensor
    train_arg_targets: torch.Tensor
    train_raw_char_counts: Union[torch.Tensor, List[int]]
    val_input_ids: torch.Tensor
    val_role_ids: torch.Tensor
    val_phrase_span_ids: torch.Tensor
    val_clause_span_ids: torch.Tensor
    val_raw_char_counts: Union[torch.Tensor, List[int]]
    metadata: Optional[Dict[str, Any]] = None
    pinned: bool = False

    def pin_for_cuda(self) -> None:
        if self.pinned or not torch.cuda.is_available():
            return
        self.train_input_ids = self.train_input_ids.pin_memory()
        self.train_role_ids = self.train_role_ids.pin_memory()
        self.train_phrase_span_ids = self.train_phrase_span_ids.pin_memory()
        self.train_clause_span_ids = self.train_clause_span_ids.pin_memory()
        self.train_arg_targets = self.train_arg_targets.pin_memory()
        self.pinned = True

    @property
    def num_train_docs(self) -> int:
        return int(self.train_input_ids.shape[0])

    @property
    def num_val_docs(self) -> int:
        return int(self.val_input_ids.shape[0])

    def _to_model_batch(
        self,
        input_ids: torch.Tensor,
        role_ids: torch.Tensor,
        phrase_span_ids: torch.Tensor,
        clause_span_ids: torch.Tensor,
        raw_char_counts: List[int],
        device: torch.device,
        arg_targets: Optional[torch.Tensor] = None,
        strip_slots: bool = False,
    ) -> ModelInputBatch:
        non_blocking = device.type == "cuda"
        dev_input_ids = input_ids.to(device=device, dtype=torch.int64, non_blocking=non_blocking)
        dev_role_ids = role_ids.to(device=device, dtype=torch.uint8, non_blocking=non_blocking)
        dev_phrase_ids = phrase_span_ids.to(
            device=device, dtype=torch.int32, non_blocking=non_blocking
        )
        dev_clause_ids = clause_span_ids.to(
            device=device, dtype=torch.int32, non_blocking=non_blocking
        )
        dev_arg_targets = (
            arg_targets.to(device=device, dtype=torch.int64, non_blocking=non_blocking)
            if arg_targets is not None and not strip_slots
            else None
        )

        if strip_slots:
            dev_input_ids, dev_role_ids, dev_phrase_ids, dev_clause_ids = strip_slots_from_tensors(
                dev_input_ids, dev_role_ids, dev_phrase_ids, dev_clause_ids
            )

        return ModelInputBatch(
            input_ids=dev_input_ids,
            role_ids=dev_role_ids,
            phrase_span_ids=dev_phrase_ids,
            clause_span_ids=dev_clause_ids,
            raw_char_counts=raw_char_counts,
            arg_targets=dev_arg_targets,
        )

    def get_train_batch(
        self,
        cursor: int,
        batch_size: int,
        device: torch.device,
        strip_slots: bool = False,
    ) -> Tuple[ModelInputBatch, int]:
        n = self.num_train_docs
        if cursor + batch_size <= n:
            idx: Any = slice(cursor, cursor + batch_size)
            next_cursor = cursor + batch_size
        else:
            idx = [(cursor + k) % n for k in range(batch_size)]
            next_cursor = (cursor + batch_size) % n

        raw_counts = _to_char_count_list(self.train_raw_char_counts, idx)
        batch = self._to_model_batch(
            self.train_input_ids[idx],
            self.train_role_ids[idx],
            self.train_phrase_span_ids[idx],
            self.train_clause_span_ids[idx],
            raw_counts,
            device=device,
            arg_targets=self.train_arg_targets[idx],
            strip_slots=strip_slots,
        )
        return batch, next_cursor

    def get_val_batch(
        self,
        start: int,
        batch_size: int,
        device: torch.device,
        strip_slots: bool = False,
    ) -> ModelInputBatch:
        sl = slice(start, min(start + batch_size, self.num_val_docs))
        raw_counts = _to_char_count_list(self.val_raw_char_counts, sl)
        return self._to_model_batch(
            self.val_input_ids[sl],
            self.val_role_ids[sl],
            self.val_phrase_span_ids[sl],
            self.val_clause_span_ids[sl],
            raw_counts,
            device=device,
            arg_targets=None,
            strip_slots=strip_slots,
        )

    def save_split_pt(self, train_path: Path, val_path: Path) -> Tuple[Path, Path]:
        """Save compact train_tokens.pt and val_tokens.pt binary tensor files."""
        train_path.parent.mkdir(parents=True, exist_ok=True)
        val_path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata or {})
        torch.save(
            {
                "input_ids": self.train_input_ids,
                "role_ids": self.train_role_ids,
                "phrase_span_ids": self.train_phrase_span_ids,
                "clause_span_ids": self.train_clause_span_ids,
                "arg_targets": self.train_arg_targets,
                "raw_char_counts": self.train_raw_char_counts,
                "metadata": meta,
            },
            train_path,
        )
        torch.save(
            {
                "input_ids": self.val_input_ids,
                "role_ids": self.val_role_ids,
                "phrase_span_ids": self.val_phrase_span_ids,
                "clause_span_ids": self.val_clause_span_ids,
                "raw_char_counts": self.val_raw_char_counts,
                "metadata": meta,
            },
            val_path,
        )
        return train_path, val_path

    @classmethod
    def load_split_pt(
        cls,
        train_path: Path,
        val_path: Path,
        mmap: bool = True,
    ) -> "PretokenizedDatasetCache":
        """Load train_tokens.pt and val_tokens.pt (memory-mapped when supported)."""
        tr = _load_pt_dict(train_path, mmap=mmap)
        va = _load_pt_dict(val_path, mmap=mmap)
        return cls(
            train_input_ids=tr["input_ids"],
            train_role_ids=tr["role_ids"],
            train_phrase_span_ids=tr["phrase_span_ids"],
            train_clause_span_ids=tr["clause_span_ids"],
            train_arg_targets=tr["arg_targets"],
            train_raw_char_counts=tr["raw_char_counts"],
            val_input_ids=va["input_ids"],
            val_role_ids=va["role_ids"],
            val_phrase_span_ids=va["phrase_span_ids"],
            val_clause_span_ids=va["clause_span_ids"],
            val_raw_char_counts=va["raw_char_counts"],
            metadata=tr.get("metadata") or va.get("metadata"),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "train_input_ids": self.train_input_ids,
                "train_role_ids": self.train_role_ids,
                "train_phrase_span_ids": self.train_phrase_span_ids,
                "train_clause_span_ids": self.train_clause_span_ids,
                "train_arg_targets": self.train_arg_targets,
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
    def load(cls, path: Path, mmap: bool = False) -> "PretokenizedDatasetCache":
        data = _load_pt_dict(path, mmap=mmap)
        return cls(
            train_input_ids=data["train_input_ids"],
            train_role_ids=data["train_role_ids"],
            train_phrase_span_ids=data["train_phrase_span_ids"],
            train_clause_span_ids=data["train_clause_span_ids"],
            train_arg_targets=data["train_arg_targets"],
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
    strip_slots: bool = False,
) -> Tuple[float, float]:
    """Evaluate validation loss and BPC directly from pre-tokenized cache tensors."""
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_chars = 0

    for i in range(0, cache.num_val_docs, batch_size):
        batch = cache.get_val_batch(i, batch_size, device, strip_slots=strip_slots)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype, enabled=(amp_enabled and device.type == "cuda")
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
    from src.data.stream_loader import stream_texts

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
            "needed_train_docs": needed_train_docs,
            "seed": seed,
        },
    )
    cache.save(cache_path)
    cache.pin_for_cuda()
    print(f"[cache] Built and saved {cache_path} ({cache.num_train_docs} docs) in {time.time() - t0:.1f}s")
    return cache
