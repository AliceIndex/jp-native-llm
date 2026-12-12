"""Unit tests for compact .pt pre-tokenization cache, strip_slots repacking, and prepare_dataset."""

import json
from pathlib import Path
import torch

from scripts.build_vocab import build_vocab_from_texts
from scripts.prepare_dataset import prepare_dataset_files
from src.constants import FIELD_ID, GA_ID, NI_ID, PAD_ID, WO_ID
from src.data.pretokenized_cache import (
    PretokenizedDatasetCache,
    _parallel_encode_texts,
    evaluate_cached_val,
)
from src.model.proposed_lm import ProposedJapaneseLM


def _build_temp_vocab(tmp_path: Path, texts, vocab_size: int = 1024) -> Path:
    token_to_id, _ = build_vocab_from_texts(texts, target_vocab_size=vocab_size, split_mode="B")
    vocab_file = tmp_path / "vocab_v2.json"
    vocab_file.write_text(
        json.dumps({"max_vocab_size": vocab_size, "split_mode": "B", "token_to_id": token_to_id}),
        encoding="utf-8",
    )
    return vocab_file


def test_pretokenized_cache_roundtrip_and_batching(tmp_path: Path) -> None:
    texts = [
        "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "彼に本をあげた。",
        "雨が降った。そのため、試合は中止になった。",
    ] * 4  # 12 docs

    vocab_size = 1024
    vocab_file = _build_temp_vocab(tmp_path, texts, vocab_size=vocab_size)

    train_dict = _parallel_encode_texts(
        texts,
        vocab_path=str(vocab_file),
        max_vocab_size=vocab_size,
        split_mode="B",
        max_len=32,
        is_training=True,
        seed=42,
        num_workers=1,
        arg_drop_prob=1.0,
    )
    val_dict = _parallel_encode_texts(
        texts[:2],
        vocab_path=str(vocab_file),
        max_vocab_size=vocab_size,
        split_mode="B",
        max_len=32,
        is_training=False,
        seed=42,
        num_workers=1,
    )

    assert train_dict["input_ids"].dtype == torch.int32
    assert train_dict["role_ids"].dtype == torch.uint8
    assert train_dict["phrase_span_ids"].dtype == torch.int16
    assert train_dict["clause_span_ids"].dtype == torch.int16
    assert train_dict["arg_targets"].dtype == torch.int32
    assert train_dict["arg_targets"].shape == (12, 32, 3)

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
    )
    cache_path = cache.save(tmp_path / "cache.pt")
    loaded = PretokenizedDatasetCache.load(cache_path)

    assert loaded.num_train_docs == 12
    assert loaded.num_val_docs == 2

    batch, next_cursor = loaded.get_train_batch(cursor=10, batch_size=4, device=torch.device("cpu"))
    assert batch.input_ids.shape == (4, 32)
    assert batch.input_ids.dtype == torch.int64
    assert batch.role_ids.dtype == torch.uint8
    assert batch.phrase_span_ids.dtype == torch.int32
    assert batch.clause_span_ids.dtype == torch.int32
    assert batch.arg_targets is not None and batch.arg_targets.dtype == torch.int64
    assert next_cursor == 2  # wrapped around 12

    model = ProposedJapaneseLM(
        vocab_size=vocab_size, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    val_loss, val_bpc = evaluate_cached_val(
        model, loaded, batch_size=2, device=torch.device("cpu"), amp_enabled=False
    )
    assert val_loss > 0.0
    assert val_bpc > 0.0


def test_split_pt_save_load_and_strip_slots_repacking(tmp_path: Path) -> None:
    texts = [
        "もう渡したよ。",
        "彼に本をあげた。",
        "雨が降った。したがって、傘をさした。",
        "先生に教えてもらった。",
    ]
    vocab_size = 1024
    vocab_file = _build_temp_vocab(tmp_path, texts, vocab_size=vocab_size)

    cfg = {
        "tokenizer": {
            "max_vocab_size": vocab_size,
            "split_mode": "B",
            "vocab_path": str(vocab_file),
        },
        "model": {"max_seq_len": 32},
    }
    train_pt = tmp_path / "train_tokens.pt"
    val_pt = tmp_path / "val_tokens.pt"
    prepare_dataset_files(
        cfg=cfg,
        train_output=train_pt,
        val_output=val_pt,
        arg_drop_prob=1.0,
        seed=42,
        num_workers=1,
        texts_override=(texts[:2], texts),
    )
    assert train_pt.is_file() and val_pt.is_file()

    reloaded = PretokenizedDatasetCache.load_split_pt(train_pt, val_pt, mmap=True)
    assert reloaded.num_train_docs == 4
    assert reloaded.num_val_docs == 2

    raw_batch, _ = reloaded.get_train_batch(
        cursor=0, batch_size=4, device=torch.device("cpu"), strip_slots=False
    )
    stripped_batch, _ = reloaded.get_train_batch(
        cursor=0, batch_size=4, device=torch.device("cpu"), strip_slots=True
    )

    slot_ids = {GA_ID, WO_ID, NI_ID, FIELD_ID}
    assert any(tid in raw_batch.input_ids[0].tolist() for tid in slot_ids)
    assert stripped_batch.arg_targets is None

    for row_idx in range(4):
        raw_seq = raw_batch.input_ids[row_idx].tolist()
        expected_kept = [tid for tid in raw_seq if tid not in slot_ids and tid != PAD_ID]
        stripped_seq = stripped_batch.input_ids[row_idx].tolist()
        actual_non_pad = [tid for tid in stripped_seq if tid != PAD_ID]
        assert actual_non_pad == expected_kept
        # Ensure all padding is strictly right-aligned
        first_pad = stripped_seq.index(PAD_ID) if PAD_ID in stripped_seq else len(stripped_seq)
        assert all(tid == PAD_ID for tid in stripped_seq[first_pad:])
        assert not any(tid in slot_ids for tid in stripped_seq)

    model = ProposedJapaneseLM(
        vocab_size=vocab_size, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    out = model(stripped_batch)
    assert out.arg_positions is not None and out.arg_positions.shape[0] == 0

    val_loss, val_bpc = evaluate_cached_val(
        model, reloaded, batch_size=2, device=torch.device("cpu"), amp_enabled=False, strip_slots=True
    )
    assert val_loss > 0.0 and val_bpc > 0.0
