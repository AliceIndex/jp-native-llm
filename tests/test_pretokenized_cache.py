"""Unit tests for parallel pre-tokenization cache and cached validation."""

from pathlib import Path
import torch

from scripts.build_vocab import build_vocab_from_texts
from src.data.pretokenized_cache import (
    PretokenizedDatasetCache,
    _parallel_encode_texts,
    evaluate_cached_val,
)
from src.model.proposed_lm import ProposedJapaneseLM


def test_pretokenized_cache_roundtrip_and_batching(tmp_path: Path) -> None:
    texts = [
        "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "花子は手紙を書いた。そして、ポストに投函した。",
        "雨が降った。そのため、試合は中止になった。",
    ] * 4  # 12 docs

    vocab_size = 1024
    token_to_id, _ = build_vocab_from_texts(texts, target_vocab_size=vocab_size, split_mode="B")
    vocab_file = tmp_path / "vocab.json"
    import json

    vocab_file.write_text(
        json.dumps({"max_vocab_size": vocab_size, "split_mode": "B", "token_to_id": token_to_id}),
        encoding="utf-8",
    )

    train_dict = _parallel_encode_texts(
        texts,
        vocab_path=str(vocab_file),
        max_vocab_size=vocab_size,
        split_mode="B",
        max_len=32,
        is_training=True,
        seed=42,
        num_workers=1,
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
    )
    cache_path = cache.save(tmp_path / "cache.pt")
    loaded = PretokenizedDatasetCache.load(cache_path)

    assert loaded.num_train_docs == 12
    assert loaded.num_val_docs == 2

    batch, next_cursor = loaded.get_train_batch(cursor=10, batch_size=4, device=torch.device("cpu"))
    assert batch.input_ids.shape == (4, 32)
    assert next_cursor == 2  # wrapped around 12

    model = ProposedJapaneseLM(
        vocab_size=vocab_size, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    val_loss, val_bpc = evaluate_cached_val(
        model, loaded, batch_size=2, device=torch.device("cpu"), amp_enabled=False
    )
    assert val_loss > 0.0
    assert val_bpc > 0.0
