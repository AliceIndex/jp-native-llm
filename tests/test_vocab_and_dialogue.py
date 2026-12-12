"""Unit tests for RealPersonaChat session formatting, fixed vocab builder, and vocab_path loading."""

import json
from pathlib import Path
import pytest

from scripts.build_vocab import build_vocab_from_texts, resolve_vocab_output_paths, save_vocab_and_meta
from scripts.train_compare import format_dialogue_session
from src.constants import BOS_ID, EOS_ID, FIELD_ID, GA_ID, NI_ID, PAD_ID, UNK_ID, WO_ID
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_format_dialogue_session_conversations_and_utterances() -> None:
    jiniac_row = {
        "conversations": [
            {
                "from": "user",
                "value": "あなたはチャットボットです。\n以下の人物設定に基づいてロールプレイを行います。\n・趣味は読書\n\nこんにちは！",
            },
            {"from": "assistant", "value": "こんにちは！今日はいい天気ですね。"},
            {"from": "user", "value": "そうですね、散歩に行きました。"},
        ]
    }
    formatted = format_dialogue_session(jiniac_row, text_col="conversations")
    assert "あなたはチャットボットです" not in formatted
    assert formatted == "こんにちは！\nこんにちは！今日はいい天気ですね。\nそうですね、散歩に行きました。"

    nu_row = {
        "utterances": [
            {"text": "おはよう！"},
            {"text": "おはよう、よく眠れた？"},
        ]
    }
    assert format_dialogue_session(nu_row, text_col="utterances") == "おはよう！\nおはよう、よく眠れた？"


def test_build_vocab_and_fixed_reload_roundtrip(tmp_path: Path) -> None:
    texts = [
        "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "マジで！？それめっちゃ面白いじゃん！明日また話そうよ。",
        "政府は本日の閣議において新たな経済対策を決定した。",
    ]
    target_size = 2048
    token_to_id, stats = build_vocab_from_texts(texts, target_vocab_size=target_size, split_mode="B")
    assert len(token_to_id) == target_size
    assert stats["actual_vocab_size"] == target_size

    vocab_path, meta_path = save_vocab_and_meta(
        token_to_id=token_to_id,
        stats=stats,
        cfg={"data": {"datasets": [{"name": "dummy", "prob": 1.0}]}},
        target_vocab_size=target_size,
        split_mode="B",
        num_docs=len(texts),
        seed=42,
        output_path=str(tmp_path / "vocab.json"),
        meta_output_path=str(tmp_path / "vocab_meta.json"),
    )
    assert vocab_path.exists()
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "colloquial_coverage" in meta
    assert "literary_coverage" in meta

    tok = ProposedIMETokenizer(max_vocab_size=target_size, split_mode="B", vocab_path=str(vocab_path))
    assert tok.freeze_vocab is True
    assert tok.vocab_size == target_size
    assert tok.token_to_id["<PAD>"] == PAD_ID == 0
    assert tok.token_to_id["<BOS>"] == BOS_ID == 1
    assert tok.token_to_id["<EOS>"] == EOS_ID == 2
    assert tok.token_to_id["<GA>"] == GA_ID == 3
    assert tok.token_to_id["<WO>"] == WO_ID == 4
    assert tok.token_to_id["<NI>"] == NI_ID == 5
    assert tok.token_to_id["<FIELD>"] == FIELD_ID == 6
    assert tok.token_to_id["<UNK>"] == UNK_ID == 7
    assert "<SUBJ>" not in tok.token_to_id
    assert tok.token_to_id["<RESERVED_8>"] == 8
    assert tok.token_to_id["<RESERVED_31>"] == 31

    sample = "太郎は駅へ急いだ。"
    enc = tok.encode_single(sample, max_len=64)
    decoded = tok.decode(enc["ids"], skip_special_tokens=True)
    assert decoded == sample


def test_tokenizer_vocab_size_mismatch_raises(tmp_path: Path) -> None:
    texts = ["テスト文章です。"]
    token_to_id, _ = build_vocab_from_texts(texts, target_vocab_size=1024, split_mode="B")
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text(
        json.dumps({"max_vocab_size": 1024, "split_mode": "B", "token_to_id": token_to_id}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="vocab_size mismatch"):
        ProposedIMETokenizer(max_vocab_size=2048, split_mode="B", vocab_path=str(vocab_file))


def test_resolve_vocab_output_paths_v2_defaults() -> None:
    vocab_48k, meta_48k = resolve_vocab_output_paths(cfg={}, target_vocab_size=48000)
    assert vocab_48k == "data/vocab_v2.json"
    assert meta_48k == "data/vocab_v2_meta.json"

    vocab_64k, meta_64k = resolve_vocab_output_paths(cfg={}, target_vocab_size=64000)
    assert vocab_64k == "data/vocab_64k.json"
    assert meta_64k == "data/vocab_64k_meta.json"


def test_build_vocab_48k_preserves_fallback_characters() -> None:
    texts = [
        "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "マジで！？それめっちゃ面白いじゃん！明日また話そうよ。",
    ]
    token_to_id, stats = build_vocab_from_texts(texts, target_vocab_size=48000, split_mode="B")
    assert len(token_to_id) == 48000
    assert stats["actual_vocab_size"] == 48000
    for ch in ("a", "Z", "あ", "ん", "ア", "ン", "。", "、"):
        assert ch in token_to_id
