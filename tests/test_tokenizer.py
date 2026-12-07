"""Unit tests for ProposedIMETokenizer and linguistic rules."""

from pathlib import Path
import torch

from src.constants import (
    FIELD_ID,
    IGNORE_INDEX,
    ROLE_CONTENT,
    ROLE_HONORIFIC,
    ROLE_SUBJ_SLOT,
    SUBJ_ID,
    UNK_ID,
)
from src.contracts import ModelInputBatch
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_tensor_contract_and_shapes() -> None:
    tok = ProposedIMETokenizer()
    texts = [
        "私は学生です。",
        "今日はとても良い天気ですね。",
        "猫が鳴いた。犬が走った。",
    ]
    batch = tok.batch_encode(texts, max_len=64, device="cpu")
    assert isinstance(batch, ModelInputBatch)

    seq_len = batch.input_ids.shape[1]
    assert batch.input_ids.shape == (3, seq_len)
    assert batch.role_ids.shape == (3, seq_len)
    assert batch.phrase_span_ids.shape == (3, seq_len)
    assert batch.clause_span_ids.shape == (3, seq_len)

    assert batch.input_ids.dtype == torch.int64
    assert batch.role_ids.dtype == torch.uint8
    assert batch.phrase_span_ids.dtype == torch.int32
    assert batch.clause_span_ids.dtype == torch.int32


def test_zero_pronoun_subj_insertion() -> None:
    tok = ProposedIMETokenizer()

    # 明示的主語がある文では <SUBJ> が挿入されない
    explicit = tok.encode_single("私は昨日、図書館へ行った。")
    assert SUBJ_ID not in explicit["ids"], f"Unexpected <SUBJ> in: {explicit['tokens']}"

    # 接続詞後に主語が省略された文では「したがって、」の直後に <SUBJ> が挿入される
    omitted = tok.encode_single("雨が降った。したがって、傘をさした。")
    assert SUBJ_ID in omitted["ids"], f"Expected <SUBJ> in: {omitted['tokens']}"
    subj_idx = omitted["ids"].index(SUBJ_ID)
    assert omitted["tokens"][subj_idx - 1] == "、"
    assert omitted["tokens"][subj_idx + 1] == "傘"
    assert omitted["roles"][subj_idx] & ROLE_SUBJ_SLOT


def test_clause_and_field_boundaries() -> None:
    tok = ProposedIMETokenizer()
    enc = tok.encode_single("猫が鳴いた。犬が走った。")
    tokens = enc["tokens"]
    ids = enc["ids"]
    clauses = enc["clauses"]

    first_period_idx = tokens.index("。")
    assert ids[first_period_idx + 1] == FIELD_ID
    assert tokens[first_period_idx + 1] == "<FIELD>"

    neko_idx = tokens.index("猫")
    inu_idx = tokens.index("犬")
    assert clauses[neko_idx] == 1
    assert clauses[first_period_idx + 1] == 1
    assert clauses[inu_idx] == 2


def test_compound_noun_phrase_grouping() -> None:
    tok = ProposedIMETokenizer(split_mode="A")
    enc = tok.encode_single("大規模言語モデル")
    tokens = enc["tokens"]
    phrases = enc["phrases"]

    # <BOS> と <EOS> を除いた複合名詞トークンが同一 phrase_span_id にまとまっている
    target_indices = [tokens.index(s) for s in ("大", "規模", "言語", "モデル")]
    target_phrases = {phrases[i] for i in target_indices}
    assert len(target_phrases) == 1, f"Expected single phrase ID, got {phrases} for {tokens}"


def test_honorific_and_subject_particle_roles() -> None:
    tok = ProposedIMETokenizer()
    enc = tok.encode_single("先生がいらっしゃいました。")
    tokens = enc["tokens"]
    roles = enc["roles"]

    sensei_idx = tokens.index("先生")
    irasshai_idx = tokens.index("いらっしゃい")
    mashi_idx = tokens.index("まし")

    assert roles[sensei_idx] & ROLE_SUBJ_SLOT
    assert roles[irasshai_idx] & ROLE_HONORIFIC
    assert roles[mashi_idx] & ROLE_HONORIFIC


def test_vocab_save_load_and_freeze(tmp_path: Path) -> None:
    tok = ProposedIMETokenizer()
    tok.encode_single("私は学生です。")
    vocab_file = tmp_path / "vocab.json"
    tok.save_vocab(str(vocab_file))

    loaded = ProposedIMETokenizer.load_vocab(str(vocab_file), freeze_vocab=True)
    initial_vocab_size = loaded.vocab_size

    enc = loaded.encode_single("宇宙船が飛んだ。")
    assert loaded.vocab_size == initial_vocab_size
    assert UNK_ID in enc["ids"]

    decoded = loaded.decode(enc["ids"], skip_special_tokens=True)
    assert "<BOS>" not in decoded
    assert "<EOS>" not in decoded
    assert "<FIELD>" not in decoded


def test_oov_character_fallback() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=32000, split_mode="A", freeze_vocab=False)
    # 構成文字の一部だけ語彙に登録（「超」「戦」「艦」は登録、「弩」「級」および「戦艦」は未登録）
    tok.encode_single("超高速の戦闘艦を見た。")
    tok.freeze_vocab = True

    text = "私は超弩級戦艦を見た。"
    enc = tok.encode_single(text)
    tokens = enc["tokens"]
    ids = enc["ids"]
    roles = enc["roles"]
    phrases = enc["phrases"]

    # 「超弩級戦艦」が丸ごと1つの UNK_ID ではなく、1文字ずつ5トークンにフォールバックされる
    start_idx = tokens.index("超")
    fallback_chars = tokens[start_idx : start_idx + 5]
    assert fallback_chars == ["超", "弩", "級", "戦", "艦"]

    # 既知文字（「超」「戦」「艦」）は既知ID、未知文字（「弩」「級」）のみ UNK_ID
    assert ids[start_idx] != UNK_ID
    assert ids[start_idx + 1] == UNK_ID
    assert ids[start_idx + 2] == UNK_ID
    assert ids[start_idx + 3] != UNK_ID
    assert ids[start_idx + 4] != UNK_ID

    # 全5文字が ROLE_CONTENT と同一 phrase_span_id を保持している
    for offset in range(5):
        assert roles[start_idx + offset] & ROLE_CONTENT
    assert len(set(phrases[start_idx : start_idx + 5])) == 1
    assert enc["raw_char_count"] == len(text)


def test_subject_drop_self_supervision() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=32000, split_mode="B", freeze_vocab=False)
    text = "田中は昨日、図書館へ行った。"

    # Warm up vocabulary so "田中" has a known token ID
    eval_batch = tok.batch_encode([text], max_len=64, device="cpu", is_training=False)
    assert eval_batch.subj_targets is None
    assert SUBJ_ID not in eval_batch.input_ids[0].tolist()
    tanaka_id = tok.token_to_id["田中"]

    # Deterministic drop (subject_drop_prob=1.0) during training
    train_batch = tok.batch_encode(
        [text], max_len=64, device="cpu", is_training=True, subject_drop_prob=1.0
    )
    ids = train_batch.input_ids[0].tolist()
    assert train_batch.subj_targets is not None
    targets = train_batch.subj_targets[0].tolist()

    assert SUBJ_ID in ids
    assert FIELD_ID in ids
    assert tanaka_id not in ids
    field_pos = ids.index(FIELD_ID)
    assert targets[field_pos] == tanaka_id
    for pos, tgt in enumerate(targets):
        if pos != field_pos:
            assert tgt == IGNORE_INDEX

    # Stochastic drop (default 0.5) produces both dropped and kept samples
    dropped_count = 0
    for _ in range(30):
        enc = tok.encode_single(text, max_len=64, is_training=True, subject_drop_prob=0.5)
        if SUBJ_ID in enc["ids"]:
            dropped_count += 1
            pos = enc["ids"].index(FIELD_ID)
            assert enc["subj_targets"][pos] == tanaka_id
    assert 0 < dropped_count < 30
