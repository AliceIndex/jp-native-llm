"""Unit tests for v2 ProposedIMETokenizer and predicate-centered <GA>/<WO>/<NI> rules."""

from pathlib import Path
import torch

from src.constants import (
    BOS_ID,
    EOS_ID,
    FIELD_ID,
    GA_ID,
    IGNORE_INDEX,
    NI_ID,
    PAD_ID,
    ROLE_CONTENT,
    ROLE_GA_SLOT,
    ROLE_HONORIFIC,
    ROLE_NI_SLOT,
    ROLE_TOPIC,
    ROLE_WO_SLOT,
    UNK_ID,
    WO_ID,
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


def test_special_token_id_alignment() -> None:
    tok = ProposedIMETokenizer()
    assert tok.token_to_id["<PAD>"] == PAD_ID == 0
    assert tok.token_to_id["<BOS>"] == BOS_ID == 1
    assert tok.token_to_id["<EOS>"] == EOS_ID == 2
    assert tok.token_to_id["<GA>"] == GA_ID == 3
    assert tok.token_to_id["<WO>"] == WO_ID == 4
    assert tok.token_to_id["<NI>"] == NI_ID == 5
    assert tok.token_to_id["<FIELD>"] == FIELD_ID == 6
    assert tok.token_to_id["<UNK>"] == UNK_ID == 7
    assert "<SUBJ>" not in tok.token_to_id


def test_case_slot_insertion_representative_sentences() -> None:
    tok = ProposedIMETokenizer(split_mode="B")

    # 1. Explicit agentive topic + explicit WO -> no slot insertion
    s1 = tok.encode_single("田中はリンゴを食べた。")
    assert not any(tid in s1["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s1["tokens"]
    tanaka_idx = s1["tokens"].index("田中")
    ringo_idx = s1["tokens"].index("リンゴ")
    assert s1["roles"][tanaka_idx] & ROLE_TOPIC
    assert s1["roles"][ringo_idx] & ROLE_WO_SLOT

    # 2. Ditransitive verb with all 3 arguments omitted -> <GA>, <WO>, <NI> before "もう"
    s2 = tok.encode_single("もう渡したよ。")
    mou_idx = s2["tokens"].index("もう")
    assert s2["tokens"][1:mou_idx] == ["<GA>", "<WO>", "<NI>"]
    assert s2["roles"][1] & ROLE_GA_SLOT
    assert s2["roles"][2] & ROLE_WO_SLOT
    assert s2["roles"][3] & ROLE_NI_SLOT

    # 3. Ditransitive verb with explicit NI and WO -> only <GA> inserted
    s3 = tok.encode_single("彼に本をあげた。")
    assert GA_ID in s3["ids"]
    assert WO_ID not in s3["ids"]
    assert NI_ID not in s3["ids"]
    assert s3["tokens"][s3["ids"].index(GA_ID) + 1] == "彼"
    assert s3["roles"][s3["tokens"].index("彼")] & ROLE_NI_SLOT
    assert s3["roles"][s3["tokens"].index("本")] & ROLE_WO_SLOT

    # 4. Multi-clause conjunction -> <GA> inserted after "、" and before "傘" (no <WO>)
    s4 = tok.encode_single("雨が降った。したがって、傘をさした。")
    assert GA_ID in s4["ids"]
    assert WO_ID not in s4["ids"]
    ga_idx = s4["ids"].index(GA_ID)
    assert s4["tokens"][ga_idx - 1] == "、"
    assert s4["tokens"][ga_idx + 1] == "傘"
    assert s4["roles"][ga_idx] & ROLE_GA_SLOT

    # 5. Adnominal/relative clause + outer topic -> no over-insertion
    s5 = tok.encode_single("私が昨日買った本は面白い。")
    assert not any(tid in s5["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s5["tokens"]

    # 6. Intransitive verb with explicit GA -> no <WO> over-insertion
    s6 = tok.encode_single("猫が鳴いた。")
    assert not any(tid in s6["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s6["tokens"]

    # 7. Existential/state verb with inanimate topic -> no slot insertion
    s7 = tok.encode_single("本は机の上にある。")
    assert not any(tid in s7["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s7["tokens"]

    # 8. V1 + て + donatory auxiliary with explicit NI -> <GA> and <WO> inserted, not <NI>
    s8 = tok.encode_single("先生に教えてもらった。")
    sensei_idx = s8["tokens"].index("先生")
    assert s8["tokens"][1:sensei_idx] == ["<GA>", "<WO>"]
    assert NI_ID not in s8["ids"]

    # 9. Temporal topic ("今日は") does not satisfy GA -> <GA>, <WO>, <NI> inserted
    s9 = tok.encode_single("今日はもう渡したよ。")
    assert s9["tokens"][1:4] == ["<GA>", "<WO>", "<NI>"]

    # 10. Temporal "週末に" does not satisfy NI; formal noun "つもりだ" keeps 行く as main predicate
    s10 = tok.encode_single("週末に友達と行くつもりだ。")
    assert s10["tokens"][1:3] == ["<GA>", "<NI>"]

    # 11. Full ditransitive clause with aspectual "〜ている" and adjective modifier -> no over-insertion
    s11 = tok.encode_single("鈴木が後輩の山田に新しいツールの使い方を説明している。")
    assert not any(tid in s11["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s11["tokens"]

    # 12. V1 + て + みる inherits transitive WO valence -> <GA>, <WO> inserted
    s12 = tok.encode_single("今朝さっそく淹れてみた。")
    assert s12["tokens"][1:3] == ["<GA>", "<WO>"]

    # 13. Transitive "初期化する" without explicit を gets <WO>; explicit データを移行した gets none
    s13a = tok.encode_single("インフラ担当がすでに初期化した。")
    assert WO_ID in s13a["ids"] and GA_ID not in s13a["ids"]
    s13b = tok.encode_single("インフラ担当がすでにデータを移行した。")
    assert not any(tid in s13b["ids"] for tid in (GA_ID, WO_ID, NI_ID)), s13b["tokens"]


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

    target_indices = [tokens.index(s) for s in ("大", "規模", "言語", "モデル")]
    target_phrases = {phrases[i] for i in target_indices}
    assert len(target_phrases) == 1, f"Expected single phrase ID, got {phrases} for {tokens}"


def test_honorific_and_case_particle_roles() -> None:
    tok = ProposedIMETokenizer()
    enc = tok.encode_single("先生がいらっしゃいました。")
    tokens = enc["tokens"]
    roles = enc["roles"]

    sensei_idx = tokens.index("先生")
    irasshai_idx = tokens.index("いらっしゃい")
    mashi_idx = tokens.index("まし")

    assert roles[sensei_idx] & ROLE_GA_SLOT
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
    assert "<GA>" not in decoded


def test_oov_character_fallback() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=32000, split_mode="A", freeze_vocab=False)
    tok.encode_single("超高速の戦闘艦を見た。")
    tok.freeze_vocab = True

    text = "私は超弩級戦艦を見た。"
    enc = tok.encode_single(text)
    tokens = enc["tokens"]
    ids = enc["ids"]
    roles = enc["roles"]
    phrases = enc["phrases"]

    start_idx = tokens.index("超")
    fallback_chars = tokens[start_idx : start_idx + 5]
    assert fallback_chars == ["超", "弩", "級", "戦", "艦"]

    assert ids[start_idx] != UNK_ID
    assert ids[start_idx + 1] == UNK_ID
    assert ids[start_idx + 2] == UNK_ID
    assert ids[start_idx + 3] != UNK_ID
    assert ids[start_idx + 4] != UNK_ID

    for offset in range(5):
        assert roles[start_idx + offset] & ROLE_CONTENT
    assert len(set(phrases[start_idx : start_idx + 5])) == 1
    assert enc["raw_char_count"] == len(text)


def test_multi_arg_drop_self_supervision() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=48000, split_mode="B", freeze_vocab=False)
    text = "田中は昨日、図書館へ行った。"

    eval_batch = tok.batch_encode([text], max_len=64, device="cpu", is_training=False)
    assert eval_batch.arg_targets is None
    assert GA_ID not in eval_batch.input_ids[0].tolist()
    tanaka_id = tok.token_to_id["田中"]

    train_batch = tok.batch_encode(
        [text], max_len=64, device="cpu", is_training=True, arg_drop_prob=1.0
    )
    ids = train_batch.input_ids[0].tolist()
    assert train_batch.arg_targets is not None
    assert train_batch.arg_targets.shape == (1, len(ids), 3)
    assert ids.count(GA_ID) == 1
    assert tanaka_id not in ids
    field_pos = ids.index(FIELD_ID)
    assert train_batch.arg_targets[0, field_pos].tolist() == [tanaka_id, IGNORE_INDEX, IGNORE_INDEX]
    for pos in range(len(ids)):
        if pos != field_pos:
            assert train_batch.arg_targets[0, pos].tolist() == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    # Multi-argument drop on ditransitive clause ("彼に本をあげた。")
    ditrans_text = "彼に本をあげた。"
    tok.encode_single(ditrans_text, max_len=64, is_training=False)
    kare_id = tok.token_to_id["彼"]
    hon_id = tok.token_to_id["本"]
    ditrans_enc = tok.encode_single(ditrans_text, max_len=64, is_training=True, arg_drop_prob=1.0)
    d_ids = ditrans_enc["ids"]
    assert d_ids.count(GA_ID) == 1
    assert d_ids.count(WO_ID) == 1
    assert d_ids.count(NI_ID) == 1
    d_field = d_ids.index(FIELD_ID)
    assert ditrans_enc["arg_targets"][d_field] == [IGNORE_INDEX, hon_id, kare_id]

    # Stochastic drop with explicit coreference context produces both dropped and kept samples
    coref_text = "田中は本を買った。田中は昨日、図書館へ行った。"
    dropped_count = 0
    for _ in range(30):
        enc = tok.encode_single(
            coref_text,
            max_len=64,
            is_training=True,
            arg_drop_prob=0.5,
            coref_drop_prob=0.70,
            non_coref_drop_prob=0.0,
        )
        if GA_ID in enc["ids"]:
            dropped_count += 1
            field_indices = [i for i, tid in enumerate(enc["ids"]) if tid == FIELD_ID]
            assert enc["arg_targets"][field_indices[1]][0] == tanaka_id
    assert 0 < dropped_count < 30


def test_coreference_prioritized_drop_and_compound_target() -> None:
    import random

    random.seed(123)
    tok = ProposedIMETokenizer(max_vocab_size=48000, split_mode="B", freeze_vocab=False)
    tok.encode_single("企画書を作成した。部長は企画書を確認した。")
    tok.freeze_vocab = True

    # First-mention only: suppressed at non_coref_drop_prob=0.05
    first_mention_drops = 0
    for _ in range(100):
        enc = tok.encode_single(
            "田中はリンゴを食べた。",
            max_len=64,
            is_training=True,
            arg_drop_prob=0.5,
            coref_drop_prob=0.70,
            non_coref_drop_prob=0.05,
        )
        if any(t[0] != IGNORE_INDEX or t[1] != IGNORE_INDEX for t in enc["arg_targets"]):
            first_mention_drops += 1
    assert first_mention_drops <= 15

    # Coreferent second clause: dropped frequently at coref_drop_prob=0.70 with copyable target
    coref_doc = "机の上に企画書がある。部長は企画書を確認した。"
    coref_wo_drops = 0
    kikakusho_id = tok.token_to_id["企画書"]
    for _ in range(60):
        enc = tok.encode_single(
            coref_doc,
            max_len=64,
            is_training=True,
            arg_drop_prob=0.5,
            coref_drop_prob=0.70,
            non_coref_drop_prob=0.0,
        )
        field_indices = [i for i, tid in enumerate(enc["ids"]) if tid == FIELD_ID]
        if len(field_indices) == 2 and enc["arg_targets"][field_indices[1]][1] != IGNORE_INDEX:
            coref_wo_drops += 1
            assert enc["arg_targets"][field_indices[1]][1] == kikakusho_id
    assert 20 <= coref_wo_drops <= 58
