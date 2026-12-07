"""Unit tests for eval_proposed subject logit selection in scripts/eval_zero_pronoun.py."""

from types import SimpleNamespace
import torch
import torch.nn as nn

from scripts.eval_zero_pronoun import (
    _candidate_token_ids_proposed,
    _select_target_subj_pos,
    eval_proposed,
)
from src.constants import SUBJ_ID
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def _build_fixture():
    tok = ProposedIMETokenizer(max_vocab_size=2000, split_mode="B", freeze_vocab=False)
    zp_cases = [
        {
            "context": "雨が降った。したがって、傘をさした。",
            "target_clause": "傘をさした。",
            "correct_subject": "私",
            "distractor_subjects": ["犬"],
        }
    ]
    nc_pairs = [
        {
            "sentence_a": "私は本を読んだ。",
            "sentence_b": "私は本を読みました。",
        }
    ]
    for item in zp_cases:
        tok.encode_single(item["context"])
        tok.encode_single(item["correct_subject"])
        for d in item["distractor_subjects"]:
            tok.encode_single(d)
    for pair in nc_pairs:
        tok.encode_single(pair["sentence_a"])
        tok.encode_single(pair["sentence_b"])
    return tok, zp_cases, nc_pairs


def test_eval_proposed_uses_subj_logits_when_present() -> None:
    tok, zp_cases, nc_pairs = _build_fixture()
    pos_ids = _candidate_token_ids_proposed("私", tok)
    neg_ids = _candidate_token_ids_proposed("犬", tok)
    vocab_size = max(tok.vocab_size + 10, 512)
    hidden_size = 16

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            # lm_head logits deliberately favor distractor "犬"
            logits = torch.zeros(bsz, seq_len, vocab_size)
            logits[..., neg_ids] = 10.0
            # subj_logits favor correct subject "私"
            subj_logits = torch.zeros(bsz, seq_len, vocab_size)
            subj_logits[..., pos_ids] = 10.0
            hidden_states = torch.ones(bsz, seq_len, hidden_size)
            return SimpleNamespace(logits=logits, subj_logits=subj_logits, hidden_states=hidden_states)

    res = eval_proposed(DummyModel(), tok, zp_cases, nc_pairs, torch.device("cpu"))
    assert res["zero_pronoun_accuracy"] == 1.0
    assert "zero_pronoun_seq_accuracy" in res


def test_select_target_subj_pos_picks_target_clause_slot() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=2000, split_mode="B", freeze_vocab=False)
    context = "部屋に入った。しかし、まだ起動していない。"
    target_clause = "まだ起動していない。"
    batch = tok.batch_encode([context], max_len=64, device="cpu")
    ids = batch.input_ids[0]
    subj_positions = (ids == SUBJ_ID).nonzero(as_tuple=True)[0].tolist()
    assert len(subj_positions) >= 2

    selected = _select_target_subj_pos(context, target_clause, ids, tok)
    assert selected == subj_positions[-1]


def test_eval_proposed_uses_subj_predictor_when_no_subj_logits() -> None:
    tok, zp_cases, nc_pairs = _build_fixture()
    pos_ids = _candidate_token_ids_proposed("私", tok)
    neg_ids = _candidate_token_ids_proposed("犬", tok)
    vocab_size = max(tok.vocab_size + 10, 512)
    hidden_size = 16
    subj_in_dim = hidden_size // 2 + hidden_size // 4  # d_fact + d_social = 12

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.subj_predictor = nn.Linear(subj_in_dim, vocab_size, bias=False)
            with torch.no_grad():
                self.subj_predictor.weight.zero_()
                self.subj_predictor.weight[pos_ids, :] = 1.0

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            # lm_head logits deliberately favor distractor "犬"
            logits = torch.zeros(bsz, seq_len, vocab_size)
            logits[..., neg_ids] = 10.0
            hidden_states = torch.ones(bsz, seq_len, hidden_size)
            return SimpleNamespace(logits=logits, hidden_states=hidden_states)

    res = eval_proposed(DummyModel(), tok, zp_cases, nc_pairs, torch.device("cpu"))
    assert res["zero_pronoun_accuracy"] == 1.0
    assert "zero_pronoun_seq_accuracy" in res


def test_select_target_subj_pos_picks_target_clause_slot() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=2000, split_mode="B", freeze_vocab=False)
    context = "部屋に入った。しかし、まだ起動していない。"
    target_clause = "まだ起動していない。"
    batch = tok.batch_encode([context], max_len=64, device="cpu")
    ids = batch.input_ids[0]
    subj_positions = (ids == SUBJ_ID).nonzero(as_tuple=True)[0].tolist()
    assert len(subj_positions) >= 2

    selected = _select_target_subj_pos(context, target_clause, ids, tok)
    assert selected == subj_positions[-1]
