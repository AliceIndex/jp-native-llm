"""Unit tests for v2 evaluation helpers and compatibility wrapper in scripts/eval_zero_pronoun.py."""

import torch
import torch.nn as nn

from scripts.eval_zero_pronoun import (
    _candidate_token_ids_proposed,
    _select_target_field_pos,
    eval_proposed,
)
from src.constants import FIELD_ID, GA_ID
from src.contracts import ModelOutput
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def _build_fixture():
    tok = ProposedIMETokenizer(max_vocab_size=2000, split_mode="B", freeze_vocab=False)
    zp_cases = [
        {
            "id": "v2_compat_01",
            "category": "single_arg_omission",
            "context": "雨が降った。",
            "target_clause": "したがって、傘をさした。",
            "expected_args": {"GA": "私", "WO": None, "NI": None},
        }
    ]
    nc_pairs = [
        {
            "id": "pair_01",
            "base_text": "私は本を読んだ。",
            "variant_text": "私は本を読みました。",
            "expected_high_similarity": "V_fact",
            "expected_shift": "V_social",
        }
    ]
    for item in zp_cases:
        tok.encode_single(item["context"] + item["target_clause"])
        for val in item["expected_args"].values():
            if val:
                tok.encode_single(val)
    for pair in nc_pairs:
        tok.encode_single(pair["base_text"])
        tok.encode_single(pair["variant_text"])
    return tok, zp_cases, nc_pairs


def test_eval_proposed_uses_arg_logits_when_present() -> None:
    tok, zp_cases, nc_pairs = _build_fixture()
    pos_id = _candidate_token_ids_proposed("私", tok)[0]
    distractor_id = _candidate_token_ids_proposed("傘", tok)[0]
    vocab_size = max(tok.vocab_size + 10, 512)
    hidden_size = 16

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.d_fact = 8
            self.d_social = 4

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            logits[..., distractor_id] = 10.0  # lm_head favors distractor

            field_positions = (batch.input_ids == FIELD_ID).nonzero(as_tuple=False)
            n_fields = field_positions.shape[0]
            arg_logits = torch.zeros(n_fields, 3, vocab_size)
            arg_logits[:, 0, pos_id] = 10.0  # GA channel favors "私"

            hidden_states = torch.ones(bsz, seq_len, hidden_size)
            return ModelOutput(
                logits=logits,
                hidden_states=hidden_states,
                arg_logits=arg_logits,
                arg_positions=field_positions,
            )

    res = eval_proposed(DummyModel(), tok, zp_cases, nc_pairs, torch.device("cpu"))
    assert res["ga_top1_acc"] == 1.0
    assert res["overall_arg_top1_acc"] == 1.0
    assert res["zero_pronoun_accuracy"] == 1.0


def test_select_target_field_pos_picks_final_clause_field() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=2000, split_mode="B", freeze_vocab=False)
    context = "部屋に入った。しかし、まだ起動していない。"
    batch = tok.batch_encode([context], max_len=64, device="cpu")
    ids = batch.input_ids[0]
    field_positions = (ids == FIELD_ID).nonzero(as_tuple=True)[0].tolist()
    assert len(field_positions) >= 2
    assert GA_ID in ids.tolist()

    selected = _select_target_field_pos(ids)
    assert selected == field_positions[-1]


def test_eval_proposed_falls_back_to_lm_head_when_arg_logits_none() -> None:
    tok, zp_cases, nc_pairs = _build_fixture()
    pos_id = _candidate_token_ids_proposed("私", tok)[0]
    vocab_size = max(tok.vocab_size + 10, 512)
    hidden_size = 16

    class DummyFallbackModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.d_fact = 8
            self.d_social = 4

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            logits[..., pos_id] = 10.0
            hidden_states = torch.ones(bsz, seq_len, hidden_size)
            return ModelOutput(logits=logits, hidden_states=hidden_states)

    res = eval_proposed(DummyFallbackModel(), tok, zp_cases, nc_pairs, torch.device("cpu"))
    assert res["ga_top1_acc"] == 1.0
    assert res["overall_arg_top1_acc"] == 1.0
