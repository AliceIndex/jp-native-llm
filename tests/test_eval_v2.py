"""Unit tests for v2 benchmark schema, Multi-Role Pointer evaluation, and baseline comparison."""

from collections import Counter
from pathlib import Path
import torch
import torch.nn as nn

from scripts.eval_zero_pronoun import (
    _candidate_token_ids_proposed,
    eval_baseline_v2,
    eval_proposed_v2,
    load_benchmark_v2,
    print_comparison_table_v2,
)
from src.constants import FIELD_ID
from src.contracts import ModelOutput
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_load_v2_benchmark_schema() -> None:
    arg_tasks, pairs, source = load_benchmark_v2("data/eval_benchmark_ja_v2.json")
    assert Path(source).as_posix() == "data/eval_benchmark_ja_v2.json"
    assert len(arg_tasks) == 12
    assert len(pairs) == 3

    cat_counts = Counter(t["category"] for t in arg_tasks)
    assert cat_counts["single_arg_omission"] == 4
    assert cat_counts["multi_arg_omission"] == 4
    assert cat_counts["honorific_perspective"] == 4

    for task in arg_tasks:
        assert set(task["expected_args"].keys()) == {"GA", "WO", "NI"}
        assert any(v is not None for v in task["expected_args"].values())


def _prepare_v2_tokenizer_and_data():
    arg_tasks, pairs, _ = load_benchmark_v2("data/eval_benchmark_ja_v2.json")
    tok = ProposedIMETokenizer(max_vocab_size=4096, split_mode="B", freeze_vocab=False)
    for task in arg_tasks:
        tok.encode_single(task["context"] + task["target_clause"])
        for val in task["expected_args"].values():
            if val:
                tok.encode_single(val)
    for pair in pairs:
        tok.encode_single(pair["base_text"])
        tok.encode_single(pair["variant_text"])
    return tok, arg_tasks, pairs


def test_eval_proposed_v2_perfect_and_partial_metrics() -> None:
    tok, arg_tasks, pairs = _prepare_v2_tokenizer_and_data()
    vocab_size = tok.max_vocab_size
    hidden_size = 16  # d_fact=8, d_social=4, d_modality=4

    # Precompute expected token IDs keyed by full encoded sequence length/tokens
    task_gold = {}
    for task in arg_tasks:
        full_text = task["context"] + task["target_clause"]
        ids = tuple(tok.encode_single(full_text, max_len=256)["ids"])
        gold_ids = []
        for role in ("GA", "WO", "NI"):
            val = task["expected_args"][role]
            gold_ids.append(_candidate_token_ids_proposed(val, tok)[0] if val else None)
        task_gold[ids] = gold_ids

    pair_lookup = {}
    for idx, pair in enumerate(pairs):
        pair_lookup[pair["base_text"]] = (idx, "base", pair)
        pair_lookup[pair["variant_text"]] = (idx, "variant", pair)

    class MockV2ProposedModel(nn.Module):
        def __init__(self, fail_one_multi_wo: bool = False) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.d_fact = 8
            self.d_social = 4
            self.fail_one_multi_wo = fail_one_multi_wo

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            hidden_states = torch.zeros(bsz, seq_len, hidden_size)
            field_positions = (batch.input_ids == FIELD_ID).nonzero(as_tuple=False)
            n_fields = field_positions.shape[0]
            arg_logits = torch.zeros(n_fields, 3, vocab_size)

            if bsz == 1:
                key = tuple(batch.input_ids[0].tolist())
                if key in task_gold:
                    golds = task_gold[key]
                    for role_idx, gid in enumerate(golds):
                        if gid is None:
                            continue
                        if self.fail_one_multi_wo and role_idx == 1 and golds[0] is not None and golds[2] is not None:
                            # Deliberately miss WO in multi_02/03 while getting GA and NI right
                            arg_logits[:, role_idx, (gid + 1) % vocab_size] = 10.0
                        else:
                            arg_logits[:, role_idx, gid] = 10.0
            elif bsz == 2:
                # Encode distinct subspace vectors for disentanglement pairs
                t0 = tok.decode(batch.input_ids[0].tolist(), skip_special_tokens=True)
                t1 = tok.decode(batch.input_ids[1].tolist(), skip_special_tokens=True)
                for row_i, text_i in enumerate((t0, t1)):
                    hidden_states[row_i, :, 0:8] = torch.tensor([1.0, 2.0, -1.0, 0.5, 1.5, -0.5, 0.2, 0.8])
                    hidden_states[row_i, :, 8:12] = torch.tensor([0.5, -0.5, 1.0, -1.0])
                    hidden_states[row_i, :, 12:16] = torch.tensor([0.2, 0.4, -0.6, 0.8])
                    if text_i in pair_lookup:
                        p_idx, kind, pair = pair_lookup[text_i]
                        if kind == "variant":
                            shift_axis = pair["expected_shift"]
                            if shift_axis == "V_social":
                                hidden_states[row_i, :, 8:12] *= -1.0
                            elif shift_axis == "V_modality":
                                hidden_states[row_i, :, 12:16] *= -1.0
                            elif shift_axis == "V_fact":
                                hidden_states[row_i, :, 0:8] *= -1.0
                        if p_idx == 0:
                            hidden_states[row_i] += 0.1

            return ModelOutput(
                logits=logits,
                hidden_states=hidden_states,
                arg_logits=arg_logits,
                arg_positions=field_positions,
            )

    perfect_res = eval_proposed_v2(
        MockV2ProposedModel(fail_one_multi_wo=False), tok, arg_tasks, pairs, torch.device("cpu")
    )
    assert perfect_res["ga_top1_acc"] == 1.0
    assert perfect_res["wo_top1_acc"] == 1.0
    assert perfect_res["ni_top1_acc"] == 1.0
    assert perfect_res["overall_arg_top1_acc"] == 1.0
    assert perfect_res["exact_clause_frame_acc"] == 1.0
    assert perfect_res["honorific_perspective_acc"] == 1.0
    assert perfect_res["preserved_space_sim"] > 0.5
    assert perfect_res["shifted_space_sim"] < 0.0
    assert perfect_res["disentanglement_gap"] > 0.5

    partial_res = eval_proposed_v2(
        MockV2ProposedModel(fail_one_multi_wo=True), tok, arg_tasks, pairs, torch.device("cpu")
    )
    assert partial_res["ga_top1_acc"] == 1.0
    assert partial_res["ni_top1_acc"] == 1.0
    assert partial_res["wo_top1_acc"] < 1.0
    assert partial_res["exact_clause_frame_acc"] < partial_res["overall_arg_top1_acc"]


def test_eval_baseline_v2_fallback_and_comparison(capsys) -> None:
    arg_tasks, pairs, source = load_benchmark_v2("data/eval_benchmark_ja_v2.json")

    class MockHFTokenizer:
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 3

        def __init__(self) -> None:
            self._map = {}
            self._next = 10

        def encode(self, text: str, add_special_tokens: bool = False):
            ids = []
            for ch in text:
                if ch not in self._map:
                    self._map[ch] = self._next
                    self._next += 1
                ids.append(self._map[ch])
            return ids

        def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 256):
            ids = self.encode(text)[:max_length]
            return {"input_ids": torch.tensor([ids], dtype=torch.int64)}

    hf_tok = MockHFTokenizer()
    for task in arg_tasks:
        hf_tok.encode(task["context"] + task["target_clause"])
        for val in task["expected_args"].values():
            if val:
                hf_tok.encode(val)

    vocab_size = hf_tok._next + 20
    hidden_size = 16

    class DummyBaselineModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size

        def forward_with_hidden(self, input_ids: torch.Tensor):
            bsz, seq_len = input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            hidden = torch.randn(bsz, seq_len, hidden_size)
            return logits, hidden

    base_res = eval_baseline_v2(
        DummyBaselineModel(), hf_tok, arg_tasks, pairs, torch.device("cpu")
    )
    for key in (
        "ga_top1_acc",
        "wo_top1_acc",
        "ni_top1_acc",
        "overall_arg_top1_acc",
        "context_constrained_top1_acc",
        "exact_clause_frame_acc",
        "honorific_perspective_acc",
        "disentanglement_gap",
    ):
        assert key in base_res

    print_comparison_table_v2(
        base_res, base_res, {k: 0.0 for k in base_res}, source, len(arg_tasks), len(pairs)
    )
    captured = capsys.readouterr().out
    assert "overall_arg_top1_acc" in captured
    assert "context_constrained_top1_acc" in captured
    assert "exact_clause_frame_acc" in captured
    assert "disentanglement_gap" in captured


def test_eval_v2_compound_split_and_context_constrained_acc() -> None:
    tok = ProposedIMETokenizer(max_vocab_size=4096, split_mode="B", freeze_vocab=False)
    # Register single characters "企", "画", "書" and words in sentence, NOT compound "企画書"
    tok.encode_single("企画を計画して書いた。机の上に新しい本がある。部長が確認した。それを見た。")
    tok.freeze_vocab = True
    assert "企画書" not in tok.token_to_id
    head_char_id = tok.token_to_id["企"]
    oov_freq_id = tok.token_to_id["それ"]

    task = {
        "id": "wo_01_compound",
        "category": "single_arg_omission",
        "context": "机の上に新しい企画書が置いてある。",
        "target_clause": "部長がさっき確認したらしい。",
        "expected_args": {"GA": None, "WO": "企画書", "NI": None},
    }
    pairs = [
        {
            "id": "p1",
            "base_text": "机の上に新しい企画書が置いてある。",
            "variant_text": "机の上に新しい企画書が置いてあります。",
            "expected_high_similarity": "V_fact",
            "expected_shift": "V_social",
        }
    ]
    vocab_size = tok.max_vocab_size

    class DummyCompoundModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = 16
            self.d_fact = 8
            self.d_social = 4

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            hidden_states = torch.randn(bsz, seq_len, 16)
            field_positions = (batch.input_ids == FIELD_ID).nonzero(as_tuple=False)
            arg_logits = torch.zeros(field_positions.shape[0], 3, vocab_size)
            # Out-of-context distractor beats head_char globally, while head_char wins in-context
            arg_logits[:, 1, oov_freq_id] = 12.0
            arg_logits[:, 1, head_char_id] = 8.0
            return ModelOutput(
                logits=logits,
                hidden_states=hidden_states,
                arg_logits=arg_logits,
                arg_positions=field_positions,
            )

    res = eval_proposed_v2(DummyCompoundModel(), tok, [task], pairs, torch.device("cpu"))
    assert res["wo_top1_acc"] == 0.0
    assert res["wo_top3_acc"] == 1.0
    assert res["context_constrained_top1_acc"] == 1.0


def test_eval_v2_compound_span_matching_with_vocab_v2(capsys) -> None:
    vocab_path = Path("data/vocab_v2.json")
    if vocab_path.exists():
        tok = ProposedIMETokenizer.load_vocab(str(vocab_path), freeze_vocab=True)
    else:
        tok = ProposedIMETokenizer(max_vocab_size=48000, split_mode="B", freeze_vocab=False)
        tok.encode_single("私コーヒー豆企画書")
        tok.freeze_vocab = True

    arg_tasks, pairs, _ = load_benchmark_v2("data/eval_benchmark_ja_v2.json")
    target_tasks = [t for t in arg_tasks if t["id"] in ("wo_01", "multi_04")]
    assert len(target_tasks) == 2

    vocab_size = tok.max_vocab_size
    sho_id = tok.token_to_id["書"]
    mame_id = tok.token_to_id["豆"]
    watashi_id = tok.token_to_id["私"]

    class DummySpanModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = 16
            self.d_fact = 8
            self.d_social = 4

        def forward(self, batch):
            bsz, seq_len = batch.input_ids.shape
            logits = torch.zeros(bsz, seq_len, vocab_size)
            hidden_states = torch.randn(bsz, seq_len, 16)
            field_positions = (batch.input_ids == FIELD_ID).nonzero(as_tuple=False)
            arg_logits = torch.zeros(field_positions.shape[0], 3, vocab_size)
            ids_set = set(batch.input_ids[0].tolist())
            if sho_id in ids_set:
                # Predict trailing character '書' of ['企', '画', '書']
                arg_logits[:, 1, sho_id] = 10.0
            else:
                # Predict '私' for <GA> and trailing subword '豆' for ['コーヒー', '豆']
                arg_logits[:, 0, watashi_id] = 10.0
                arg_logits[:, 1, mame_id] = 10.0
            return ModelOutput(
                logits=logits,
                hidden_states=hidden_states,
                arg_logits=arg_logits,
                arg_positions=field_positions,
            )

    res = eval_proposed_v2(
        DummySpanModel(), tok, target_tasks, pairs[:1], torch.device("cpu"), verbose=True
    )
    out_log = capsys.readouterr().out
    assert res["wo_top1_acc"] == 1.0
    assert res["ga_top1_acc"] == 1.0
    assert res["exact_clause_frame_acc"] == 1.0
    assert res["context_constrained_top1_acc"] == 1.0
    assert "valid_ids=" in out_log
