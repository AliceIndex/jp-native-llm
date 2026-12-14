"""Multi-Role (<GA>/<WO>/<NI>) zero-pronoun restoration and 3-space disentanglement evaluator (v2)."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.constants import BOS_ID, EOS_ID, FIELD_ID, GA_ID, NI_ID, PAD_ID, ROLE_CONTENT, UNK_ID, WO_ID
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM, extract_first_person_token_ids
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer
from src.tokenizer.rules import classify_morpheme

_ROLE_ORDER: Tuple[str, ...] = ("GA", "WO", "NI")
_SPECIAL_MASK_IDS: Tuple[int, ...] = (
    PAD_ID,
    BOS_ID,
    EOS_ID,
    GA_ID,
    WO_ID,
    NI_ID,
    FIELD_ID,
    UNK_ID,
)
_IGNORED_CANDIDATE_IDS = {PAD_ID, BOS_ID, EOS_ID, GA_ID, WO_ID, NI_ID, FIELD_ID}

FALLBACK_V2_ARG_TASKS: List[Dict[str, Any]] = [
    {
        "id": "ga_01",
        "category": "single_arg_omission",
        "context": "佐藤は朝から図書館で資料を探していた。",
        "target_clause": "ようやく目的の論文を見つけた。",
        "expected_args": {"GA": "佐藤", "WO": None, "NI": None},
    },
    {
        "id": "multi_01",
        "category": "multi_arg_omission",
        "context": "田中は完成した報告書を持って会議室へ向かった。",
        "target_clause": "そこで課長に手渡した。",
        "expected_args": {"GA": "田中", "WO": "報告書", "NI": None},
    },
    {
        "id": "social_03",
        "category": "honorific_perspective",
        "context": "中村が佐々木に道順を尋ねた。",
        "target_clause": "地図を書いてくれた。",
        "expected_args": {"GA": "佐々木", "WO": None, "NI": "中村"},
    },
]

FALLBACK_V2_DISENTANGLE_PAIRS: List[Dict[str, str]] = [
    {
        "id": "disentangle_01",
        "axis": "social_shift_same_fact",
        "base_text": "昨日、会議の議事録を共有した。",
        "variant_text": "昨日、会議の議事録を共有いたしました。",
        "expected_high_similarity": "V_fact",
        "expected_shift": "V_social",
    },
    {
        "id": "disentangle_02",
        "axis": "modality_shift_same_fact",
        "base_text": "明日の午後から雨が降る。",
        "variant_text": "明日の午後から雨が降るかもしれない。",
        "expected_high_similarity": "V_fact",
        "expected_shift": "V_modality",
    },
    {
        "id": "disentangle_03",
        "axis": "fact_shift_same_social_modality",
        "base_text": "たぶん電車が遅れていると思います。",
        "variant_text": "たぶんシステムが停止していると思います。",
        "expected_high_similarity": "V_social_and_modality",
        "expected_shift": "V_fact",
    },
]


def load_benchmark_v2(
    benchmark_path: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Load v2 benchmark JSON containing arg_recovery_tasks and space_disentanglement_pairs."""
    path = Path(benchmark_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if "arg_recovery_tasks" in data:
            arg_tasks = data.get("arg_recovery_tasks", FALLBACK_V2_ARG_TASKS)
            pairs = data.get("space_disentanglement_pairs", FALLBACK_V2_DISENTANGLE_PAIRS)
            return arg_tasks, pairs, str(path)
        # Convert v1 schema on the fly if a v1 benchmark file is supplied
        v1_cases = data.get("zero_pronoun_resolution", [])
        converted = [
            {
                "id": item.get("id", f"v1_{idx}"),
                "category": "single_arg_omission",
                "context": _extract_prefix(item["context"], item["target_clause"]),
                "target_clause": item["target_clause"],
                "expected_args": {"GA": item["correct_subject"], "WO": None, "NI": None},
            }
            for idx, item in enumerate(v1_cases)
        ]
        v1_pairs = [
            {
                "id": f"v1_pair_{idx}",
                "axis": "social_shift_same_fact",
                "base_text": p["sentence_a"],
                "variant_text": p["sentence_b"],
                "expected_high_similarity": "V_fact",
                "expected_shift": "V_social_and_modality",
            }
            for idx, p in enumerate(data.get("nuance_contrastive_pairs", []))
        ]
        return (
            converted or FALLBACK_V2_ARG_TASKS,
            v1_pairs or FALLBACK_V2_DISENTANGLE_PAIRS,
            str(path),
        )
    return FALLBACK_V2_ARG_TASKS, FALLBACK_V2_DISENTANGLE_PAIRS, "built-in v2 fallback"


def load_benchmark_data(
    benchmark_path: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Unified benchmark loader returning (tasks, pairs, source_label)."""
    return load_benchmark_v2(benchmark_path)


def _extract_prefix(context: str, target_clause: str) -> str:
    idx = context.rfind(target_clause)
    if idx > 0:
        return context[:idx].rstrip()
    return context


def _candidate_token_ids_proposed(
    cand: str,
    tokenizer: ProposedIMETokenizer,
) -> List[int]:
    enc = tokenizer.encode_single(cand, max_len=32, is_training=False)
    ids = [tid for tid in enc["ids"] if tid not in _IGNORED_CANDIDATE_IDS]
    return ids if ids else [UNK_ID]


def _resolve_valid_gold_ids_proposed(
    gold_str: str,
    tokenizer: ProposedIMETokenizer,
    context_ids: Set[int],
) -> List[int]:
    """Resolve valid gold token IDs (supporting compound subword splits) intersected with context_ids."""
    raw_ids: List[int] = []
    seen: Set[int] = set()

    def _add_tid(tid: int) -> None:
        if tid != UNK_ID and tid not in _IGNORED_CANDIDATE_IDS and tid not in seen:
            seen.add(tid)
            raw_ids.append(tid)

    if gold_str in tokenizer.token_to_id:
        _add_tid(int(tokenizer.token_to_id[gold_str]))

    for m in tokenizer._tokenizer.tokenize(gold_str, tokenizer._sudachi_mode):
        role, _ = classify_morpheme(m)
        if role & ROLE_CONTENT:
            surf = m.surface()
            if surf in tokenizer.token_to_id:
                _add_tid(int(tokenizer.token_to_id[surf]))
            for sub_tok in tokenizer._resolve_sub_tokens(surf):
                _add_tid(int(tokenizer.token_to_id.get(sub_tok, UNK_ID)))

    if not raw_ids:
        for tid in _candidate_token_ids_proposed(gold_str, tokenizer):
            _add_tid(int(tid))

    in_ctx = [tid for tid in raw_ids if tid in context_ids]
    return in_ctx if in_ctx else raw_ids


def _candidate_token_ids_hf(
    cand: str,
    hf_tok: Any,
) -> List[int]:
    ids = hf_tok.encode(cand, add_special_tokens=False)
    if not ids:
        ids = [hf_tok.unk_token_id if hf_tok.unk_token_id is not None else 0]
    return ids


def _extract_subspace_slice(
    vec: torch.Tensor,
    space_name: str,
    d_fact: int,
    d_social: int,
) -> torch.Tensor:
    if space_name == "V_fact":
        return vec[:d_fact]
    if space_name == "V_social":
        return vec[d_fact : d_fact + d_social]
    if space_name == "V_modality":
        return vec[d_fact + d_social :]
    if space_name == "V_social_and_modality":
        return vec[d_fact:]
    return vec[:d_fact]


def _compute_space_disentanglement_v2(
    vecs_a: List[torch.Tensor],
    vecs_b: List[torch.Tensor],
    pairs: List[Dict[str, str]],
    d_fact: int,
    d_social: int,
) -> Dict[str, float]:
    """Compute centered subspace cosine similarities for preserved vs shifted axes."""
    if not vecs_a or not vecs_b:
        return {
            "preserved_space_sim": 0.0,
            "shifted_space_sim": 0.0,
            "disentanglement_gap": 0.0,
        }

    all_vecs = torch.stack(vecs_a + vecs_b, dim=0)
    mu = all_vecs.mean(dim=0)

    preserved_sims: List[float] = []
    shifted_sims: List[float] = []
    for va, vb, pair in zip(vecs_a, vecs_b, pairs):
        va_c = va - mu
        vb_c = vb - mu
        high_axis = pair.get("expected_high_similarity", "V_fact")
        shift_axis = pair.get("expected_shift", "V_social_and_modality")

        va_p = _extract_subspace_slice(va_c, high_axis, d_fact, d_social)
        vb_p = _extract_subspace_slice(vb_c, high_axis, d_fact, d_social)
        va_s = _extract_subspace_slice(va_c, shift_axis, d_fact, d_social)
        vb_s = _extract_subspace_slice(vb_c, shift_axis, d_fact, d_social)

        preserved_sims.append(float(F.cosine_similarity(va_p, vb_p, dim=0, eps=1e-8).item()))
        shifted_sims.append(float(F.cosine_similarity(va_s, vb_s, dim=0, eps=1e-8).item()))

    avg_preserved = sum(preserved_sims) / len(preserved_sims)
    avg_shifted = sum(shifted_sims) / len(shifted_sims)
    return {
        "preserved_space_sim": round(avg_preserved, 4),
        "shifted_space_sim": round(avg_shifted, 4),
        "disentanglement_gap": round(avg_preserved - avg_shifted, 4),
    }


def _select_target_field_pos(
    ids: torch.Tensor,
) -> Optional[int]:
    """Select the final closing <FIELD> slot index belonging to target_clause."""
    field_positions = (ids == FIELD_ID).nonzero(as_tuple=True)[0]
    if len(field_positions) == 0:
        return None
    return int(field_positions[-1].item())


def _extract_last_field_arg_logits(
    out: Any,
    ids: torch.Tensor,
) -> Tuple[torch.Tensor, str, int]:
    """Extract (3, vocab_size) logits at the final <FIELD> position from ModelOutput."""
    target_pos = _select_target_field_pos(ids)
    fallback_pos = target_pos if target_pos is not None else max(int(ids.shape[0]) - 2, 0)

    arg_logits = getattr(out, "arg_logits", None)
    arg_positions = getattr(out, "arg_positions", None)
    if arg_logits is not None and arg_positions is not None and arg_positions.numel() > 0:
        b0_indices = (arg_positions[:, 0] == 0).nonzero(as_tuple=True)[0]
        if len(b0_indices) > 0:
            b0_pos = arg_positions[b0_indices, 1]
            best_local = int(torch.argmax(b0_pos).item())
            chosen_row = int(b0_indices[best_local].item())
            chosen_seq_pos = int(arg_positions[chosen_row, 1].item())
            return arg_logits[chosen_row].float(), "multi_role_pointer", chosen_seq_pos

    fallback_logits = out.logits[0, fallback_pos].float().unsqueeze(0).expand(3, -1).clone()
    return fallback_logits, "lm_head(fallback)", fallback_pos


def _mask_special_vocab_logits(logits_3v: torch.Tensor) -> torch.Tensor:
    masked = logits_3v.clone()
    vocab_size = masked.size(-1)
    for sid in _SPECIAL_MASK_IDS:
        if 0 <= sid < vocab_size:
            masked[:, sid] = -1e9
    return masked


def _empty_metric_accumulators() -> Dict[str, Any]:
    return {
        "role_top1_hits": {r: 0 for r in _ROLE_ORDER},
        "role_top3_hits": {r: 0 for r in _ROLE_ORDER},
        "role_counts": {r: 0 for r in _ROLE_ORDER},
        "multi_frame_hits": 0,
        "multi_frame_total": 0,
        "honorific_hits": 0,
        "honorific_total": 0,
        "ctx_constrained_hits": 0,
        "ctx_constrained_total": 0,
    }


def _finalize_arg_metrics(acc: Dict[str, Any]) -> Dict[str, float]:
    def _safe_div(num: int, den: int) -> float:
        return round(float(num) / float(den), 4) if den > 0 else 0.0

    total_top1 = sum(acc["role_top1_hits"].values())
    total_top3 = sum(acc["role_top3_hits"].values())
    total_roles = sum(acc["role_counts"].values())

    return {
        "ga_top1_acc": _safe_div(acc["role_top1_hits"]["GA"], acc["role_counts"]["GA"]),
        "wo_top1_acc": _safe_div(acc["role_top1_hits"]["WO"], acc["role_counts"]["WO"]),
        "ni_top1_acc": _safe_div(acc["role_top1_hits"]["NI"], acc["role_counts"]["NI"]),
        "ga_top3_acc": _safe_div(acc["role_top3_hits"]["GA"], acc["role_counts"]["GA"]),
        "wo_top3_acc": _safe_div(acc["role_top3_hits"]["WO"], acc["role_counts"]["WO"]),
        "ni_top3_acc": _safe_div(acc["role_top3_hits"]["NI"], acc["role_counts"]["NI"]),
        "overall_arg_top1_acc": _safe_div(total_top1, total_roles),
        "overall_arg_top3_acc": _safe_div(total_top3, total_roles),
        "context_constrained_top1_acc": _safe_div(
            acc["ctx_constrained_hits"], acc["ctx_constrained_total"]
        ),
        "exact_clause_frame_acc": _safe_div(acc["multi_frame_hits"], acc["multi_frame_total"]),
        "honorific_perspective_acc": _safe_div(acc["honorific_hits"], acc["honorific_total"]),
    }


@torch.no_grad()
def eval_proposed_v2(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    arg_tasks: List[Dict[str, Any]],
    disentangle_pairs: List[Dict[str, str]],
    device: torch.device,
    verbose: bool = False,
) -> Dict[str, float]:
    """Evaluate ProposedJapaneseLM on v2 Multi-Role (<GA>/<WO>/<NI>) recovery and 3-space disentanglement."""
    model.eval()
    acc = _empty_metric_accumulators()

    for case_idx, task in enumerate(arg_tasks, start=1):
        full_text = f"{task['context']}{task['target_clause']}"
        batch = tokenizer.batch_encode([full_text], max_len=256, device=device, is_training=False)
        out = model(batch)
        ids = batch.input_ids[0]

        field_arg_logits, head_name, target_pos = _extract_last_field_arg_logits(out, ids)
        masked_logits = _mask_special_vocab_logits(field_arg_logits)
        k_top = min(3, masked_logits.size(-1))

        roles_row = batch.role_ids[0]
        ctx_content_ids = {
            int(tid)
            for tid, r in zip(ids[:target_pos].tolist(), roles_row[:target_pos].tolist())
            if (r & ROLE_CONTENT) != 0 and int(tid) not in _SPECIAL_MASK_IDS
        }
        ctx_id_list = sorted(ctx_content_ids)
        ctx_id_tensor = (
            torch.tensor(ctx_id_list, device=masked_logits.device, dtype=torch.long)
            if ctx_id_list
            else None
        )

        expected = task.get("expected_args", {})
        category = task.get("category", "")
        clause_all_correct = True
        has_active_role = False

        if verbose:
            toks = batch.tokens_str[0] if batch.tokens_str else [str(int(t)) for t in ids]
            print(f"\n[Case {case_idx:02d}] {task.get('id', '')} ({category}) | head={head_name} | field_pos={target_pos}")
            print(f"  Tokens: {toks}")

        for role_idx, role_name in enumerate(_ROLE_ORDER):
            gold_str = expected.get(role_name)
            if gold_str is None:
                continue
            has_active_role = True
            valid_gold_ids = _resolve_valid_gold_ids_proposed(gold_str, tokenizer, ctx_content_ids)
            valid_gold_set = set(valid_gold_ids)
            top_indices = torch.topk(masked_logits[role_idx], k=k_top).indices.tolist()

            top1_hit = bool(valid_gold_set) and (len(top_indices) > 0) and (top_indices[0] in valid_gold_set)
            top3_hit = bool(valid_gold_set) and any(tid in valid_gold_set for tid in top_indices)

            ctx_pred_tok = ""
            if ctx_id_tensor is not None and any(tid in ctx_content_ids for tid in valid_gold_set):
                best_ctx_idx = int(torch.argmax(masked_logits[role_idx, ctx_id_tensor]).item())
                best_ctx_tid = ctx_id_list[best_ctx_idx]
                acc["ctx_constrained_total"] += 1
                if best_ctx_tid in valid_gold_set:
                    acc["ctx_constrained_hits"] += 1
                ctx_pred_tok = tokenizer.id_to_token.get(best_ctx_tid, "<UNK>")

            acc["role_counts"][role_name] += 1
            if top1_hit:
                acc["role_top1_hits"][role_name] += 1
            else:
                clause_all_correct = False
            if top3_hit:
                acc["role_top3_hits"][role_name] += 1

            if category == "honorific_perspective":
                acc["honorific_total"] += 1
                if top1_hit:
                    acc["honorific_hits"] += 1

            if verbose:
                top_toks = [tokenizer.id_to_token.get(int(tid), "<UNK>") for tid in top_indices]
                mark = "OK" if top1_hit else ("TOP3" if top3_hit else "MISS")
                ctx_info = f" ctx_top1={ctx_pred_tok!r}" if ctx_pred_tok else ""
                print(
                    f"  <{role_name}> gold={gold_str!r}(valid_ids={valid_gold_ids}) pred_top3={top_toks}{ctx_info} [{mark}]"
                )

        if category == "multi_arg_omission" and has_active_role:
            acc["multi_frame_total"] += 1
            if clause_all_correct:
                acc["multi_frame_hits"] += 1

    hidden_size = getattr(model, "hidden_size", 768)
    d_fact = getattr(model, "d_fact", hidden_size // 2)
    d_social = getattr(model, "d_social", hidden_size // 4)

    vecs_a: List[torch.Tensor] = []
    vecs_b: List[torch.Tensor] = []
    for pair in disentangle_pairs:
        batch = tokenizer.batch_encode(
            [pair["base_text"], pair["variant_text"]], max_len=256, device=device, is_training=False
        )
        out = model(batch)
        pair_vecs: List[torch.Tensor] = []
        for row_idx in range(2):
            field_pos = (batch.input_ids[row_idx] == FIELD_ID).nonzero(as_tuple=True)[0]
            idx = int(field_pos[-1].item()) if len(field_pos) > 0 else batch.input_ids.shape[1] - 2
            pair_vecs.append(out.hidden_states[row_idx, idx].float())
        vecs_a.append(pair_vecs[0])
        vecs_b.append(pair_vecs[1])

    metrics = _finalize_arg_metrics(acc)
    metrics.update(
        _compute_space_disentanglement_v2(vecs_a, vecs_b, disentangle_pairs, d_fact, d_social)
    )
    metrics["zero_pronoun_accuracy"] = metrics["overall_arg_top1_acc"]
    return metrics


@torch.no_grad()
def eval_baseline_v2(
    model: BaselineLlamaLM,
    hf_tok: Any,
    arg_tasks: List[Dict[str, Any]],
    disentangle_pairs: List[Dict[str, str]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate BaselineLlamaLM on v2 tasks via next-token logits fallback."""
    model.eval()
    acc = _empty_metric_accumulators()

    special_hf_ids = {
        tid
        for tid in (
            getattr(hf_tok, "pad_token_id", None),
            getattr(hf_tok, "eos_token_id", None),
            getattr(hf_tok, "bos_token_id", None),
            getattr(hf_tok, "unk_token_id", None),
        )
        if tid is not None
    }
    unk_hf_id = getattr(hf_tok, "unk_token_id", None)

    for task in arg_tasks:
        full_text = f"{task['context']}{task['target_clause']}"
        enc = hf_tok(full_text, return_tensors="pt", truncation=True, max_length=256)
        input_ids = enc["input_ids"].to(device)
        logits, _ = model.forward_with_hidden(input_ids)
        last_logits = logits[0, -1].float().clone()
        vocab_size = last_logits.size(-1)
        for sid in special_hf_ids:
            if 0 <= int(sid) < vocab_size:
                last_logits[int(sid)] = -1e9
        k_top = min(3, vocab_size)
        top_indices = torch.topk(last_logits, k=k_top).indices.tolist()

        ctx_ids = {int(tid) for tid in input_ids[0].tolist() if int(tid) not in special_hf_ids}
        ctx_id_list = sorted(ctx_ids)
        ctx_id_tensor = (
            torch.tensor(ctx_id_list, device=last_logits.device, dtype=torch.long)
            if ctx_id_list
            else None
        )

        expected = task.get("expected_args", {})
        category = task.get("category", "")
        clause_all_correct = True
        has_active_role = False

        for role_name in _ROLE_ORDER:
            gold_str = expected.get(role_name)
            if gold_str is None:
                continue
            has_active_role = True
            cand_ids = [
                tid
                for tid in _candidate_token_ids_hf(gold_str, hf_tok)
                if unk_hf_id is None or tid != unk_hf_id
            ]
            in_ctx = [tid for tid in cand_ids if tid in ctx_ids]
            valid_gold_set = set(in_ctx if in_ctx else cand_ids)

            top1_hit = bool(valid_gold_set) and (len(top_indices) > 0) and (top_indices[0] in valid_gold_set)
            top3_hit = bool(valid_gold_set) and any(tid in valid_gold_set for tid in top_indices)

            if ctx_id_tensor is not None and any(tid in ctx_ids for tid in valid_gold_set):
                best_ctx_idx = int(torch.argmax(last_logits[ctx_id_tensor]).item())
                acc["ctx_constrained_total"] += 1
                if ctx_id_list[best_ctx_idx] in valid_gold_set:
                    acc["ctx_constrained_hits"] += 1

            acc["role_counts"][role_name] += 1
            if top1_hit:
                acc["role_top1_hits"][role_name] += 1
            else:
                clause_all_correct = False
            if top3_hit:
                acc["role_top3_hits"][role_name] += 1

            if category == "honorific_perspective":
                acc["honorific_total"] += 1
                if top1_hit:
                    acc["honorific_hits"] += 1

        if category == "multi_arg_omission" and has_active_role:
            acc["multi_frame_total"] += 1
            if clause_all_correct:
                acc["multi_frame_hits"] += 1

    hidden_size = getattr(model, "hidden_size", 768)
    d_fact = getattr(model, "d_fact", hidden_size // 2)
    d_social = getattr(model, "d_social", hidden_size // 4)

    vecs_a: List[torch.Tensor] = []
    vecs_b: List[torch.Tensor] = []
    eos_id = getattr(hf_tok, "eos_token_id", None)
    for pair in disentangle_pairs:
        pair_vecs: List[torch.Tensor] = []
        for sent in (pair["base_text"], pair["variant_text"]):
            enc = hf_tok(sent, return_tensors="pt", truncation=True, max_length=256)
            input_ids = enc["input_ids"].to(device)
            _, hidden_states = model.forward_with_hidden(input_ids)
            if eos_id is not None and input_ids.shape[1] >= 2 and int(input_ids[0, -1].item()) == eos_id:
                idx = input_ids.shape[1] - 2
            else:
                idx = input_ids.shape[1] - 1
            pair_vecs.append(hidden_states[0, idx].float())
        vecs_a.append(pair_vecs[0])
        vecs_b.append(pair_vecs[1])

    metrics = _finalize_arg_metrics(acc)
    metrics.update(
        _compute_space_disentanglement_v2(vecs_a, vecs_b, disentangle_pairs, d_fact, d_social)
    )
    metrics["zero_pronoun_accuracy"] = metrics["overall_arg_top1_acc"]
    return metrics


@torch.no_grad()
def eval_proposed(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    cases: List[Dict[str, Any]],
    pairs: List[Dict[str, Any]],
    device: torch.device,
    verbose: bool = False,
) -> Dict[str, float]:
    """Compatibility wrapper supporting both v2 and legacy benchmark formats."""
    if cases and "expected_args" not in cases[0]:
        v2_cases = [
            {
                "id": item.get("id", f"v1_{idx}"),
                "category": "single_arg_omission",
                "context": _extract_prefix(item["context"], item["target_clause"]),
                "target_clause": item["target_clause"],
                "expected_args": {"GA": item["correct_subject"], "WO": None, "NI": None},
            }
            for idx, item in enumerate(cases)
        ]
    else:
        v2_cases = cases

    if pairs and "base_text" not in pairs[0]:
        v2_pairs = [
            {
                "id": f"v1_pair_{idx}",
                "axis": "social_shift_same_fact",
                "base_text": p["sentence_a"],
                "variant_text": p["sentence_b"],
                "expected_high_similarity": "V_fact",
                "expected_shift": "V_social_and_modality",
            }
            for idx, p in enumerate(pairs)
        ]
    else:
        v2_pairs = pairs

    return eval_proposed_v2(model, tokenizer, v2_cases, v2_pairs, device, verbose=verbose)


@torch.no_grad()
def eval_baseline(
    model: BaselineLlamaLM,
    hf_tok: Any,
    cases: List[Dict[str, Any]],
    pairs: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    """Compatibility wrapper for baseline evaluation."""
    if cases and "expected_args" not in cases[0]:
        v2_cases = [
            {
                "id": item.get("id", f"v1_{idx}"),
                "category": "single_arg_omission",
                "context": _extract_prefix(item["context"], item["target_clause"]),
                "target_clause": item["target_clause"],
                "expected_args": {"GA": item["correct_subject"], "WO": None, "NI": None},
            }
            for idx, item in enumerate(cases)
        ]
    else:
        v2_cases = cases

    if pairs and "base_text" not in pairs[0]:
        v2_pairs = [
            {
                "id": f"v1_pair_{idx}",
                "axis": "social_shift_same_fact",
                "base_text": p["sentence_a"],
                "variant_text": p["sentence_b"],
                "expected_high_similarity": "V_fact",
                "expected_shift": "V_social_and_modality",
            }
            for idx, p in enumerate(pairs)
        ]
    else:
        v2_pairs = pairs

    return eval_baseline_v2(model, hf_tok, v2_cases, v2_pairs, device)


def load_proposed_model(
    ckpt_path: Optional[str],
    vocab_path: Optional[str],
    arg_tasks: List[Dict[str, Any]],
    disentangle_pairs: List[Dict[str, str]],
    device: torch.device,
) -> Tuple[ProposedJapaneseLM, ProposedIMETokenizer]:
    if vocab_path and Path(vocab_path).exists():
        tokenizer = ProposedIMETokenizer.load_vocab(vocab_path, freeze_vocab=True)
    else:
        tokenizer = ProposedIMETokenizer(max_vocab_size=48000, split_mode="B", freeze_vocab=False)
        for item in arg_tasks:
            tokenizer.encode_single(item["context"])
            tokenizer.encode_single(item["target_clause"])
            for val in item.get("expected_args", {}).values():
                if val:
                    tokenizer.encode_single(val)
        for pair in disentangle_pairs:
            tokenizer.encode_single(pair.get("base_text", pair.get("sentence_a", "")))
            tokenizer.encode_single(pair.get("variant_text", pair.get("sentence_b", "")))

    fp_ids = extract_first_person_token_ids(tokenizer.token_to_id)
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m_cfg = ckpt["config"]["model"]
        vocab_size = int(ckpt["model_state_dict"]["token_embed.weight"].shape[0])
        model = ProposedJapaneseLM(
            vocab_size=vocab_size,
            hidden_size=int(m_cfg["hidden_size"]),
            num_layers=int(m_cfg["num_layers"]),
            num_heads=int(m_cfg["num_heads"]),
            ffn_size=int(m_cfg["ffn_size"]),
            fact_ratio=float(m_cfg["fact_ratio"]),
            social_ratio=float(m_cfg["social_ratio"]),
            modality_ratio=float(m_cfg["modality_ratio"]),
            theta_fact=float(m_cfg["theta_fact"]),
            theta_social=float(m_cfg["theta_social"]),
            use_ortho_reg=bool(m_cfg.get("use_ortho_reg", True)),
            use_asymmetric_rope=bool(m_cfg.get("use_asymmetric_rope", True)),
            use_pointer_copy=bool(m_cfg.get("use_pointer_copy", True)),
            rope_mode=m_cfg.get("rope_mode"),
            first_person_token_ids=fp_ids,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if bool((model.first_person_ids < 0).all().item()):
            model.set_first_person_token_ids(fp_ids)
    else:
        model = ProposedJapaneseLM(
            vocab_size=tokenizer.max_vocab_size,
            hidden_size=256,
            num_layers=2,
            num_heads=4,
            ffn_size=512,
            first_person_token_ids=fp_ids,
        ).to(device)

    return model, tokenizer


def load_baseline_model(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Tuple[BaselineLlamaLM, Any]:
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        m_cfg = cfg["model"]
        hf_tok = AutoTokenizer.from_pretrained(cfg["tokenizer"]["pretrained_name"])
        if hf_tok.pad_token is None:
            hf_tok.pad_token = hf_tok.eos_token
        vocab_size = int(ckpt["model_state_dict"]["token_embed.weight"].shape[0])
        model = BaselineLlamaLM(
            vocab_size=vocab_size,
            hidden_size=int(m_cfg["hidden_size"]),
            num_layers=int(m_cfg["num_layers"]),
            num_heads=int(m_cfg["num_heads"]),
            ffn_size=int(m_cfg["ffn_size"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        return model, hf_tok

    hf_tok = AutoTokenizer.from_pretrained("rinna/japanese-gpt-neox-3.6b")
    if hf_tok.pad_token is None:
        hf_tok.pad_token = hf_tok.eos_token
    model = BaselineLlamaLM(
        vocab_size=len(hf_tok), hidden_size=256, num_layers=2, num_heads=4, ffn_size=512
    ).to(device)
    return model, hf_tok


def print_comparison_table_v2(
    proposed_res: Dict[str, float],
    baseline_res: Optional[Dict[str, float]],
    diff_res: Optional[Dict[str, float]],
    source: str,
    num_tasks: int,
    num_pairs: int,
) -> None:
    metric_keys = (
        "ga_top1_acc",
        "wo_top1_acc",
        "ni_top1_acc",
        "overall_arg_top1_acc",
        "context_constrained_top1_acc",
        "exact_clause_frame_acc",
        "honorific_perspective_acc",
        "preserved_space_sim",
        "shifted_space_sim",
        "disentanglement_gap",
    )
    print(f"\nBenchmark source: {source} (arg_tasks={num_tasks}, disentangle_pairs={num_pairs})")
    if baseline_res is not None and diff_res is not None:
        print("-" * 72)
        print(f"{'Metric':<28} | {'Baseline':>10} | {'Proposed':>10} | {'Diff (P-B)':>12}")
        print("-" * 72)
        for key in metric_keys:
            b_val = baseline_res.get(key, 0.0)
            p_val = proposed_res.get(key, 0.0)
            d_val = diff_res.get(key, round(p_val - b_val, 4))
            print(f"{key:<28} | {b_val:>10.4f} | {p_val:>10.4f} | {d_val:>+12.4f}")
        print("-" * 72)
    else:
        print("-" * 44)
        print(f"{'Metric':<28} | {'Proposed':>10}")
        print("-" * 44)
        for key in metric_keys:
            p_val = proposed_res.get(key, 0.0)
            print(f"{key:<28} | {p_val:>10.4f}")
        print("-" * 44)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate v2 Multi-Role Pointer (<GA>/<WO>/<NI>) and 3-subspace disentanglement."
    )
    parser.add_argument("--baseline_ckpt", type=str, default="outputs/baseline_135m/model_step500.pt")
    parser.add_argument("--proposed_ckpt", type=str, default="outputs/proposed_135m/model_step500.pt")
    parser.add_argument("--proposed_vocab", type=str, default="data/vocab_v2.json")
    parser.add_argument("--benchmark_path", type=str, default="data/eval_benchmark_ja_v2.json")
    parser.add_argument("--output_json", type=str, default="outputs/eval_v2_results.json")
    parser.add_argument("--skip_baseline", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Print per-case debug details.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arg_tasks, disentangle_pairs, source = load_benchmark_v2(args.benchmark_path)

    baseline_res: Optional[Dict[str, float]] = None
    if not args.skip_baseline:
        baseline_model, hf_tok = load_baseline_model(args.baseline_ckpt, device)
        baseline_res = eval_baseline_v2(baseline_model, hf_tok, arg_tasks, disentangle_pairs, device)
        del baseline_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    proposed_model, prop_tok = load_proposed_model(
        args.proposed_ckpt, args.proposed_vocab, arg_tasks, disentangle_pairs, device
    )
    proposed_res = eval_proposed_v2(
        proposed_model, prop_tok, arg_tasks, disentangle_pairs, device, verbose=args.verbose
    )

    diff_res: Optional[Dict[str, float]] = None
    if baseline_res is not None:
        diff_res = {
            k: round(proposed_res[k] - baseline_res[k], 4)
            for k in proposed_res
            if k in baseline_res
        }

    print_comparison_table_v2(
        proposed_res, baseline_res, diff_res, source, len(arg_tasks), len(disentangle_pairs)
    )

    payload: Dict[str, Any] = {
        "benchmark_source": source,
        "num_arg_tasks": len(arg_tasks),
        "num_disentangle_pairs": len(disentangle_pairs),
        "proposed_ckpt": args.proposed_ckpt,
        "proposed": proposed_res,
    }
    if baseline_res is not None:
        payload["baseline_ckpt"] = args.baseline_ckpt
        payload["baseline"] = baseline_res
        payload["diff_proposed_minus_baseline"] = diff_res

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
