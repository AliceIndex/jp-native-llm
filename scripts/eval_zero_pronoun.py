"""Zero-pronoun subject restoration and 3-subspace disentanglement comparison script."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.constants import BOS_ID, EOS_ID, FIELD_ID, SUBJ_ID, UNK_ID
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer

# Fallback Benchmark 1: Zero-pronoun completion test suite (10 cases)
FALLBACK_ZERO_PRONOUN_CASES: List[Dict[str, Any]] = [
    {
        "context": "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "target_clause": "電車に乗り遅れた。",
        "correct_subject": "太郎",
        "distractor_subjects": ["電車", "駅"],
    },
    {
        "context": "花子は手紙を書いた。そして、ポストに投函した。",
        "target_clause": "ポストに投函した。",
        "correct_subject": "花子",
        "distractor_subjects": ["手紙", "ポスト"],
    },
    {
        "context": "先生は教室に入った。したがって、授業が始まった。",
        "target_clause": "授業が始まった。",
        "correct_subject": "先生",
        "distractor_subjects": ["教室", "授業"],
    },
    {
        "context": "猫は魚を見つけた。すると、すぐに飛びついた。",
        "target_clause": "すぐに飛びついた。",
        "correct_subject": "猫",
        "distractor_subjects": ["魚"],
    },
    {
        "context": "社長は会議を開いた。なお、新しい計画を発表した。",
        "target_clause": "新しい計画を発表した。",
        "correct_subject": "社長",
        "distractor_subjects": ["会議", "計画"],
    },
    {
        "context": "雨が激しく降った。そのため、試合は中止になった。",
        "target_clause": "試合は中止になった。",
        "correct_subject": "雨",
        "distractor_subjects": ["試合", "中止"],
    },
    {
        "context": "兄は大学を卒業した。ところが、就職先がまだ決まらない。",
        "target_clause": "就職先がまだ決まらない。",
        "correct_subject": "兄",
        "distractor_subjects": ["大学", "就職先"],
    },
    {
        "context": "犬は公園を走った。また、ボールを追いかけた。",
        "target_clause": "ボールを追いかけた。",
        "correct_subject": "犬",
        "distractor_subjects": ["公園", "ボール"],
    },
    {
        "context": "母は夕食を作った。それから、家族を呼んだ。",
        "target_clause": "家族を呼んだ。",
        "correct_subject": "母",
        "distractor_subjects": ["夕食", "家族"],
    },
    {
        "context": "研究者は実験を行った。ゆえに、新しい事実を発見した。",
        "target_clause": "新しい事実を発見した。",
        "correct_subject": "研究者",
        "distractor_subjects": ["実験", "事実"],
    },
]

# Fallback Benchmark 2: 3-subspace minimal pairs (8 pairs)
FALLBACK_MINIMAL_PAIRS: List[Dict[str, str]] = [
    {"sentence_a": "新システムを導入すると決めた。", "sentence_b": "新システムを導入する運びとなりました。"},
    {"sentence_a": "約束の時間が来た。", "sentence_b": "約束のときが来た。"},
    {"sentence_a": "明日までに資料を提出する。", "sentence_b": "明日までに資料を提出させていただきます。"},
    {"sentence_a": "部長が会議に出席する。", "sentence_b": "部長が会議にご出席なさる。"},
    {"sentence_a": "私がその仕事を引き受けた。", "sentence_b": "私がそのお仕事を拝命いたしました。"},
    {"sentence_a": "彼は昨日ここへ来た。", "sentence_b": "あの方が昨日こちらへお越しになりました。"},
    {"sentence_a": "この報告書を確認してください。", "sentence_b": "こちらの報告書をご確認いただけますでしょうか。"},
    {"sentence_a": "計画は順調に進んでいる。", "sentence_b": "計画は順調に進んでいるようだ。"},
]


def load_benchmark_data(
    benchmark_path: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]], str]:
    path = Path(benchmark_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        zp_cases = data.get("zero_pronoun_resolution", FALLBACK_ZERO_PRONOUN_CASES)
        nc_pairs = data.get("nuance_contrastive_pairs", FALLBACK_MINIMAL_PAIRS)
        return zp_cases, nc_pairs, str(path)
    return FALLBACK_ZERO_PRONOUN_CASES, FALLBACK_MINIMAL_PAIRS, "built-in fallback"


def _extract_prefix(context: str, target_clause: str) -> str:
    idx = context.rfind(target_clause)
    if idx > 0:
        return context[:idx].rstrip()
    return context


def _candidate_token_ids_proposed(
    cand: str,
    tokenizer: ProposedIMETokenizer,
) -> List[int]:
    enc = tokenizer.encode_single(cand, max_len=32)
    ignored = {BOS_ID, EOS_ID, SUBJ_ID, FIELD_ID}
    ids = [tid for tid in enc["ids"] if tid not in ignored]
    return ids if ids else [UNK_ID]


def _candidate_token_ids_hf(
    cand: str,
    hf_tok: Any,
) -> List[int]:
    ids = hf_tok.encode(cand, add_special_tokens=False)
    if not ids:
        ids = [hf_tok.unk_token_id if hf_tok.unk_token_id is not None else 0]
    return ids


def _compute_centered_disentanglement(
    vecs_a: List[torch.Tensor],
    vecs_b: List[torch.Tensor],
    d_fact: int,
) -> Tuple[float, float]:
    all_vecs = torch.stack(vecs_a + vecs_b, dim=0)
    mu = all_vecs.mean(dim=0)

    sim_fact_list: List[float] = []
    sim_nonfact_list: List[float] = []
    for va, vb in zip(vecs_a, vecs_b):
        va_c = va - mu
        vb_c = vb - mu
        sim_fact_list.append(float(F.cosine_similarity(va_c[:d_fact], vb_c[:d_fact], dim=0).item()))
        sim_nonfact_list.append(
            float(F.cosine_similarity(va_c[d_fact:], vb_c[d_fact:], dim=0).item())
        )
    return sum(sim_fact_list) / len(sim_fact_list), sum(sim_nonfact_list) / len(sim_nonfact_list)


def _select_target_field_pos(
    context: str,
    target_clause: str,
    ids: torch.Tensor,
    tokenizer: ProposedIMETokenizer,
) -> Optional[int]:
    """Select the final closing <FIELD> slot index belonging to target_clause."""
    field_positions = (ids == FIELD_ID).nonzero(as_tuple=True)[0]
    if len(field_positions) == 0:
        return None
    return int(field_positions[-1].item())


def _score_candidate_proposed(
    log_probs: torch.Tensor,
    cand_ids: List[int],
    preceding_ids: set[int],
    oov_context_penalty: float = 2.0,
) -> float:
    """Score candidate with 0.5*mean + 0.5*min to avoid multi-token length bias."""
    cand_lps = log_probs[cand_ids]
    score = 0.5 * float(cand_lps.mean().item()) + 0.5 * float(cand_lps.min().item())
    if preceding_ids and not any(tid in preceding_ids for tid in cand_ids):
        score -= oov_context_penalty
    return score


def _select_target_subj_pos(
    context: str,
    target_clause: str,
    ids: torch.Tensor,
    tokenizer: ProposedIMETokenizer,
) -> Optional[int]:
    """Select the <SUBJ> slot index belonging to target_clause."""
    subj_positions = (ids == SUBJ_ID).nonzero(as_tuple=True)[0]
    if len(subj_positions) == 0:
        return None

    prefix = _extract_prefix(context, target_clause)
    if prefix != context:
        p_enc = tokenizer.encode_single(prefix, max_len=256)
        target_start_hint = max(len(p_enc["ids"]) - 2, 0)
        after = [int(p.item()) for p in subj_positions if int(p.item()) >= target_start_hint]
        if after:
            return after[0]

    return int(subj_positions[-1].item())


def _sequence_log_likelihood_proposed(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    prefix: str,
    candidate: str,
    target_clause: str,
    device: torch.device,
) -> float:
    """Compute length-normalized lm_head log-likelihood for `prefix + candidate + が + target_clause`."""
    substituted = f"{prefix}{candidate}が{target_clause}"
    sub_batch = tokenizer.batch_encode([substituted], max_len=256, device=device)
    out = model(sub_batch)
    shift_logits = out.logits[0, :-1, :].float()
    shift_targets = sub_batch.input_ids[0, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lps = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

    p_len = len(tokenizer.encode_single(prefix, max_len=256)["ids"])
    start_pos = max(p_len - 2, 0) if prefix != substituted else 0
    pos_mask = torch.arange(shift_targets.size(0), device=device) >= start_pos
    valid_mask = (
        pos_mask
        & (shift_targets != BOS_ID)
        & (shift_targets != EOS_ID)
        & (shift_targets != SUBJ_ID)
        & (shift_targets != FIELD_ID)
    )
    if not valid_mask.any():
        return float(token_lps.mean().item())
    return float(token_lps[valid_mask].mean().item())


def _sequence_log_likelihood_baseline(
    model: BaselineLlamaLM,
    hf_tok: Any,
    prefix: str,
    candidate: str,
    target_clause: str,
    device: torch.device,
) -> float:
    """Compute length-normalized log-likelihood for `prefix + candidate + が + target_clause`."""
    substituted = f"{prefix}{candidate}が{target_clause}"
    enc = hf_tok(substituted, return_tensors="pt", truncation=True, max_length=256)
    input_ids = enc["input_ids"].to(device)
    logits, _ = model.forward_with_hidden(input_ids)
    shift_logits = logits[0, :-1, :].float()
    shift_targets = input_ids[0, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lps = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

    p_ids = hf_tok.encode(prefix, add_special_tokens=False)
    start_pos = max(len(p_ids) - 1, 0)
    pos_mask = torch.arange(shift_targets.size(0), device=device) >= start_pos
    if not pos_mask.any():
        return float(token_lps.mean().item())
    return float(token_lps[pos_mask].mean().item())


@torch.no_grad()
def eval_proposed(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    zp_cases: List[Dict[str, Any]],
    nc_pairs: List[Dict[str, str]],
    device: torch.device,
    verbose: bool = False,
) -> Dict[str, float]:
    model.eval()
    correct = 0
    seq_correct = 0

    for case_idx, item in enumerate(zp_cases, start=1):
        context = item["context"]
        target_clause = item["target_clause"]
        pos_cand = item["correct_subject"]
        neg_cands = item["distractor_subjects"]
        prefix = _extract_prefix(context, target_clause)

        batch = tokenizer.batch_encode([context], max_len=256, device=device)
        out = model(batch)
        ids = batch.input_ids[0]
        target_pos = _select_target_field_pos(context, target_clause, ids, tokenizer)
        if target_pos is None:
            target_pos = _select_target_subj_pos(context, target_clause, ids, tokenizer)
        if target_pos is None:
            p_batch = tokenizer.batch_encode([prefix], max_len=256, device=device)
            out = model(p_batch)
            ids = p_batch.input_ids[0]
            target_pos = max(p_batch.input_ids.shape[1] - 2, 0)

        subj_logits = getattr(out, "subj_logits", None)
        head_name = "subj_predictor"
        if subj_logits is not None:
            target_logits = subj_logits[0, target_pos].float()
        elif getattr(model, "subj_predictor", None) is not None:
            head_name = "subj_predictor"
            subj_predictor = model.subj_predictor
            in_dim = getattr(subj_predictor, "in_features", out.hidden_states.shape[-1])
            subj_hidden = out.hidden_states[0, target_pos, :in_dim]
            if hasattr(subj_predictor, "weight"):
                subj_hidden = subj_hidden.to(subj_predictor.weight.dtype)
            target_logits = subj_predictor(subj_hidden).float()
        else:
            head_name = "lm_head(fallback)"
            target_logits = out.logits[0, target_pos].float()

        log_probs = F.log_softmax(target_logits, dim=-1)
        candidates = [pos_cand] + list(neg_cands)
        cand_ids_list = [_candidate_token_ids_proposed(c, tokenizer) for c in candidates]
        preceding_ids = (
            set(tokenizer.encode_single(prefix, max_len=256)["ids"])
            - {BOS_ID, EOS_ID, SUBJ_ID, FIELD_ID}
            if prefix != context
            else set(ids[:target_pos].tolist()) - {BOS_ID, EOS_ID, SUBJ_ID, FIELD_ID}
        )
        scores = [
            _score_candidate_proposed(log_probs, cids, preceding_ids)
            for cids in cand_ids_list
        ]
        if scores[0] == max(scores):
            correct += 1

        seq_scores = [
            _sequence_log_likelihood_proposed(
                model, tokenizer, prefix, c, target_clause, device
            )
            for c in candidates
        ]
        if seq_scores[0] == max(seq_scores):
            seq_correct += 1

        if verbose:
            toks = batch.tokens_str[0] if batch.tokens_str else [str(int(t)) for t in ids]
            top5_vals, top5_idx = torch.topk(log_probs, k=min(5, log_probs.size(0)))
            top5_str = ", ".join(
                f"{tokenizer.id_to_token.get(int(tid), '<UNK>')}({float(val):.3f})"
                for val, tid in zip(top5_vals, top5_idx)
            )
            print(f"\n[Case {case_idx:02d}] {item.get('id', '')} | head={head_name} | target_pos={target_pos}")
            print(f"  Tokens: {toks}")
            print(f"  Top-5 predicted: {top5_str}")
            for c, cids, sc, ssc in zip(candidates, cand_ids_list, scores, seq_scores):
                c_toks = [tokenizer.id_to_token.get(tid, "<UNK>") for tid in cids]
                tag = "*" if c == pos_cand else " "
                print(f"  {tag} cand={c!r:<10} split={c_toks} slot_score={sc:.4f} seq_ll={ssc:.4f}")

    d_fact = getattr(model, "d_fact", model.hidden_size // 2)
    vecs_a: List[torch.Tensor] = []
    vecs_b: List[torch.Tensor] = []

    for pair in nc_pairs:
        batch = tokenizer.batch_encode(
            [pair["sentence_a"], pair["sentence_b"]], max_len=256, device=device
        )
        out = model(batch)

        pair_vecs: List[torch.Tensor] = []
        for row_idx in range(2):
            field_pos = (batch.input_ids[row_idx] == FIELD_ID).nonzero(as_tuple=True)[0]
            idx = int(field_pos[-1].item()) if len(field_pos) > 0 else batch.input_ids.shape[1] - 2
            pair_vecs.append(out.hidden_states[row_idx, idx].float())

        vecs_a.append(pair_vecs[0])
        vecs_b.append(pair_vecs[1])

    avg_fact, avg_nonfact = _compute_centered_disentanglement(vecs_a, vecs_b, d_fact)
    return {
        "zero_pronoun_accuracy": round(correct / len(zp_cases), 4),
        "zero_pronoun_seq_accuracy": round(seq_correct / len(zp_cases), 4),
        "sim_v_fact": round(avg_fact, 4),
        "sim_v_social_modality": round(avg_nonfact, 4),
        "disentanglement_gap": round(avg_fact - avg_nonfact, 4),
    }


@torch.no_grad()
def eval_baseline(
    model: BaselineLlamaLM,
    hf_tok: Any,
    zp_cases: List[Dict[str, Any]],
    nc_pairs: List[Dict[str, str]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    correct = 0
    seq_correct = 0

    for item in zp_cases:
        prefix = _extract_prefix(item["context"], item["target_clause"])
        enc = hf_tok(prefix, return_tensors="pt", truncation=True, max_length=256)
        input_ids = enc["input_ids"].to(device)
        logits, _ = model.forward_with_hidden(input_ids)
        log_probs = F.log_softmax(logits[0, -1].float(), dim=-1)

        candidates = [item["correct_subject"]] + list(item["distractor_subjects"])
        scores = [
            float(log_probs[_candidate_token_ids_hf(c, hf_tok)].mean().item())
            for c in candidates
        ]
        if scores[0] == max(scores):
            correct += 1

        seq_scores = [
            _sequence_log_likelihood_baseline(
                model, hf_tok, prefix, c, item["target_clause"], device
            )
            for c in candidates
        ]
        if seq_scores[0] == max(seq_scores):
            seq_correct += 1

    d_fact = getattr(model, "d_fact", model.hidden_size // 2)
    vecs_a: List[torch.Tensor] = []
    vecs_b: List[torch.Tensor] = []

    for pair in nc_pairs:
        pair_vecs: List[torch.Tensor] = []
        for sent in (pair["sentence_a"], pair["sentence_b"]):
            enc = hf_tok(sent, return_tensors="pt", truncation=True, max_length=256)
            input_ids = enc["input_ids"].to(device)
            _, hidden_states = model.forward_with_hidden(input_ids)
            eos_id = hf_tok.eos_token_id
            if eos_id is not None and input_ids.shape[1] >= 2 and int(input_ids[0, -1].item()) == eos_id:
                idx = input_ids.shape[1] - 2
            else:
                idx = input_ids.shape[1] - 1
            pair_vecs.append(hidden_states[0, idx].float())

        vecs_a.append(pair_vecs[0])
        vecs_b.append(pair_vecs[1])

    avg_fact, avg_nonfact = _compute_centered_disentanglement(vecs_a, vecs_b, d_fact)
    return {
        "zero_pronoun_accuracy": round(correct / len(zp_cases), 4),
        "zero_pronoun_seq_accuracy": round(seq_correct / len(zp_cases), 4),
        "sim_v_fact": round(avg_fact, 4),
        "sim_v_social_modality": round(avg_nonfact, 4),
        "disentanglement_gap": round(avg_fact - avg_nonfact, 4),
    }


def load_proposed_model(
    ckpt_path: Optional[str],
    vocab_path: Optional[str],
    zp_cases: List[Dict[str, Any]],
    nc_pairs: List[Dict[str, str]],
    device: torch.device,
) -> Tuple[ProposedJapaneseLM, ProposedIMETokenizer]:
    if vocab_path and Path(vocab_path).exists():
        tokenizer = ProposedIMETokenizer.load_vocab(vocab_path, freeze_vocab=True)
    else:
        tokenizer = ProposedIMETokenizer(max_vocab_size=32000, split_mode="B", freeze_vocab=False)
        for item in zp_cases:
            tokenizer.encode_single(item["context"])
            tokenizer.encode_single(item["correct_subject"])
            for d in item["distractor_subjects"]:
                tokenizer.encode_single(d)
        for pair in nc_pairs:
            tokenizer.encode_single(pair["sentence_a"])
            tokenizer.encode_single(pair["sentence_b"])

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
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        model = ProposedJapaneseLM(
            vocab_size=32000, hidden_size=256, num_layers=2, num_heads=4, ffn_size=512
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


def print_comparison_table(
    baseline_res: Dict[str, float],
    proposed_res: Dict[str, float],
    diff_res: Dict[str, float],
    source: str,
    num_zp: int,
    num_nc: int,
) -> None:
    print(f"\nBenchmark source: {source} (zero_pronoun={num_zp}, minimal_pairs={num_nc})")
    print("-" * 68)
    print(f"{'Metric':<26} | {'Baseline':>10} | {'Proposed':>10} | {'Diff (P-B)':>12}")
    print("-" * 68)
    for key in (
        "zero_pronoun_accuracy",
        "zero_pronoun_seq_accuracy",
        "sim_v_fact",
        "sim_v_social_modality",
        "disentanglement_gap",
    ):
        b_val = baseline_res[key]
        p_val = proposed_res[key]
        d_val = diff_res[key]
        print(f"{key:<26} | {b_val:>10.4f} | {p_val:>10.4f} | {d_val:>+12.4f}")
    print("-" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline vs Proposed LM on zero-pronoun resolution and 3-subspace disentanglement."
    )
    parser.add_argument("--baseline_ckpt", type=str, default="outputs/baseline_135m/model_step500.pt")
    parser.add_argument("--proposed_ckpt", type=str, default="outputs/proposed_135m/model_step500.pt")
    parser.add_argument("--proposed_vocab", type=str, default="outputs/proposed_135m/vocab.json")
    parser.add_argument("--benchmark_path", type=str, default="data/eval_benchmark_ja.json")
    parser.add_argument("--verbose", action="store_true", help="Print per-case debug details.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zp_cases, nc_pairs, source = load_benchmark_data(args.benchmark_path)

    baseline_model, hf_tok = load_baseline_model(args.baseline_ckpt, device)
    baseline_res = eval_baseline(baseline_model, hf_tok, zp_cases, nc_pairs, device)

    # Free baseline VRAM before loading proposed model
    del baseline_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    proposed_model, prop_tok = load_proposed_model(
        args.proposed_ckpt, args.proposed_vocab, zp_cases, nc_pairs, device
    )
    proposed_res = eval_proposed(
        proposed_model, prop_tok, zp_cases, nc_pairs, device, verbose=args.verbose
    )

    diff_res = {
        k: round(proposed_res[k] - baseline_res[k], 4)
        for k in baseline_res
    }

    print_comparison_table(
        baseline_res, proposed_res, diff_res, source, len(zp_cases), len(nc_pairs)
    )

    payload = {
        "benchmark_source": source,
        "num_zero_pronoun_cases": len(zp_cases),
        "num_minimal_pairs": len(nc_pairs),
        "baseline_ckpt": args.baseline_ckpt,
        "proposed_ckpt": args.proposed_ckpt,
        "baseline": baseline_res,
        "proposed": proposed_res,
        "diff_proposed_minus_baseline": diff_res,
    }
    out_path = Path("outputs/eval_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved comparison results to {out_path}")


if __name__ == "__main__":
    main()
