"""Zero-pronoun subject restoration and 3-subspace disentanglement evaluation script."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.constants import FIELD_ID, SUBJ_ID
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer

# Benchmark 1: Zero-pronoun completion test suite (10 cases)
ZERO_PRONOUN_CASES: List[Tuple[str, str, str]] = [
    ("太郎は駅へ急いだ。しかし、電車に乗り遅れた。", "太郎", "電車"),
    ("花子は手紙を書いた。そして、ポストに投函した。", "花子", "ポスト"),
    ("先生は教室に入った。したがって、授業が始まった。", "先生", "教室"),
    ("猫は魚を見つけた。すると、すぐに飛びついた。", "猫", "魚"),
    ("社長は会議を開いた。なお、新しい計画を発表した。", "社長", "計画"),
    ("雨が激しく降った。そのため、試合は中止になった。", "雨", "試合"),
    ("兄は大学を卒業した。ところが、就職先がまだ決まらない。", "兄", "大学"),
    ("犬は公園を走った。また、ボールを追いかけた。", "犬", "ボール"),
    ("母は夕食を作った。それから、家族を呼んだ。", "母", "夕食"),
    ("研究者は実験を行った。ゆえに、新しい事実を発見した。", "研究者", "実験"),
]

# Benchmark 2: 3-subspace minimal pairs (8 pairs: same objective fact, different honorific/modality)
MINIMAL_PAIRS: List[Tuple[str, str]] = [
    ("新システムを導入すると決めた。", "新システムを導入する運びとなりました。"),
    ("約束の時間が来た。", "約束のときが来た。"),
    ("明日までに資料を提出する。", "明日までに資料を提出させていただきます。"),
    ("部長が会議に出席する。", "部長が会議にご出席なさる。"),
    ("私がその仕事を引き受けた。", "私がそのお仕事を拝命いたしました。"),
    ("彼は昨日ここへ来た。", "あの方が昨日こちらへお越しになりました。"),
    ("この報告書を確認してください。", "こちらの報告書をご確認いただけますでしょうか。"),
    ("計画は順調に進んでいる。", "計画は順調に進んでいるようだ。"),
]


@torch.no_grad()
def eval_zero_pronoun_accuracy(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    for text, pos_cand, neg_cand in ZERO_PRONOUN_CASES:
        batch = tokenizer.batch_encode([text], max_len=128, device=device)
        out = model(batch)
        ids = batch.input_ids[0]
        subj_positions = (ids == SUBJ_ID).nonzero(as_tuple=True)[0]
        target_pos = int(subj_positions[-1].item()) if len(subj_positions) > 0 else max(ids.shape[0] - 2, 0)

        h = out.hidden_states[0, target_pos]
        pos_id = tokenizer.token_to_id.get(pos_cand, 0)
        neg_id = tokenizer.token_to_id.get(neg_cand, 0)
        pos_score = float(torch.dot(h, model.token_embed.weight[pos_id]).item())
        neg_score = float(torch.dot(h, model.token_embed.weight[neg_id]).item())
        if pos_score >= neg_score:
            correct += 1
    return correct / len(ZERO_PRONOUN_CASES)


@torch.no_grad()
def eval_disentanglement(
    model: ProposedJapaneseLM,
    tokenizer: ProposedIMETokenizer,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    d_fact = model.hidden_size // 2
    sim_fact_list: List[float] = []
    sim_nonfact_list: List[float] = []

    for sent_a, sent_b in MINIMAL_PAIRS:
        batch = tokenizer.batch_encode([sent_a, sent_b], max_len=128, device=device)
        out = model(batch)

        vecs: List[torch.Tensor] = []
        for row_idx in range(2):
            field_pos = (batch.input_ids[row_idx] == FIELD_ID).nonzero(as_tuple=True)[0]
            idx = int(field_pos[-1].item()) if len(field_pos) > 0 else batch.input_ids.shape[1] - 2
            vecs.append(out.hidden_states[row_idx, idx])

        va, vb = vecs[0].float(), vecs[1].float()
        sim_fact = float(F.cosine_similarity(va[:d_fact], vb[:d_fact], dim=0).item())
        sim_nonfact = float(F.cosine_similarity(va[d_fact:], vb[d_fact:], dim=0).item())
        sim_fact_list.append(sim_fact)
        sim_nonfact_list.append(sim_nonfact)

    avg_fact = sum(sim_fact_list) / len(sim_fact_list)
    avg_nonfact = sum(sim_nonfact_list) / len(sim_nonfact_list)
    return {
        "sim_v_fact": round(avg_fact, 4),
        "sim_v_social_modality": round(avg_nonfact, 4),
        "disentanglement_gap": round(avg_fact - avg_nonfact, 4),
    }


def load_proposed_model(
    ckpt_path: Optional[str],
    vocab_path: Optional[str],
    device: torch.device,
) -> Tuple[ProposedJapaneseLM, ProposedIMETokenizer]:
    if vocab_path and Path(vocab_path).exists():
        tokenizer = ProposedIMETokenizer.load_vocab(vocab_path, freeze_vocab=True)
    else:
        tokenizer = ProposedIMETokenizer(max_vocab_size=32000, split_mode="A", freeze_vocab=False)
        for text, p, n in ZERO_PRONOUN_CASES:
            tokenizer.encode_single(text)
            tokenizer.encode_single(p)
            tokenizer.encode_single(n)
        for a, b in MINIMAL_PAIRS:
            tokenizer.encode_single(a)
            tokenizer.encode_single(b)

    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m_cfg = ckpt["config"]["model"]
        vocab_size = int(ckpt["config"]["tokenizer"]["max_vocab_size"])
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
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = ProposedJapaneseLM(vocab_size=32000, hidden_size=256, num_layers=2, num_heads=4, ffn_size=512).to(device)

    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-pronoun completion and 3-subspace disentanglement.")
    parser.add_argument("--proposed_ckpt", type=str, default=None)
    parser.add_argument("--proposed_vocab", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_proposed_model(args.proposed_ckpt, args.proposed_vocab, device)

    zero_acc = eval_zero_pronoun_accuracy(model, tokenizer, device)
    disentangle = eval_disentanglement(model, tokenizer, device)

    results = {
        "zero_pronoun_accuracy": round(zero_acc, 4),
        "num_zero_pronoun_cases": len(ZERO_PRONOUN_CASES),
        "num_minimal_pairs": len(MINIMAL_PAIRS),
        **disentangle,
    }
    out_path = Path("outputs/eval_zero_pronoun.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
