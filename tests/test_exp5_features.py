"""Unit tests for Exp5 features: HybridAsymmetricRoPE, ortho_late_boost, subj_drop_loss_weight, and checkpoint_best."""

import math
from pathlib import Path
import torch

from scripts.run_colab_experiments import (
    compute_composite_score,
    save_best_checkpoint,
)
from src.constants import IGNORE_INDEX, SUBJ_ID
from src.loss.composite_loss import JapaneseCompositeLoss, compute_loss_weights
from src.model.proposed_lm import ProposedJapaneseLM
from src.model.rope import AsymmetricJapaneseRoPE, HybridAsymmetricRoPE, StandardRoPE
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_hybrid_rope_exact_subspace_rotations() -> None:
    torch.manual_seed(0)
    bsz, seq_len, head_dim = 2, 6, 32
    q_f = torch.randn(bsz, 4, seq_len, head_dim)
    k_f = torch.randn(bsz, 4, seq_len, head_dim)
    q_s = torch.randn(bsz, 2, seq_len, head_dim)
    k_s = torch.randn(bsz, 2, seq_len, head_dim)
    q_m = torch.randn(bsz, 2, seq_len, head_dim)
    k_m = torch.randn(bsz, 2, seq_len, head_dim)
    token_pos = torch.arange(seq_len).unsqueeze(0).expand(bsz, seq_len)
    clause_pos = torch.tensor([[0, 1, 1, 2, 2, 2], [0, 1, 2, 2, 3, 3]])

    hyb = HybridAsymmetricRoPE(head_dim=head_dim, theta_fact_sym=10_000.0, theta_social=50_000.0)
    std = StandardRoPE(head_dim=head_dim, theta=10_000.0)
    asym = AsymmetricJapaneseRoPE(head_dim=head_dim, theta_fact=1_000_000.0, theta_social=50_000.0)

    hq_f, hk_f, hq_s, hk_s, hq_m, hk_m = hyb(q_f, k_f, q_s, k_s, q_m, k_m, token_pos, clause_pos)
    sq_f, sk_f = std(q_f, k_f, token_pos)
    _, _, aq_s, ak_s, aq_m, ak_m = asym(q_f, k_f, q_s, k_s, q_m, k_m, token_pos, clause_pos)

    assert torch.allclose(hq_f, sq_f)
    assert torch.allclose(hk_f, sk_f)
    assert torch.allclose(hq_s, aq_s)
    assert torch.allclose(hk_s, ak_s)
    assert torch.allclose(hq_m, aq_m)
    assert torch.allclose(hk_m, ak_m)


def test_hybrid_asymmetric_rope_forward_backward() -> None:
    torch.manual_seed(42)
    tok = ProposedIMETokenizer(max_vocab_size=1024, split_mode="B", freeze_vocab=False)
    batch = tok.batch_encode(
        ["太郎は駅へ急いだ。しかし、電車に乗り遅れた。"], max_len=32, device="cpu"
    )
    subj_targets = torch.full_like(batch.input_ids, IGNORE_INDEX)
    subj_targets[batch.input_ids == SUBJ_ID] = 32

    m_asym = ProposedJapaneseLM(
        vocab_size=1024, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256, rope_mode="asymmetric"
    )
    m_sym = ProposedJapaneseLM(
        vocab_size=1024, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256, rope_mode="symmetric"
    )
    m_hyb = ProposedJapaneseLM(
        vocab_size=1024, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256, rope_mode="hybrid"
    )
    m_sym.load_state_dict(m_asym.state_dict(), strict=False)
    m_hyb.load_state_dict(m_asym.state_dict(), strict=False)

    assert isinstance(m_hyb.layers[0].attn.rope, HybridAsymmetricRoPE)
    out_asym = m_asym(batch)
    out_sym = m_sym(batch)
    out_hyb = m_hyb(batch)

    assert not torch.allclose(out_hyb.logits, out_asym.logits)
    assert not torch.allclose(out_hyb.logits, out_sym.logits)

    loss_fn = JapaneseCompositeLoss(vocab_size=1024, hidden_size=128)
    loss_dict = loss_fn(
        out_hyb.logits, out_hyb.hidden_states, batch.input_ids, subj_targets, out_hyb.subj_logits
    )
    loss_dict["loss"].backward()
    for p in m_hyb.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()


def test_ortho_late_boost_and_subj_drop_weight() -> None:
    # Step 300 (<= 50% of 1000): ortho at base 0.05, subj at 0.15 * 1.5 = 0.225
    o0, s0 = compute_loss_weights(
        0.05, 0.15, step=300, total_steps=1000, ortho_warmup_steps=300,
        ortho_late_boost=1.5, subj_drop_loss_weight=1.5, late_start_ratio=0.5,
    )
    assert math.isclose(o0, 0.05)
    assert math.isclose(s0, 0.225)

    # Step 750 (halfway through 500..1000): ortho boosted by 1.25x -> 0.0625
    o_mid, s_mid = compute_loss_weights(
        0.05, 0.15, step=750, total_steps=1000, ortho_warmup_steps=300,
        ortho_late_boost=1.5, subj_drop_loss_weight=1.5, late_start_ratio=0.5,
    )
    assert math.isclose(o_mid, 0.0625)
    assert math.isclose(s_mid, 0.225)

    # Step 1000 (end): ortho boosted by 1.5x -> 0.075
    o_end, s_end = compute_loss_weights(
        0.05, 0.15, step=1000, total_steps=1000, ortho_warmup_steps=300,
        ortho_late_boost=1.5, subj_drop_loss_weight=1.5, late_start_ratio=0.5,
    )
    assert math.isclose(o_end, 0.075)
    assert math.isclose(s_end, 0.225)


def test_best_checkpoint_selection(tmp_path: Path) -> None:
    # Higher zp_acc wins regardless of gap; tie in zp_acc broken by gap
    assert compute_composite_score(0.6, 0.01) > compute_composite_score(0.5, 0.10)
    assert compute_composite_score(0.6, 0.05) > compute_composite_score(0.6, 0.02)

    model = ProposedJapaneseLM(
        vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    ckpt_p = save_best_checkpoint(
        tmp_path / "hybrid", "hybrid", 1500, 60.04, model, {"step": 1500}, {"seed": 42}
    )
    assert ckpt_p.exists()
    data = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert data["step"] == 1500
    assert data["condition"] == "hybrid"
    assert data["composite_score"] == 60.04
