"""Unit tests for ortho warmup schedule, GPU batch preset, and checkpoint_latest resume."""

import math
from pathlib import Path
import torch

from scripts.run_colab_experiments import (
    load_latest_checkpoint,
    save_latest_checkpoint,
    select_batch_preset,
)
from scripts.run_scaleup_experiment import (
    _create_grad_scaler,
    build_cosine_warmup_scheduler,
)
from src.loss.composite_loss import JapaneseCompositeLoss, compute_ortho_lambda
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_ortho_warmup_linear_schedule() -> None:
    assert compute_ortho_lambda(0.05, step=0, ortho_warmup_steps=300) == 0.0
    assert math.isclose(compute_ortho_lambda(0.05, step=150, ortho_warmup_steps=300), 0.025)
    assert math.isclose(compute_ortho_lambda(0.05, step=300, ortho_warmup_steps=300), 0.05)
    assert math.isclose(compute_ortho_lambda(0.05, step=600, ortho_warmup_steps=300), 0.05)
    assert math.isclose(compute_ortho_lambda(0.05, step=1, ortho_warmup_steps=0), 0.05)

    torch.manual_seed(0)
    tok = ProposedIMETokenizer(max_vocab_size=1024, split_mode="B", freeze_vocab=False)
    batch = tok.batch_encode(
        ["太郎は駅へ急いだ。"], max_len=32, device="cpu", is_training=True, arg_drop_prob=1.0
    )

    model = ProposedJapaneseLM(
        vocab_size=1024, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    criterion = JapaneseCompositeLoss(
        vocab_size=1024, hidden_size=128, lambda_ortho=0.1, lambda_arg=0.15, ortho_warmup_steps=100
    )
    out = model(batch)
    d0 = criterion(
        out.logits,
        out.hidden_states,
        batch.input_ids,
        batch.arg_targets,
        out.arg_logits,
        out.arg_positions,
        current_step=0,
    )
    d50 = criterion(
        out.logits,
        out.hidden_states,
        batch.input_ids,
        batch.arg_targets,
        out.arg_logits,
        out.arg_positions,
        current_step=50,
    )
    d100 = criterion(
        out.logits,
        out.hidden_states,
        batch.input_ids,
        batch.arg_targets,
        out.arg_logits,
        out.arg_positions,
        current_step=100,
    )
    assert float(d0["loss_ortho"].item()) > 0.0
    assert float(d0["loss"].item()) < float(d50["loss"].item()) < float(d100["loss"].item())


def test_select_batch_preset_vram_tiers() -> None:
    cuda_dev = torch.device("cuda")
    m_a100, a_a100, _ = select_batch_preset(cuda_dev, effective_batch_size=32, vram_gb_override=40.0)
    assert (m_a100, a_a100) == (16, 2)

    m_l4, a_l4, _ = select_batch_preset(cuda_dev, effective_batch_size=32, vram_gb_override=24.0)
    assert (m_l4, a_l4) == (8, 4)

    m_t4, a_t4, _ = select_batch_preset(cuda_dev, effective_batch_size=32, vram_gb_override=15.0)
    assert (m_t4, a_t4) == (4, 8)

    m_man, a_man, label = select_batch_preset(
        cuda_dev, micro_batch_size_override=6, grad_accum_override=5
    )
    assert (m_man, a_man, label) == (6, 5, "manual")


def test_checkpoint_latest_save_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = ProposedJapaneseLM(
        vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_cosine_warmup_scheduler(opt, total_steps=20, warmup_ratio=0.1)
    scaler = _create_grad_scaler(enabled=False)

    for _ in range(3):
        opt.zero_grad()
        x = torch.randint(0, 512, (1, 8))
        model.token_embed(x).sum().backward()
        opt.step()
        sched.step()

    hist = {"full": [{"step": 2, "val_ppl": 500.0}]}
    ckpt_path = save_latest_checkpoint(
        tmp_path / "full", "full", 3, model, opt, sched, scaler, hist, {"seed": 123}
    )
    assert ckpt_path.name == "checkpoint_latest.pt"

    model2 = ProposedJapaneseLM(
        vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256
    )
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = build_cosine_warmup_scheduler(opt2, total_steps=20, warmup_ratio=0.1)
    scaler2 = _create_grad_scaler(enabled=False)

    step2, loaded_hist, _, _ = load_latest_checkpoint(
        ckpt_path, model2, opt2, sched2, scaler2, torch.device("cpu")
    )
    assert step2 == 3
    assert loaded_hist == hist
    assert torch.allclose(model.token_embed.weight, model2.token_embed.weight)
    assert math.isclose(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"], rel_tol=1e-7)
