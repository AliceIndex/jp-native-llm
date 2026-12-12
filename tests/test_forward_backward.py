"""Integration tests for end-to-end forward/backward passes and BPC calculation."""

import math
import torch
import torch.nn.functional as F

from scripts.train_compare import compute_bpc
from src.constants import IGNORE_INDEX, PAD_ID
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_end_to_end_training_step_proposed() -> None:
    torch.manual_seed(42)
    tokenizer = ProposedIMETokenizer(max_vocab_size=1024, split_mode="B", freeze_vocab=False)
    texts = [
        "私は昨日、図書館へ行った。",
        "彼に本をあげた。",
        "田中はリンゴを食べた。",
    ]
    batch = tokenizer.batch_encode(
        texts, max_len=64, device="cpu", is_training=True, arg_drop_prob=1.0
    )
    assert batch.arg_targets is not None

    vocab_size = 1024
    hidden_size = 128
    model = ProposedJapaneseLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
    )
    criterion = JapaneseCompositeLoss(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        lambda_ortho=0.05,
        lambda_arg=0.15,
    )
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-2)

    losses = []
    model.train()
    for _ in range(5):
        optimizer.zero_grad()
        out = model(batch)
        assert out.arg_logits is not None and out.arg_positions is not None
        n_fields = out.arg_positions.shape[0]
        assert n_fields > 0
        assert n_fields < batch.input_ids.numel()
        assert out.arg_logits.shape == (n_fields, 3, vocab_size)

        loss_dict = criterion(
            out.logits,
            out.hidden_states,
            batch.input_ids,
            arg_targets=batch.arg_targets,
            arg_logits=out.arg_logits,
            arg_positions=out.arg_positions,
        )
        assert "loss_lm" in loss_dict and "loss_arg" in loss_dict
        assert float(loss_dict["loss_arg"].item()) > 0.0
        loss = loss_dict["loss"]
        loss.backward()

        for p in params:
            if p.requires_grad:
                assert p.grad is not None
                assert not torch.isnan(p.grad).any()

        optimizer.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected loss to decrease over 5 steps, got {losses}"


def test_end_to_end_training_step_baseline() -> None:
    torch.manual_seed(42)
    vocab_size = 1024
    model = BaselineLlamaLM(
        vocab_size=vocab_size,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    input_ids = torch.randint(1, vocab_size, (3, 16), dtype=torch.int64)
    optimizer.zero_grad()
    logits = model(input_ids)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = input_ids[:, 1:].clone()
    shift_targets[shift_targets == PAD_ID] = IGNORE_INDEX
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_targets.view(-1),
        ignore_index=IGNORE_INDEX,
    )
    loss.backward()

    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()

    optimizer.step()


def test_bpc_calculation_consistency() -> None:
    total_nats = 100.0
    total_chars = 50
    expected_bpc = total_nats / (total_chars * math.log(2.0))
    assert math.isclose(compute_bpc(total_nats, total_chars), expected_bpc, rel_tol=1e-9)
