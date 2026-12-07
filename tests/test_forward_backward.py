"""Integration tests for end-to-end forward/backward passes and BPC calculation."""

import math
import torch
import torch.nn.functional as F

from scripts.train_compare import compute_bpc
from src.constants import IGNORE_INDEX, PAD_ID, SUBJ_ID
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.baseline_lm import BaselineLlamaLM
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_end_to_end_training_step_proposed() -> None:
    torch.manual_seed(42)
    tokenizer = ProposedIMETokenizer(max_vocab_size=1024, split_mode="A", freeze_vocab=False)
    texts = [
        "私は昨日、図書館へ行った。",
        "雨が降った。したがって、傘をさした。",
        "先生がいらっしゃいました。",
    ]
    batch = tokenizer.batch_encode(texts, max_len=64, device="cpu")

    # Provide pseudo subject targets for <SUBJ> positions so subj_predictor is also exercised
    subj_targets = torch.full_like(batch.input_ids, IGNORE_INDEX)
    subj_targets[batch.input_ids == SUBJ_ID] = 32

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
        lambda_subj=0.15,
    )
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-2)

    losses = []
    model.train()
    for _ in range(5):
        optimizer.zero_grad()
        out = model(batch)
        loss_dict = criterion(
            out.logits,
            out.hidden_states,
            batch.input_ids,
            subj_target_ids=subj_targets,
            subj_logits=out.subj_logits,
        )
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
