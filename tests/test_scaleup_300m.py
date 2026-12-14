"""Unit tests for 300M scale-up config, vocab/cache isolation, and batch presets."""

import json
from pathlib import Path

import torch

from scripts.build_vocab import build_vocab_from_texts, resolve_vocab_output_paths
from scripts.run_colab_experiments import (
    compute_needed_train_docs,
    estimate_model_params,
    load_latest_checkpoint,
    save_latest_checkpoint,
    select_batch_preset,
)
from scripts.run_scaleup_experiment import _create_grad_scaler, build_cosine_warmup_scheduler
from scripts.train_compare import load_config
from src.data.pretokenized_cache import resolve_cache_path
from src.loss.composite_loss import JapaneseCompositeLoss, compute_loss_weights
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_proposed_300m_config_and_parameter_count() -> None:
    cfg = load_config("configs/proposed_300m.yaml")
    m_cfg = cfg["model"]
    tok_cfg = cfg["tokenizer"]

    assert int(tok_cfg["max_vocab_size"]) == 48000
    assert tok_cfg["vocab_path"] == "data/vocab_48k.json"
    assert int(m_cfg["hidden_size"]) == 1024
    assert int(m_cfg["d_fact"]) == 512
    assert int(m_cfg["d_social"]) == 256
    assert int(m_cfg["d_modality"]) == 256
    assert int(m_cfg["num_heads"]) == 16
    assert int(m_cfg["num_layers"]) == 20
    assert m_cfg["rope_mode"] == "hybrid"

    model = ProposedJapaneseLM(
        vocab_size=int(tok_cfg["max_vocab_size"]),
        hidden_size=int(m_cfg["hidden_size"]),
        num_layers=int(m_cfg["num_layers"]),
        num_heads=int(m_cfg["num_heads"]),
        ffn_size=int(m_cfg["ffn_size"]),
        fact_ratio=float(m_cfg["fact_ratio"]),
        social_ratio=float(m_cfg["social_ratio"]),
        modality_ratio=float(m_cfg["modality_ratio"]),
        theta_fact=float(m_cfg["theta_fact"]),
        theta_social=float(m_cfg["theta_social"]),
        use_ortho_reg=bool(m_cfg["use_ortho_reg"]),
        use_asymmetric_rope=bool(m_cfg["use_asymmetric_rope"]),
        use_pointer_copy=bool(m_cfg["use_pointer_copy"]),
        rope_mode=str(m_cfg["rope_mode"]),
    )

    assert model.d_fact == 512
    assert model.d_social == 256
    assert model.d_modality == 256
    attn0 = model.layers[0].attn
    assert (attn0.h_fact, attn0.h_social, attn0.h_modality) == (8, 4, 4)
    assert attn0.head_dim == 64

    total_params = sum(p.numel() for p in model.parameters())
    embed_params = model.token_embed.weight.numel() + model.role_embed.weight.numel()
    transformer_params = sum(p.numel() for p in model.layers.parameters()) + model.final_norm.weight.numel()
    pointer_params = (
        model.arg_query_weight.numel()
        + model.arg_key_proj.weight.numel()
        + model.arg_predictor.weight.numel()
        + model.pointer_scale.numel()
        + model.base_arg_gate.numel()
        + model.first_person_gate.weight.numel()
        + model.first_person_gate.bias.numel()
        + model.first_person_scale.numel()
    )
    print(
        f"[300M params] total={total_params:,} | embed={embed_params:,} | "
        f"transformer={transformer_params:,} | pointer={pointer_params:,}"
    )
    assert 280_000_000 <= total_params <= 350_000_000
    assert embed_params + transformer_params + pointer_params == total_params


def test_300m_subspace_forward_backward_and_grad_checkpointing() -> None:
    torch.manual_seed(42)
    vocab_size = 48000
    tok = ProposedIMETokenizer(max_vocab_size=vocab_size, split_mode="B", freeze_vocab=False)
    batch = tok.batch_encode(
        ["太郎は駅へ急いだ。しかし電車に遅れた。"],
        max_len=32,
        device="cpu",
        is_training=True,
        arg_drop_prob=1.0,
    )

    model = ProposedJapaneseLM(
        vocab_size=vocab_size,
        hidden_size=1024,
        num_layers=2,
        num_heads=16,
        ffn_size=2816,
        fact_ratio=0.5,
        social_ratio=0.25,
        modality_ratio=0.25,
        rope_mode="hybrid",
        gradient_checkpointing=True,
    )
    criterion = JapaneseCompositeLoss(
        vocab_size=vocab_size,
        hidden_size=1024,
        fact_ratio=0.5,
        social_ratio=0.25,
        modality_ratio=0.25,
    )

    model.train()
    seq_len = batch.input_ids.shape[1]
    out = model(batch)
    assert out.logits.shape == (1, seq_len, vocab_size)
    assert out.hidden_states.shape == (1, seq_len, 1024)
    assert out.arg_logits is not None and out.arg_positions is not None
    n_fields = out.arg_positions.shape[0]
    assert n_fields > 0
    assert out.arg_logits.shape == (n_fields, 3, vocab_size)

    loss_dict = criterion(
        out.logits,
        out.hidden_states,
        batch.input_ids,
        arg_targets=batch.arg_targets,
        arg_logits=out.arg_logits,
        arg_positions=out.arg_positions,
        current_step=10,
    )
    loss_dict["loss"].backward()
    assert model.token_embed.weight.grad is not None
    assert model.arg_query_weight.grad is not None


def test_pretokenized_cache_key_isolation_by_vocab(tmp_path: Path) -> None:
    v48_a = tmp_path / "vocab_48k_a.json"
    v48_b = tmp_path / "vocab_48k_b.json"
    v48_a.write_text('{"a": 1}', encoding="utf-8")
    v48_b.write_text('{"b": 2}', encoding="utf-8")

    cfg_32k = {
        "tokenizer": {"max_vocab_size": 32000, "split_mode": "B", "vocab_path": "data/vocab.json"},
        "model": {"max_seq_len": 512},
    }
    cfg_48k_a = {
        "tokenizer": {"max_vocab_size": 48000, "split_mode": "B", "vocab_path": str(v48_a)},
        "model": {"max_seq_len": 512},
    }
    cfg_48k_b = {
        "tokenizer": {"max_vocab_size": 48000, "split_mode": "B", "vocab_path": str(v48_b)},
        "model": {"max_seq_len": 512},
    }
    cfg_64k = {
        "tokenizer": {"max_vocab_size": 64000, "split_mode": "B", "vocab_path": "data/vocab_64k.json"},
        "model": {"max_seq_len": 512},
    }

    p32 = resolve_cache_path(tmp_path, cfg_32k, needed_train_docs=16000, seed=42)
    p48a = resolve_cache_path(tmp_path, cfg_48k_a, needed_train_docs=16000, seed=42)
    p48b = resolve_cache_path(tmp_path, cfg_48k_b, needed_train_docs=16000, seed=42)
    p64 = resolve_cache_path(tmp_path, cfg_64k, needed_train_docs=16000, seed=42)

    assert len({p32.name, p48a.name, p48b.name, p64.name}) == 4
    assert "v32000" in p32.name
    assert "v48000" in p48a.name
    assert "v64000" in p64.name


def test_colab_batch_preset_for_300m_and_vocab_validation(tmp_path: Path) -> None:
    cfg = load_config("configs/proposed_300m.yaml")
    est = estimate_model_params(cfg)
    assert 280_000_000 <= est <= 350_000_000

    cuda_dev = torch.device("cuda")
    m_80, a_80, _ = select_batch_preset(
        cuda_dev, effective_batch_size=64, vram_gb_override=80.0, model_params=est
    )
    assert (m_80, a_80) == (16, 4)

    m_40, a_40, _ = select_batch_preset(
        cuda_dev, effective_batch_size=32, vram_gb_override=40.0, model_params=est
    )
    assert (m_40, a_40) == (8, 4)

    m_24, a_24, _ = select_batch_preset(
        cuda_dev, effective_batch_size=32, vram_gb_override=24.0, model_params=est
    )
    assert (m_24, a_24) == (4, 8)

    # Strict vocab_size == len(vocab) validation
    texts = ["太郎は駅へ急いだ。"]
    tok_map, _ = build_vocab_from_texts(texts, target_vocab_size=512, split_mode="B")
    vfile = tmp_path / "v512.json"
    vfile.write_text(
        json.dumps({"max_vocab_size": 512, "split_mode": "B", "token_to_id": tok_map}),
        encoding="utf-8",
    )
    ok_tok = ProposedIMETokenizer(max_vocab_size=512, split_mode="B", vocab_path=str(vfile))
    assert ok_tok.vocab_size == 512

    try:
        ProposedIMETokenizer(max_vocab_size=1024, split_mode="B", vocab_path=str(vfile))
        raise AssertionError("Expected ValueError for mismatched vocab_size")
    except ValueError:
        pass

    v64_out, m64_out = resolve_vocab_output_paths(cfg, target_vocab_size=64000)
    assert v64_out == "data/vocab_64k.json"
    assert m64_out == "data/vocab_64k_meta.json"


def test_long_run_cache_doc_scaling_and_cosine_resume(tmp_path: Path) -> None:
    assert compute_needed_train_docs(2500, 32) == 80000
    assert compute_needed_train_docs(5000, 32) == 100000
    assert compute_needed_train_docs(10000, 32) == 100000

    # Verify Cosine LR + ortho_late_boost continuation from 5k -> 10k
    model = ProposedJapaneseLM(vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    sched_5k = build_cosine_warmup_scheduler(opt, total_steps=5000, warmup_ratio=0.08)
    scaler = _create_grad_scaler(enabled=False)
    for _ in range(5000):
        opt.step()
        sched_5k.step()

    ckpt = save_latest_checkpoint(
        tmp_path / "full", "full", 5000, model, opt, sched_5k, scaler, {"full": []}, {"seed": 42}
    )

    model2 = ProposedJapaneseLM(vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=256)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=2e-4)
    sched_10k = build_cosine_warmup_scheduler(opt2, total_steps=10000, warmup_ratio=0.08)
    scaler2 = _create_grad_scaler(enabled=False)
    step_loaded, _, _, _ = load_latest_checkpoint(ckpt, model2, opt2, sched_10k, scaler2, torch.device("cpu"))
    assert step_loaded == 5000

    sched_10k.step()
    lr_5001 = opt2.param_groups[0]["lr"]
    assert 0.1 * 2e-4 < lr_5001 < 2e-4

    eff_ortho_5001, _ = compute_loss_weights(
        base_ortho=0.05,
        base_arg=0.15,
        step=5001,
        total_steps=10000,
        ortho_warmup_steps=500,
        ortho_late_boost=1.5,
    )
    eff_ortho_10000, _ = compute_loss_weights(
        base_ortho=0.05,
        base_subj=0.15,
        step=10000,
        total_steps=10000,
        ortho_warmup_steps=500,
        ortho_late_boost=1.5,
    )
    assert 0.05 < eff_ortho_5001 < eff_ortho_10000
    assert abs(eff_ortho_10000 - 0.075) < 1e-6
