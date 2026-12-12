"""Unit tests for GPU precision selection, cosine warmup scheduler, checkpoint/resume, and plots."""

import math
from pathlib import Path
import torch

from scripts.run_scaleup_experiment import (
    _create_grad_scaler,
    analyze_crossovers,
    build_cosine_warmup_scheduler,
    find_latest_checkpoint,
    generate_scaleup_plot,
    generate_scaleup_report,
    load_checkpoint,
    load_metrics_history,
    save_checkpoint,
    save_metrics_history,
    select_amp_config,
)
from src.contracts import ModelOutput
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def test_select_amp_config_auto_fallback() -> None:
    cpu_cfg = select_amp_config(torch.device("cpu"))
    assert cpu_cfg.enabled is False
    assert cpu_cfg.dtype == torch.float32
    assert cpu_cfg.use_scaler is False

    cuda_dev = torch.device("cuda")
    a100_cfg = select_amp_config(cuda_dev, bf16_supported_override=True)
    assert a100_cfg.enabled is True
    assert a100_cfg.dtype == torch.bfloat16
    assert a100_cfg.use_scaler is False

    t4_cfg = select_amp_config(cuda_dev, bf16_supported_override=False)
    assert t4_cfg.enabled is True
    assert t4_cfg.dtype == torch.float16
    assert t4_cfg.use_scaler is True


def test_model_output_accepts_float16() -> None:
    logits = torch.randn(1, 4, 32, dtype=torch.float16)
    hidden = torch.randn(1, 4, 16, dtype=torch.float16)
    arg_logits = torch.randn(1, 3, 32, dtype=torch.float16)
    arg_positions = torch.tensor([[0, 3]], dtype=torch.int64)
    out = ModelOutput(
        logits=logits,
        hidden_states=hidden,
        arg_logits=arg_logits,
        arg_positions=arg_positions,
    )
    assert out.logits.dtype == torch.float16
    assert out.arg_logits is not None and out.arg_logits.shape == (1, 3, 32)


def test_cosine_warmup_scheduler() -> None:
    param = torch.nn.Parameter(torch.zeros(4))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_steps=100, warmup_ratio=0.1, min_lr_ratio=0.1
    )

    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    # Warmup (steps 0..9): monotonically increasing up to 1e-3
    assert math.isclose(lrs[0], 1e-4, rel_tol=1e-5)
    assert math.isclose(lrs[9], 1e-3, rel_tol=1e-5)
    assert lrs[5] > lrs[0]
    # Decay: final LR near min_lr_ratio * base_lr = 1e-4
    assert lrs[-1] < lrs[50] < lrs[9]
    assert math.isclose(lrs[-1], 1e-4, rel_tol=0.05)


def test_checkpoint_save_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(7)
    tok = ProposedIMETokenizer(max_vocab_size=512, split_mode="B", freeze_vocab=False)
    tok.encode_single("太郎は学校へ行った。")

    model = ProposedJapaneseLM(
        vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=128
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_cosine_warmup_scheduler(opt, total_steps=20, warmup_ratio=0.1)
    scaler = _create_grad_scaler(enabled=False)

    # Simulate 2 steps
    for _ in range(2):
        opt.zero_grad()
        x = torch.randint(0, 512, (1, 8))
        emb = model.token_embed(x).sum()
        emb.backward()
        opt.step()
        sched.step()

    ckpt_dir = tmp_path / "full"
    save_checkpoint(ckpt_dir, 2, model, opt, sched, scaler, tok, {"seed": 7})

    latest = find_latest_checkpoint(ckpt_dir)
    assert latest is not None
    assert latest.name == "checkpoint_step2.pt"

    # Load into fresh objects
    model2 = ProposedJapaneseLM(
        vocab_size=512, hidden_size=128, num_layers=1, num_heads=4, ffn_size=128
    )
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = build_cosine_warmup_scheduler(opt2, total_steps=20, warmup_ratio=0.1)
    scaler2 = _create_grad_scaler(enabled=False)

    resumed_step = load_checkpoint(latest, model2, opt2, sched2, scaler2, torch.device("cpu"))
    assert resumed_step == 2
    assert torch.allclose(model.token_embed.weight, model2.token_embed.weight)
    assert math.isclose(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"], rel_tol=1e-7)

    # Verify metrics history round-trip
    hist_path = tmp_path / "metrics_history.json"
    save_metrics_history(hist_path, {"full": [{"step": 2, "val_ppl": 120.0}]})
    loaded_hist = load_metrics_history(hist_path)
    assert loaded_hist["full"][0]["val_ppl"] == 120.0


def test_crossover_plot_and_report(tmp_path: Path) -> None:
    history = {
        "full": [
            {
                "step": 500,
                "lr": 3e-4,
                "train_loss": 5.0,
                "val_loss": 4.99,
                "val_bpc": 4.4,
                "val_ppl": 147.67,
                "zero_pronoun_accuracy": 0.4,
                "zero_pronoun_seq_accuracy": 0.3,
                "disentanglement_gap": 0.05,
            },
            {
                "step": 1000,
                "lr": 2e-4,
                "train_loss": 4.5,
                "val_loss": 4.60,
                "val_bpc": 4.1,
                "val_ppl": 99.5,
                "zero_pronoun_accuracy": 0.6,
                "zero_pronoun_seq_accuracy": 0.5,
                "disentanglement_gap": 0.08,
            },
        ],
        "sym_rope": [
            {
                "step": 500,
                "lr": 3e-4,
                "train_loss": 4.9,
                "val_loss": 4.91,
                "val_bpc": 4.35,
                "val_ppl": 136.58,
                "zero_pronoun_accuracy": 0.4,
                "zero_pronoun_seq_accuracy": 0.3,
                "disentanglement_gap": 0.02,
            },
            {
                "step": 1000,
                "lr": 2e-4,
                "train_loss": 4.6,
                "val_loss": 4.70,
                "val_bpc": 4.2,
                "val_ppl": 110.0,
                "zero_pronoun_accuracy": 0.5,
                "zero_pronoun_seq_accuracy": 0.4,
                "disentanglement_gap": 0.03,
            },
        ],
    }

    crossovers = analyze_crossovers(history["full"], history["sym_rope"])
    assert crossovers["val_ppl_crossover_step"] == 1000
    assert crossovers["zero_pronoun_accuracy_crossover_step"] == 1000
    assert crossovers["zero_pronoun_seq_accuracy_crossover_step"] == 1000

    plot_path = generate_scaleup_plot(history, tmp_path / "curves.png")
    assert plot_path.exists() and plot_path.stat().st_size > 0

    metadata = {
        "timestamp": "2026-12-08 17:30:00",
        "platform": "Windows 10",
        "torch_version": torch.__version__,
        "device_name": "CPU",
        "amp_label": "float32 (CPU)",
        "steps": 1000,
        "eval_interval": 500,
        "micro_batch_size": 4,
        "grad_accum_steps": 8,
        "warmup_ratio": 0.08,
        "seed": 42,
        "benchmark_path": "data/eval_benchmark_ja.json",
    }
    report_path = generate_scaleup_report(history, metadata, tmp_path / "report.md", plot_path)
    text = report_path.read_text(encoding="utf-8")
    assert "Step 1000" in text
    assert "curves.png" in text
