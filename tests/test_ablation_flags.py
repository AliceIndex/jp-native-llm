"""Unit tests for ablation flags (ortho reg, asymmetric RoPE, pointer copy) and report generation."""

import json
from pathlib import Path
import torch

from scripts.run_ablation import save_ablation_outputs
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.proposed_lm import ProposedJapaneseLM, ProposedModelConfig
from src.model.rope import AsymmetricJapaneseRoPE, StandardRoPE
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def _make_sample_batch():
    tok = ProposedIMETokenizer(max_vocab_size=1024, split_mode="B", freeze_vocab=False)
    texts = [
        "太郎は駅へ急いだ。しかし、電車に乗り遅れた。",
        "花子は手紙を書いた。そして、ポストに投函した。",
    ]
    batch = tok.batch_encode(texts, max_len=64, device="cpu", is_training=True, arg_drop_prob=1.0)
    assert batch.arg_targets is not None
    return batch, batch.arg_targets


def test_ablation_use_ortho_reg_false() -> None:
    torch.manual_seed(42)
    batch, arg_targets = _make_sample_batch()
    cfg = ProposedModelConfig(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
        use_ortho_reg=False,
    )
    model = ProposedJapaneseLM(config=cfg)
    loss_on = JapaneseCompositeLoss(
        vocab_size=1024, hidden_size=128, lambda_ortho=0.05, lambda_arg=0.15, use_ortho_reg=True
    )
    loss_off = JapaneseCompositeLoss(
        vocab_size=1024, hidden_size=128, lambda_ortho=0.05, lambda_arg=0.15, use_ortho_reg=False
    )

    out = model(batch)
    d_on = loss_on(
        out.logits, out.hidden_states, batch.input_ids, arg_targets, out.arg_logits, out.arg_positions
    )
    d_off = loss_off(
        out.logits, out.hidden_states, batch.input_ids, arg_targets, out.arg_logits, out.arg_positions
    )

    assert float(d_off["loss_ortho"].item()) == 0.0
    assert float(d_on["loss_ortho"].item()) > 0.0
    assert float(d_off["loss"].item()) < float(d_on["loss"].item())

    d_off["loss"].backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()


def test_ablation_use_asymmetric_rope_false() -> None:
    torch.manual_seed(42)
    batch, arg_targets = _make_sample_batch()
    model_asym = ProposedJapaneseLM(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
        use_asymmetric_rope=True,
    )
    model_sym = ProposedJapaneseLM(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
        use_asymmetric_rope=False,
    )
    model_sym.load_state_dict(model_asym.state_dict(), strict=False)

    assert isinstance(model_asym.layers[0].attn.rope, AsymmetricJapaneseRoPE)
    assert isinstance(model_sym.layers[0].attn.rope, StandardRoPE)

    out_asym = model_asym(batch)
    out_sym = model_sym(batch)
    assert not torch.allclose(out_asym.logits, out_sym.logits)

    criterion = JapaneseCompositeLoss(vocab_size=1024, hidden_size=128)
    loss_dict = criterion(
        out_sym.logits,
        out_sym.hidden_states,
        batch.input_ids,
        arg_targets,
        out_sym.arg_logits,
        out_sym.arg_positions,
    )
    loss_dict["loss"].backward()
    for p in model_sym.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()


def test_ablation_use_pointer_copy_false() -> None:
    torch.manual_seed(42)
    batch, arg_targets = _make_sample_batch()
    model_ptr = ProposedJapaneseLM(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
        use_pointer_copy=True,
    )
    model_noptr = ProposedJapaneseLM(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        ffn_size=256,
        use_pointer_copy=False,
    )
    model_noptr.load_state_dict(model_ptr.state_dict(), strict=False)

    out_ptr = model_ptr(batch)
    out_noptr = model_noptr(batch)

    assert out_noptr.arg_logits is not None and out_noptr.arg_positions is not None
    b_idx = out_noptr.arg_positions[:, 0]
    t_idx = out_noptr.arg_positions[:, 1]
    assert torch.allclose(
        out_noptr.arg_logits, out_noptr.logits[b_idx, t_idx].unsqueeze(1).expand(-1, 3, -1)
    )
    assert not torch.allclose(out_ptr.arg_logits, out_noptr.arg_logits)

    criterion = JapaneseCompositeLoss(vocab_size=1024, hidden_size=128)
    loss_dict = criterion(
        out_noptr.logits,
        out_noptr.hidden_states,
        batch.input_ids,
        arg_targets,
        out_noptr.arg_logits,
        out_noptr.arg_positions,
    )
    loss_dict["loss"].backward()
    for p in model_noptr.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()


def test_ablation_report_generation(tmp_path: Path) -> None:
    results = [
        {
            "key": "full",
            "label": "Full Proposed (`full`)",
            "description": "all on",
            "flags": {"use_ortho_reg": True, "use_asymmetric_rope": True, "use_pointer_copy": True},
            "zero_pronoun_accuracy": 0.5000,
            "zero_pronoun_seq_accuracy": 0.4000,
            "sim_v_fact": 0.7000,
            "sim_v_social_modality": 0.6200,
            "disentanglement_gap": 0.0800,
            "train_loss": 4.8000,
            "val_loss": 4.9000,
            "val_bpc": 4.4000,
            "val_ppl": 134.2898,
            "elapsed_sec": 10.0,
        },
        {
            "key": "no_ortho",
            "label": "w/o Orthogonal Reg (`no_ortho`)",
            "description": "no ortho",
            "flags": {"use_ortho_reg": False, "use_asymmetric_rope": True, "use_pointer_copy": True},
            "zero_pronoun_accuracy": 0.4000,
            "zero_pronoun_seq_accuracy": 0.4000,
            "sim_v_fact": 0.7100,
            "sim_v_social_modality": 0.6900,
            "disentanglement_gap": 0.0200,
            "train_loss": 4.7800,
            "val_loss": 4.9100,
            "val_bpc": 4.4100,
            "val_ppl": 135.6394,
            "elapsed_sec": 9.8,
        },
        {
            "key": "sym_rope",
            "label": "w/o Asymmetric RoPE (`sym_rope`)",
            "description": "sym rope",
            "flags": {"use_ortho_reg": True, "use_asymmetric_rope": False, "use_pointer_copy": True},
            "zero_pronoun_accuracy": 0.4000,
            "zero_pronoun_seq_accuracy": 0.3000,
            "sim_v_fact": 0.7200,
            "sim_v_social_modality": 0.6700,
            "disentanglement_gap": 0.0500,
            "train_loss": 4.8500,
            "val_loss": 4.9500,
            "val_bpc": 4.4500,
            "val_ppl": 141.1750,
            "elapsed_sec": 9.9,
        },
        {
            "key": "no_pointer",
            "label": "w/o Pointer Copy (`no_pointer`)",
            "description": "no pointer",
            "flags": {"use_ortho_reg": True, "use_asymmetric_rope": True, "use_pointer_copy": False},
            "zero_pronoun_accuracy": 0.2000,
            "zero_pronoun_seq_accuracy": 0.3000,
            "sim_v_fact": 0.7100,
            "sim_v_social_modality": 0.6400,
            "disentanglement_gap": 0.0700,
            "train_loss": 4.8200,
            "val_loss": 4.9200,
            "val_bpc": 4.4200,
            "val_ppl": 137.0026,
            "elapsed_sec": 9.5,
        },
    ]
    metadata = {
        "timestamp": "2026-12-08 16:00:00",
        "platform": "Windows 11",
        "torch_version": torch.__version__,
        "device_name": "CPU",
        "steps": 10,
        "seed": 42,
        "config_path": "configs/proposed_135m.yaml",
        "benchmark_path": "data/eval_benchmark_ja.json",
        "datasets": [
            {"name": "izumi-lab/wikipedia-ja-20230720", "prob": 0.5},
            {"name": "globis-university/aozorabunko-clean", "prob": 0.35},
            {"name": "izumi-lab/wikinews-ja-20230728", "prob": 0.15},
        ],
        "hidden_size": 768,
        "d_fact": 384,
        "d_social": 192,
        "d_modality": 192,
    }

    md_path, json_path = save_ablation_outputs(
        results=results,
        metadata=metadata,
        md_output_path=str(tmp_path / "report.md"),
        json_output_path=str(tmp_path / "results.json"),
    )
    md_text = md_path.read_text(encoding="utf-8")
    assert "Δ Accuracy" in md_text
    assert "Δ Gap" in md_text
    assert "w/o Pointer Copy (`no_pointer`)" in md_text
    assert "w/o Orthogonal Reg (`no_ortho`)" in md_text

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 4
    assert payload["results"][3]["delta_accuracy"] == -0.3
    assert payload["results"][1]["delta_gap"] == -0.06
