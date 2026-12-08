"""Unified Google Colab (L4/A100) experiment runner for ablation and scale-up studies."""

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from scripts.eval_zero_pronoun import eval_proposed, load_benchmark_data
from scripts.run_ablation import (
    ABLATION_CONDITIONS,
    AblationCondition,
    _prepare_corpus_slice,
    save_ablation_outputs,
)
from scripts.run_scaleup_experiment import (
    CONDITIONS as SCALEUP_CONDITIONS,
    AmpConfig,
    _capture_rng_state,
    _create_grad_scaler,
    _restore_rng_state,
    build_cosine_warmup_scheduler,
    generate_scaleup_plot,
    generate_scaleup_report,
    load_metrics_history,
    save_metrics_history,
    select_amp_config,
)
from scripts.train_compare import (
    evaluate_proposed,
    load_config,
    set_seed,
    stream_texts,
)
from src.loss.composite_loss import JapaneseCompositeLoss
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def select_batch_preset(
    device: torch.device,
    effective_batch_size: int = 32,
    micro_batch_size_override: Optional[int] = None,
    grad_accum_override: Optional[int] = None,
    vram_gb_override: Optional[float] = None,
) -> Tuple[int, int, str]:
    """Select (micro_batch_size, grad_accum_steps, preset_label) based on GPU VRAM."""
    if micro_batch_size_override is not None and grad_accum_override is not None:
        return (
            int(micro_batch_size_override),
            int(grad_accum_override),
            "manual",
        )

    if vram_gb_override is not None:
        vram_gb = float(vram_gb_override)
    elif device.type == "cuda" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        vram_gb = 0.0

    if vram_gb >= 36.0:
        auto_micro, label = 16, f"A100/High-VRAM ({vram_gb:.1f}GB)"
    elif vram_gb >= 20.0:
        auto_micro, label = 8, f"L4/Mid-VRAM ({vram_gb:.1f}GB)"
    else:
        auto_micro, label = 4, f"T4/3060/CPU ({vram_gb:.1f}GB)"

    micro_bs = int(micro_batch_size_override) if micro_batch_size_override is not None else auto_micro
    accum_steps = (
        int(grad_accum_override)
        if grad_accum_override is not None
        else max(1, effective_batch_size // max(micro_bs, 1))
    )
    return micro_bs, accum_steps, label


def load_fixed_tokenizer(cfg: Dict[str, Any]) -> ProposedIMETokenizer:
    """Load the pre-built fixed vocabulary from config.tokenizer.vocab_path."""
    tok_cfg = cfg["tokenizer"]
    vocab_size = int(tok_cfg["max_vocab_size"])
    split_mode = str(tok_cfg["split_mode"])
    vocab_path = tok_cfg.get("vocab_path")
    if not vocab_path:
        raise ValueError("tokenizer.vocab_path must be set in config for fixed-vocab runs.")
    if not Path(vocab_path).exists():
        raise FileNotFoundError(
            f"Fixed vocabulary file not found: {vocab_path}. "
            "Run `python -m scripts.build_vocab` first."
        )
    return ProposedIMETokenizer(
        max_vocab_size=vocab_size,
        split_mode=split_mode,
        vocab_path=str(vocab_path),
    )


def save_latest_checkpoint(
    cond_ckpt_dir: Path,
    condition_key: str,
    step: int,
    model: ProposedJapaneseLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    metrics_history: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
) -> Path:
    """Save checkpoint_latest.pt with full training state and evaluation history."""
    cond_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cond_ckpt_dir / "checkpoint_latest.pt"
    torch.save(
        {
            "condition": condition_key,
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": _capture_rng_state(),
            "metrics_history": metrics_history,
            "config": cfg,
        },
        ckpt_path,
    )
    return ckpt_path


def load_latest_checkpoint(
    ckpt_path: Path,
    model: ProposedJapaneseLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    device: torch.device,
) -> Tuple[int, Dict[str, List[Dict[str, Any]]]]:
    """Restore model, optimizer, scheduler, scaler, RNG state, and history from checkpoint_latest.pt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    _restore_rng_state(ckpt.get("rng_state"))
    return int(ckpt["step"]), ckpt.get("metrics_history", {})


def _build_ablation_condition(key: str) -> AblationCondition:
    for cond in ABLATION_CONDITIONS:
        if cond.key == key:
            return cond
    if key in SCALEUP_CONDITIONS:
        sc = SCALEUP_CONDITIONS[key]
        return AblationCondition(
            key=sc.key,
            label=sc.label,
            description=sc.label,
            use_ortho_reg=sc.use_ortho_reg,
            use_asymmetric_rope=sc.use_asymmetric_rope,
            use_pointer_copy=sc.use_pointer_copy,
        )
    raise ValueError(f"Unknown condition key: {key!r}")


def run_ablation_mode(
    cfg: Dict[str, Any],
    tokenizer: ProposedIMETokenizer,
    steps: int,
    seed: int,
    micro_bs: int,
    accum_steps: int,
    warmup_ratio: float,
    ortho_warmup_steps: int,
    amp_cfg: AmpConfig,
    device: torch.device,
    device_name: str,
    ckpt_root: Path,
    report_path: Path,
    json_path: Path,
    benchmark_path: str,
    resume: bool,
) -> None:
    """Run 4-way ablation with fixed vocab, ortho warmup, and per-condition resume."""
    progress_path = ckpt_root / "ablation_progress.json"
    completed_by_key: Dict[str, Dict[str, Any]] = {}
    if resume and progress_path.exists():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        for row in saved.get("results", []):
            completed_by_key[row["key"]] = row

    val_texts, _, train_docs = _prepare_corpus_slice(
        cfg, steps=steps, micro_bs=micro_bs, accum_steps=accum_steps, warmup_limit=0
    )
    zp_cases, nc_pairs, bench_src = load_benchmark_data(benchmark_path)

    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]
    hidden_size = int(model_cfg["hidden_size"])
    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = tokenizer.vocab_size

    results: List[Dict[str, Any]] = []
    for cond in ABLATION_CONDITIONS:
        if resume and cond.key in completed_by_key:
            print(f"[ablation] Skipping already-completed condition: {cond.key}")
            results.append(completed_by_key[cond.key])
            continue

        print(f"\n=== Colab Ablation Condition: {cond.label} ===")
        set_seed(seed)
        model = ProposedJapaneseLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=int(model_cfg["num_layers"]),
            num_heads=int(model_cfg["num_heads"]),
            ffn_size=int(model_cfg["ffn_size"]),
            fact_ratio=float(model_cfg["fact_ratio"]),
            social_ratio=float(model_cfg["social_ratio"]),
            modality_ratio=float(model_cfg["modality_ratio"]),
            theta_fact=float(model_cfg["theta_fact"]),
            theta_social=float(model_cfg["theta_social"]),
            use_ortho_reg=cond.use_ortho_reg,
            use_asymmetric_rope=cond.use_asymmetric_rope,
            use_pointer_copy=cond.use_pointer_copy,
        ).to(device)
        criterion = JapaneseCompositeLoss(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            lambda_ortho=float(loss_cfg["lambda_ortho"]),
            lambda_subj=float(loss_cfg["lambda_subj"]),
            use_ortho_reg=cond.use_ortho_reg,
            ortho_warmup_steps=ortho_warmup_steps,
        ).to(device)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"])
        )
        scheduler = build_cosine_warmup_scheduler(optimizer, steps, warmup_ratio=warmup_ratio)
        scaler = _create_grad_scaler(enabled=amp_cfg.use_scaler)

        log_interval = max(1, min(50, steps // 5)) if steps >= 5 else 1
        start_time = time.time()
        model.train()
        doc_cursor = 0
        num_docs = len(train_docs)
        final_train_loss = 0.0

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum_steps):
                batch_texts = []
                for _ in range(micro_bs):
                    batch_texts.append(train_docs[doc_cursor % num_docs])
                    doc_cursor += 1
                with torch.autocast(
                    device_type=device.type, dtype=amp_cfg.dtype, enabled=amp_cfg.enabled
                ):
                    batch = tokenizer.batch_encode(
                        batch_texts, max_len=max_seq_len, device=device, is_training=True
                    )
                    out = model(batch)
                    loss_dict = criterion(
                        out.logits,
                        out.hidden_states,
                        batch.input_ids,
                        subj_target_ids=batch.subj_targets,
                        subj_logits=out.subj_logits,
                        current_step=step,
                    )
                    loss = loss_dict["loss"] / accum_steps
                if amp_cfg.use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.item())

            if amp_cfg.use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
                optimizer.step()
            scheduler.step()
            final_train_loss = step_loss

            if step % log_interval == 0 or step == steps:
                print(
                    f"[{cond.key}] step={step}/{steps} train_loss={final_train_loss:.4f} "
                    f"elapsed={time.time() - start_time:.1f}s"
                )

        val_loss, val_bpc = evaluate_proposed(
            model, tokenizer, val_texts, max_seq_len, micro_bs, device
        )
        eval_metrics = eval_proposed(model, tokenizer, zp_cases, nc_pairs, device)
        row = {
            "key": cond.key,
            "label": cond.label,
            "description": cond.description,
            "flags": {
                "use_ortho_reg": cond.use_ortho_reg,
                "use_asymmetric_rope": cond.use_asymmetric_rope,
                "use_pointer_copy": cond.use_pointer_copy,
            },
            "zero_pronoun_accuracy": float(eval_metrics["zero_pronoun_accuracy"]),
            "zero_pronoun_seq_accuracy": float(eval_metrics["zero_pronoun_seq_accuracy"]),
            "sim_v_fact": float(eval_metrics["sim_v_fact"]),
            "sim_v_social_modality": float(eval_metrics["sim_v_social_modality"]),
            "disentanglement_gap": float(eval_metrics["disentanglement_gap"]),
            "train_loss": round(final_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_bpc": round(val_bpc, 4),
            "val_ppl": round(math.exp(min(val_loss, 20.0)), 4),
            "elapsed_sec": round(time.time() - start_time, 2),
        }
        results.append(row)
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        del model, optimizer, scheduler, criterion
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    d_fact = int(hidden_size * float(model_cfg["fact_ratio"]))
    d_social = int(hidden_size * float(model_cfg["social_ratio"]))
    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": f"{platform.system()} {platform.release()}",
        "torch_version": torch.__version__,
        "device_name": f"{device_name} ({amp_cfg.label})",
        "steps": int(steps),
        "seed": int(seed),
        "config_path": "configs/proposed_135m.yaml",
        "benchmark_path": bench_src,
        "datasets": cfg.get("data", {}).get("datasets", []),
        "hidden_size": hidden_size,
        "d_fact": d_fact,
        "d_social": d_social,
        "d_modality": hidden_size - d_fact - d_social,
    }
    md_p, js_p = save_ablation_outputs(results, metadata, str(report_path), str(json_path))
    print(f"\n[ablation] Saved Markdown report: {md_p}")
    print(f"[ablation] Saved JSON results: {js_p}")


def run_scaleup_mode(
    cfg: Dict[str, Any],
    tokenizer: ProposedIMETokenizer,
    condition_keys: List[str],
    steps: int,
    eval_interval: int,
    save_interval: int,
    seed: int,
    micro_bs: int,
    accum_steps: int,
    warmup_ratio: float,
    ortho_warmup_steps: int,
    amp_cfg: AmpConfig,
    device: torch.device,
    device_name: str,
    ckpt_root: Path,
    report_path: Path,
    plot_path: Path,
    benchmark_path: str,
    resume: bool,
) -> None:
    """Run scale-up comparison with checkpoint_latest.pt resume and curve plotting."""
    history_path = ckpt_root / "metrics_history.json"
    history = load_metrics_history(history_path) if resume else {}
    zp_cases, nc_pairs, bench_src = load_benchmark_data(benchmark_path)

    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]
    hidden_size = int(model_cfg["hidden_size"])
    max_seq_len = int(model_cfg["max_seq_len"])
    vocab_size = tokenizer.vocab_size

    for key in condition_keys:
        cond = _build_ablation_condition(key)
        cond_ckpt_dir = ckpt_root / cond.key
        latest_ckpt = cond_ckpt_dir / "checkpoint_latest.pt"

        existing_rows = history.get(cond.key, [])
        if resume and existing_rows and int(existing_rows[-1]["step"]) >= steps:
            print(f"[scaleup] Skipping already-completed condition: {cond.key} (step={existing_rows[-1]['step']})")
            continue

        print(f"\n=== Colab Scale-up Condition: {cond.label} ===")
        set_seed(seed)
        val_texts, train_stream = stream_texts(cfg)
        train_iter = iter(train_stream)

        model = ProposedJapaneseLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=int(model_cfg["num_layers"]),
            num_heads=int(model_cfg["num_heads"]),
            ffn_size=int(model_cfg["ffn_size"]),
            fact_ratio=float(model_cfg["fact_ratio"]),
            social_ratio=float(model_cfg["social_ratio"]),
            modality_ratio=float(model_cfg["modality_ratio"]),
            theta_fact=float(model_cfg["theta_fact"]),
            theta_social=float(model_cfg["theta_social"]),
            use_ortho_reg=cond.use_ortho_reg,
            use_asymmetric_rope=cond.use_asymmetric_rope,
            use_pointer_copy=cond.use_pointer_copy,
        ).to(device)
        criterion = JapaneseCompositeLoss(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            lambda_ortho=float(loss_cfg["lambda_ortho"]),
            lambda_subj=float(loss_cfg["lambda_subj"]),
            use_ortho_reg=cond.use_ortho_reg,
            ortho_warmup_steps=ortho_warmup_steps,
        ).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"])
        )
        scheduler = build_cosine_warmup_scheduler(optimizer, steps, warmup_ratio=warmup_ratio)
        scaler = _create_grad_scaler(enabled=amp_cfg.use_scaler)

        start_step = 0
        if resume and latest_ckpt.exists():
            start_step, loaded_hist = load_latest_checkpoint(
                latest_ckpt, model, optimizer, scheduler, scaler, device
            )
            if loaded_hist:
                history.update(loaded_hist)
            print(f"[{cond.key}] Resumed from {latest_ckpt} at step {start_step}/{steps}")
            for _ in range(start_step * accum_steps * micro_bs):
                if next(train_iter, None) is None:
                    break
        else:
            history[cond.key] = []

        cond_history = [r for r in history.get(cond.key, []) if int(r["step"]) <= start_step]
        history[cond.key] = cond_history

        start_time = time.time()
        model.train()

        for step in range(start_step + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum_steps):
                batch_texts = []
                for _ in range(micro_bs):
                    doc = next(train_iter, None)
                    if doc is None:
                        _, train_stream = stream_texts(cfg)
                        train_iter = iter(train_stream)
                        doc = next(train_iter)
                    batch_texts.append(doc)
                with torch.autocast(
                    device_type=device.type, dtype=amp_cfg.dtype, enabled=amp_cfg.enabled
                ):
                    batch = tokenizer.batch_encode(
                        batch_texts, max_len=max_seq_len, device=device, is_training=True
                    )
                    out = model(batch)
                    loss_dict = criterion(
                        out.logits,
                        out.hidden_states,
                        batch.input_ids,
                        subj_target_ids=batch.subj_targets,
                        subj_logits=out.subj_logits,
                        current_step=step,
                    )
                    loss = loss_dict["loss"] / accum_steps
                if amp_cfg.use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.item())

            if amp_cfg.use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
                optimizer.step()
            scheduler.step()

            if step % eval_interval == 0 or step == steps:
                val_loss, val_bpc = evaluate_proposed(
                    model, tokenizer, val_texts, max_seq_len, micro_bs, device
                )
                eval_metrics = eval_proposed(model, tokenizer, zp_cases, nc_pairs, device)
                model.train()
                val_ppl = round(math.exp(min(val_loss, 20.0)), 4)
                lr_now = float(optimizer.param_groups[0]["lr"])
                row = {
                    "condition": cond.key,
                    "step": step,
                    "lr": round(lr_now, 8),
                    "train_loss": round(step_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_bpc": round(val_bpc, 4),
                    "val_ppl": val_ppl,
                    "zero_pronoun_accuracy": float(eval_metrics["zero_pronoun_accuracy"]),
                    "zero_pronoun_seq_accuracy": float(eval_metrics["zero_pronoun_seq_accuracy"]),
                    "sim_v_fact": float(eval_metrics["sim_v_fact"]),
                    "sim_v_social_modality": float(eval_metrics["sim_v_social_modality"]),
                    "disentanglement_gap": float(eval_metrics["disentanglement_gap"]),
                    "elapsed_sec": round(time.time() - start_time, 2),
                }
                cond_history.append(row)
                history[cond.key] = cond_history
                save_metrics_history(history_path, history)
                print(
                    f"[{cond.key}] step={step}/{steps} lr={lr_now:.2e} "
                    f"train_loss={step_loss:.4f} val_ppl={val_ppl:.2f} "
                    f"zp_acc={row['zero_pronoun_accuracy']:.4f} "
                    f"gap={row['disentanglement_gap']:.4f}"
                )

            if step % save_interval == 0 or step == steps:
                ckpt_p = save_latest_checkpoint(
                    cond_ckpt_dir, cond.key, step, model, optimizer, scheduler, scaler, history, cfg
                )
                print(f"[{cond.key}] Saved checkpoint: {ckpt_p}")

        del model, optimizer, scheduler, criterion
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    saved_plot = generate_scaleup_plot(history, plot_path)
    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": f"{platform.system()} {platform.release()}",
        "torch_version": torch.__version__,
        "device_name": device_name,
        "amp_label": amp_cfg.label,
        "steps": int(steps),
        "eval_interval": int(eval_interval),
        "micro_batch_size": micro_bs,
        "grad_accum_steps": accum_steps,
        "warmup_ratio": float(warmup_ratio),
        "seed": int(seed),
        "benchmark_path": bench_src,
    }
    saved_report = generate_scaleup_report(history, metadata, report_path, saved_plot)
    print(f"\n[scaleup] Saved metrics history: {history_path}")
    print(f"[scaleup] Saved curves plot: {saved_plot}")
    print(f"[scaleup] Saved Markdown report: {saved_report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Colab experiment runner.")
    parser.add_argument("--mode", choices=["ablation", "scaleup"], default="scaleup")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--conditions", type=str, default="full,sym_rope")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--effective_batch_size", type=int, default=32)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--ortho_warmup_steps", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--config", type=str, default="configs/proposed_135m.yaml")
    parser.add_argument("--benchmark", type=str, default="data/eval_benchmark_ja.json")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    amp_cfg = select_amp_config(device)
    micro_bs, accum_steps, batch_preset = select_batch_preset(
        device,
        effective_batch_size=args.effective_batch_size,
        micro_batch_size_override=args.micro_batch_size,
        grad_accum_override=args.grad_accum_steps,
    )

    cfg = load_config(args.config)
    cfg["seed"] = int(args.seed)
    tokenizer = load_fixed_tokenizer(cfg)

    steps = args.steps if args.steps is not None else (500 if args.mode == "ablation" else 2500)
    ortho_warmup = (
        int(args.ortho_warmup_steps)
        if args.ortho_warmup_steps is not None
        else int(cfg.get("loss", {}).get("ortho_warmup_steps", 300))
    )
    resume = bool(args.resume or args.auto_resume)

    print(
        f"[colab] mode={args.mode} | device={device_name} | amp={amp_cfg.label} | "
        f"batch={micro_bs}x{accum_steps} ({batch_preset}) | vocab={tokenizer.vocab_size} | "
        f"ortho_warmup={ortho_warmup}"
    )

    if args.output_dir:
        out_root = Path(args.output_dir)
        ckpt_root = out_root / "checkpoints"
        ablation_report = out_root / "04_colab_ablation_report.md"
        ablation_json = out_root / "04_colab_ablation_results.json"
        scaleup_report = out_root / "05_colab_scaleup_report.md"
        scaleup_plot = out_root / "05_colab_scaleup_curves.png"
    else:
        ckpt_root = Path("outputs/colab_runs")
        ablation_report = Path("reports/04_colab_ablation_report.md")
        ablation_json = Path("reports/04_colab_ablation_results.json")
        scaleup_report = Path("reports/05_colab_scaleup_report.md")
        scaleup_plot = Path("reports/05_colab_scaleup_curves.png")

    if args.mode == "ablation":
        run_ablation_mode(
            cfg=cfg,
            tokenizer=tokenizer,
            steps=steps,
            seed=args.seed,
            micro_bs=micro_bs,
            accum_steps=accum_steps,
            warmup_ratio=args.warmup_ratio,
            ortho_warmup_steps=ortho_warmup,
            amp_cfg=amp_cfg,
            device=device,
            device_name=device_name,
            ckpt_root=ckpt_root,
            report_path=ablation_report,
            json_path=ablation_json,
            benchmark_path=args.benchmark,
            resume=resume,
        )
    else:
        cond_keys = [c.strip() for c in args.conditions.split(",") if c.strip()]
        run_scaleup_mode(
            cfg=cfg,
            tokenizer=tokenizer,
            condition_keys=cond_keys,
            steps=steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            seed=args.seed,
            micro_bs=micro_bs,
            accum_steps=accum_steps,
            warmup_ratio=args.warmup_ratio,
            ortho_warmup_steps=ortho_warmup,
            amp_cfg=amp_cfg,
            device=device,
            device_name=device_name,
            ckpt_root=ckpt_root,
            report_path=scaleup_report,
            plot_path=scaleup_plot,
            benchmark_path=args.benchmark,
            resume=resume,
        )


if __name__ == "__main__":
    main()
