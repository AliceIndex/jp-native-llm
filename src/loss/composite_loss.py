"""Composite loss for ProposedJapaneseLM: LM NTP + subspace orthogonality + Multi-Role <GA>/<WO>/<NI> loss."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import FIELD_ID, GA_ID, IGNORE_INDEX, NI_ID, PAD_ID, WO_ID


def compute_ortho_lambda(
    base_lambda: float,
    step: int,
    ortho_warmup_steps: int = 0,
) -> float:
    """Linearly warm up orthogonal regularization weight from 0.0 to base_lambda."""
    if ortho_warmup_steps <= 0 or step >= ortho_warmup_steps:
        return float(base_lambda)
    if step <= 0:
        return 0.0
    return float(base_lambda) * (float(step) / float(ortho_warmup_steps))


def compute_loss_weights(
    base_ortho: float,
    base_arg: Optional[float] = None,
    step: int = 0,
    total_steps: int = 0,
    ortho_warmup_steps: int = 0,
    ortho_late_boost: float = 1.0,
    subj_drop_loss_weight: float = 1.0,
    late_start_ratio: float = 0.5,
    arg_drop_loss_weight: Optional[float] = None,
    base_subj: Optional[float] = None,
) -> Tuple[float, float]:
    """Compute effective (lambda_ortho, lambda_arg) with warmup and late-phase ortho boost."""
    eff_ortho = compute_ortho_lambda(base_ortho, step, ortho_warmup_steps)
    resolved_base_arg = 0.15 if base_arg is None and base_subj is None else (
        base_subj if base_arg is None else base_arg
    )
    drop_w = subj_drop_loss_weight if arg_drop_loss_weight is None else arg_drop_loss_weight
    eff_arg = float(resolved_base_arg) * float(drop_w)
    if ortho_late_boost > 1.0 and total_steps > 0:
        start_step = int(round(total_steps * late_start_ratio))
        if step > start_step:
            progress = min(1.0, float(step - start_step) / float(max(1, total_steps - start_step)))
            eff_ortho *= 1.0 + (float(ortho_late_boost) - 1.0) * progress
    return eff_ortho, eff_arg


class JapaneseCompositeLoss(nn.Module):
    """Combined training objective preventing subspace collapse and learning multi-role zero pronouns."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 768,
        lambda_ortho: float = 0.05,
        lambda_subj: float = 0.15,
        use_ortho_reg: bool = True,
        ortho_warmup_steps: int = 0,
        total_steps: int = 0,
        ortho_late_boost: float = 1.0,
        subj_drop_loss_weight: float = 1.0,
        late_start_ratio: float = 0.5,
        fact_ratio: float = 0.5,
        social_ratio: float = 0.25,
        modality_ratio: float = 0.25,
        lambda_arg: Optional[float] = None,
        arg_drop_loss_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.lambda_ortho = lambda_ortho
        self.lambda_arg = float(lambda_subj if lambda_arg is None else lambda_arg)
        self.lambda_subj = self.lambda_arg
        self.use_ortho_reg = use_ortho_reg
        self.ortho_warmup_steps = ortho_warmup_steps
        self.total_steps = total_steps
        self.ortho_late_boost = ortho_late_boost
        self.arg_drop_loss_weight = float(
            subj_drop_loss_weight if arg_drop_loss_weight is None else arg_drop_loss_weight
        )
        self.subj_drop_loss_weight = self.arg_drop_loss_weight
        self.late_start_ratio = late_start_ratio

        self.d_fact = int(round(hidden_size * fact_ratio))
        self.d_social = int(round(hidden_size * social_ratio))
        self.d_modality = hidden_size - self.d_fact - self.d_social
        if self.d_fact <= 0 or self.d_social <= 0 or self.d_modality <= 0:
            raise ValueError(
                f"All subspace dimensions must be positive, got "
                f"({self.d_fact}, {self.d_social}, {self.d_modality}) for hidden_size={hidden_size}"
            )

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        arg_targets: Optional[torch.Tensor] = None,
        arg_logits: Optional[torch.Tensor] = None,
        arg_positions: Optional[torch.Tensor] = None,
        current_step: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Next-Token Prediction (excluding PAD, <GA>, <WO>, <NI>, <FIELD>)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = input_ids[:, 1:].clone()
        excluded = (
            (shift_targets == PAD_ID)
            | (shift_targets == GA_ID)
            | (shift_targets == WO_ID)
            | (shift_targets == NI_ID)
            | (shift_targets == FIELD_ID)
        )
        shift_targets[excluded] = IGNORE_INDEX

        loss_lm = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_targets.view(-1),
            ignore_index=IGNORE_INDEX,
        )

        # 2. Subspace Orthogonality Regularization
        if self.use_ortho_reg and self.lambda_ortho > 0.0:
            flat = hidden_states.reshape(-1, hidden_states.size(-1))
            if flat.size(0) > 2048:
                idx = torch.randperm(flat.size(0), device=flat.device)[:2048]
                flat = flat[idx]

            h_f, h_s, h_m = torch.split(
                flat.float(), (self.d_fact, self.d_social, self.d_modality), dim=-1
            )
            h_f = F.normalize(h_f, p=2, dim=0, eps=1e-8)
            h_s = F.normalize(h_s, p=2, dim=0, eps=1e-8)
            h_m = F.normalize(h_m, p=2, dim=0, eps=1e-8)

            loss_ortho = (
                (h_f.T @ h_s).pow(2).mean()
                + (h_f.T @ h_m).pow(2).mean()
                + (h_s.T @ h_m).pow(2).mean()
            )
        else:
            loss_ortho = logits.new_zeros((), dtype=torch.float32)

        # 3. Sparse Multi-Role Pointer <GA>/<WO>/<NI> Restoration Loss (zero Python loops)
        loss_arg = logits.new_zeros((), dtype=torch.float32)
        if (
            arg_targets is not None
            and arg_logits is not None
            and arg_positions is not None
            and arg_positions.numel() > 0
        ):
            b_idx = arg_positions[:, 0]
            t_idx = arg_positions[:, 1]
            gathered_targets = arg_targets[b_idx, t_idx]  # (N_fields, 3)
            valid_mask = gathered_targets != IGNORE_INDEX  # (N_fields, 3)
            if valid_mask.any():
                loss_arg = F.cross_entropy(
                    arg_logits[valid_mask].float(),
                    gathered_targets[valid_mask],
                )

        if current_step is not None:
            eff_ortho, eff_arg = compute_loss_weights(
                self.lambda_ortho,
                self.lambda_arg,
                current_step,
                total_steps=self.total_steps,
                ortho_warmup_steps=self.ortho_warmup_steps,
                ortho_late_boost=self.ortho_late_boost,
                arg_drop_loss_weight=self.arg_drop_loss_weight,
                late_start_ratio=self.late_start_ratio,
            )
        else:
            eff_ortho = self.lambda_ortho
            eff_arg = self.lambda_arg * self.arg_drop_loss_weight

        total_loss = loss_lm + eff_ortho * loss_ortho + eff_arg * loss_arg
        return {
            "loss": total_loss,
            "loss_lm": loss_lm.detach(),
            "loss_ntp": loss_lm.detach(),
            "loss_ortho": loss_ortho.detach(),
            "loss_arg": loss_arg.detach(),
        }
