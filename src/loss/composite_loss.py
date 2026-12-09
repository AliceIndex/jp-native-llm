"""Composite loss for ProposedJapaneseLM: NTP + subspace orthogonality + <SUBJ> restoration."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import FIELD_ID, IGNORE_INDEX, PAD_ID, SUBJ_ID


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
    base_subj: float,
    step: int,
    total_steps: int = 0,
    ortho_warmup_steps: int = 0,
    ortho_late_boost: float = 1.0,
    subj_drop_loss_weight: float = 1.0,
    late_start_ratio: float = 0.5,
) -> Tuple[float, float]:
    """Compute effective (lambda_ortho, lambda_subj) with warmup and late-phase ortho boost."""
    eff_ortho = compute_ortho_lambda(base_ortho, step, ortho_warmup_steps)
    eff_subj = float(base_subj) * float(subj_drop_loss_weight)
    if ortho_late_boost > 1.0 and total_steps > 0:
        start_step = int(round(total_steps * late_start_ratio))
        if step > start_step:
            progress = min(1.0, float(step - start_step) / float(max(1, total_steps - start_step)))
            eff_ortho *= 1.0 + (float(ortho_late_boost) - 1.0) * progress
    return eff_ortho, eff_subj


class JapaneseCompositeLoss(nn.Module):
    """Combined training objective preventing subspace collapse and learning zero-pronoun subjects."""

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
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.lambda_ortho = lambda_ortho
        self.lambda_subj = lambda_subj
        self.use_ortho_reg = use_ortho_reg
        self.ortho_warmup_steps = ortho_warmup_steps
        self.total_steps = total_steps
        self.ortho_late_boost = ortho_late_boost
        self.subj_drop_loss_weight = subj_drop_loss_weight
        self.late_start_ratio = late_start_ratio

        self.d_fact = int(round(hidden_size * fact_ratio))
        self.d_social = int(round(hidden_size * social_ratio))
        self.d_modality = hidden_size - self.d_fact - self.d_social
        if self.d_fact <= 0 or self.d_social <= 0 or self.d_modality <= 0:
            raise ValueError(
                f"All subspace dimensions must be positive, got "
                f"({self.d_fact}, {self.d_social}, {self.d_modality}) for hidden_size={hidden_size}"
            )

        self.subj_predictor = nn.Linear(self.d_fact + self.d_social, vocab_size, bias=False)

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        subj_target_ids: Optional[torch.Tensor] = None,
        subj_logits: Optional[torch.Tensor] = None,
        current_step: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Next-Token Prediction (excluding PAD, <SUBJ>, <FIELD>)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = input_ids[:, 1:].clone()
        excluded = (
            (shift_targets == PAD_ID)
            | (shift_targets == SUBJ_ID)
            | (shift_targets == FIELD_ID)
        )
        shift_targets[excluded] = IGNORE_INDEX

        loss_ntp = F.cross_entropy(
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

        # 3. <FIELD> / <SUBJ> Transparent Subject Restoration Loss
        loss_subj = logits.new_zeros((), dtype=torch.float32)
        if subj_target_ids is not None:
            subj_mask = ((input_ids == FIELD_ID) | (input_ids == SUBJ_ID)) & (
                subj_target_ids != IGNORE_INDEX
            )
            if subj_mask.any():
                if subj_logits is not None:
                    masked_subj_logits = subj_logits[subj_mask]
                else:
                    subj_hidden = hidden_states[subj_mask][:, : self.d_fact + self.d_social].float()
                    masked_subj_logits = self.subj_predictor(
                        subj_hidden.to(self.subj_predictor.weight.dtype)
                    )
                loss_subj = F.cross_entropy(masked_subj_logits.float(), subj_target_ids[subj_mask])

        if current_step is not None:
            eff_ortho, eff_subj = compute_loss_weights(
                self.lambda_ortho,
                self.lambda_subj,
                current_step,
                total_steps=self.total_steps,
                ortho_warmup_steps=self.ortho_warmup_steps,
                ortho_late_boost=self.ortho_late_boost,
                subj_drop_loss_weight=self.subj_drop_loss_weight,
                late_start_ratio=self.late_start_ratio,
            )
        else:
            eff_ortho = self.lambda_ortho
            eff_subj = self.lambda_subj * self.subj_drop_loss_weight
        total_loss = loss_ntp + eff_ortho * loss_ortho + eff_subj * loss_subj
        return {
            "loss": total_loss,
            "loss_ntp": loss_ntp.detach(),
            "loss_ortho": loss_ortho.detach(),
            "loss_subj": loss_subj.detach(),
        }
