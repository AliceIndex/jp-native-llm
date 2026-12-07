"""Composite loss for ProposedJapaneseLM: NTP + subspace orthogonality + <SUBJ> restoration."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import FIELD_ID, IGNORE_INDEX, PAD_ID, SUBJ_ID


class JapaneseCompositeLoss(nn.Module):
    """Combined training objective preventing subspace collapse and learning zero-pronoun subjects."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 768,
        lambda_ortho: float = 0.05,
        lambda_subj: float = 0.15,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.lambda_ortho = lambda_ortho
        self.lambda_subj = lambda_subj

        self.d_fact = hidden_size // 2
        self.d_social = hidden_size // 4
        self.d_modality = hidden_size - self.d_fact - self.d_social

        self.subj_predictor = nn.Linear(self.d_fact + self.d_social, vocab_size, bias=False)

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        subj_target_ids: Optional[torch.Tensor] = None,
        subj_logits: Optional[torch.Tensor] = None,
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

        total_loss = loss_ntp + self.lambda_ortho * loss_ortho + self.lambda_subj * loss_subj
        return {
            "loss": total_loss,
            "loss_ntp": loss_ntp.detach(),
            "loss_ortho": loss_ortho.detach(),
            "loss_subj": loss_subj.detach(),
        }
