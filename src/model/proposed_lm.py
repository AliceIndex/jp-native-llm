"""Proposed Japanese-Native Transformer LM with 3-subspace partitioning."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.constants import PAD_ID
from src.contracts import ModelInputBatch, ModelOutput
from src.model.attention import JapanesePartitionedAttention, build_partitioned_masks
from src.model.layers import CrossSubspaceInteractionGate, RMSNorm, SwiGLUFFN


class ProposedJapaneseBlock(nn.Module):
    """Transformer block with partitioned RMSNorm, partitioned attention, interaction gate, and SwiGLU."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 12,
        ffn_size: int = 2048,
        fact_ratio: float = 0.5,
        social_ratio: float = 0.25,
        modality_ratio: float = 0.25,
        theta_fact: float = 1_000_000.0,
        theta_social: float = 50_000.0,
        bottleneck_dim: int = 128,
    ) -> None:
        super().__init__()
        self.attn = JapanesePartitionedAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            fact_ratio=fact_ratio,
            social_ratio=social_ratio,
            modality_ratio=modality_ratio,
            theta_fact=theta_fact,
            theta_social=theta_social,
        )
        self.d_fact = self.attn.d_fact
        self.d_social = self.attn.d_social
        self.d_modality = self.attn.d_modality

        self.norm_fact = RMSNorm(self.d_fact)
        self.norm_social = RMSNorm(self.d_social)
        self.norm_modality = RMSNorm(self.d_modality)

        self.interaction_gate = CrossSubspaceInteractionGate(
            hidden_size=hidden_size,
            bottleneck_dim=min(bottleneck_dim, hidden_size),
        )
        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = SwiGLUFFN(hidden_size=hidden_size, ffn_size=ffn_size)

    def _partitioned_norm(self, x: torch.Tensor) -> torch.Tensor:
        x_f, x_s, x_m = torch.split(x, (self.d_fact, self.d_social, self.d_modality), dim=-1)
        return torch.cat(
            (self.norm_fact(x_f), self.norm_social(x_s), self.norm_modality(x_m)),
            dim=-1,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_pos_ids: torch.Tensor,
        clause_span_ids: torch.Tensor,
        fact_mask: torch.Tensor,
        social_mask: torch.Tensor,
        modality_mask: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        attn_out, attn_weights = self.attn(
            self._partitioned_norm(x),
            token_pos_ids=token_pos_ids,
            clause_span_ids=clause_span_ids,
            fact_mask=fact_mask,
            social_mask=social_mask,
            modality_mask=modality_mask,
            return_attn_weights=return_attn_weights,
        )
        x = x + attn_out
        x = self.interaction_gate(x)
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn_weights


class ProposedJapaneseLM(nn.Module):
    """Proposed 3-subspace partitioned Japanese Language Model."""

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 768,
        num_layers: int = 16,
        num_heads: int = 12,
        ffn_size: int = 2048,
        fact_ratio: float = 0.5,
        social_ratio: float = 0.25,
        modality_ratio: float = 0.25,
        theta_fact: float = 1_000_000.0,
        theta_social: float = 50_000.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.token_embed = nn.Embedding(vocab_size, hidden_size, padding_idx=PAD_ID)
        self.role_embed = nn.Embedding(256, hidden_size)

        self.layers = nn.ModuleList(
            [
                ProposedJapaneseBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    ffn_size=ffn_size,
                    fact_ratio=fact_ratio,
                    social_ratio=social_ratio,
                    modality_ratio=modality_ratio,
                    theta_fact=theta_fact,
                    theta_social=theta_social,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)
        for layer in self.layers:
            nn.init.zeros_(layer.interaction_gate.up_proj.weight)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        batch: ModelInputBatch,
        return_attn_weights: bool = False,
    ) -> ModelOutput:
        bsz, seq_len = batch.input_ids.shape
        device = batch.input_ids.device

        x = self.token_embed(batch.input_ids) + 0.1 * self.role_embed(batch.role_ids.long())
        fact_mask, social_mask, modality_mask = build_partitioned_masks(
            batch.role_ids,
            batch.clause_span_ids,
            dtype=x.dtype,
        )
        token_pos_ids = (
            torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        )

        last_attn_weights: Optional[Dict[str, torch.Tensor]] = None
        for layer in self.layers:
            x, attn_weights = layer(
                x,
                token_pos_ids=token_pos_ids,
                clause_span_ids=batch.clause_span_ids,
                fact_mask=fact_mask,
                social_mask=social_mask,
                modality_mask=modality_mask,
                return_attn_weights=return_attn_weights,
            )
            if return_attn_weights:
                last_attn_weights = attn_weights

        hidden_states = self.final_norm(x)
        logits = self.lm_head(hidden_states)
        return ModelOutput(
            logits=logits,
            hidden_states=hidden_states,
            attn_weights=last_attn_weights,
        )
