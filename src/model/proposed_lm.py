"""Proposed Japanese-Native Transformer LM with 3-subspace partitioning."""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.constants import BOS_ID, EOS_ID, FIELD_ID, PAD_ID, SUBJ_ID
from src.contracts import ModelInputBatch, ModelOutput
from src.model.attention import JapanesePartitionedAttention, build_partitioned_masks
from src.model.layers import CrossSubspaceInteractionGate, RMSNorm, SwiGLUFFN


@dataclass
class ProposedModelConfig:
    """Configuration for ProposedJapaneseLM and ablation study flags."""

    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 16
    num_heads: int = 12
    ffn_size: int = 2048
    max_seq_len: int = 512
    fact_ratio: float = 0.5
    social_ratio: float = 0.25
    modality_ratio: float = 0.25
    theta_fact: float = 1_000_000.0
    theta_social: float = 50_000.0
    lambda_ortho: float = 0.05
    lambda_subj: float = 0.15
    use_ortho_reg: bool = True
    use_asymmetric_rope: bool = True
    use_pointer_copy: bool = True
    rope_mode: Optional[str] = None
    gradient_checkpointing: bool = False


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
        use_asymmetric_rope: bool = True,
        rope_mode: Optional[str] = None,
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
            use_asymmetric_rope=use_asymmetric_rope,
            rope_mode=rope_mode,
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
        use_ortho_reg: bool = True,
        use_asymmetric_rope: bool = True,
        use_pointer_copy: bool = True,
        rope_mode: Optional[str] = None,
        gradient_checkpointing: bool = False,
        config: Optional[ProposedModelConfig] = None,
    ) -> None:
        super().__init__()
        if config is not None:
            vocab_size = config.vocab_size
            hidden_size = config.hidden_size
            num_layers = config.num_layers
            num_heads = config.num_heads
            ffn_size = config.ffn_size
            fact_ratio = config.fact_ratio
            social_ratio = config.social_ratio
            modality_ratio = config.modality_ratio
            theta_fact = config.theta_fact
            theta_social = config.theta_social
            use_ortho_reg = config.use_ortho_reg
            use_asymmetric_rope = config.use_asymmetric_rope
            use_pointer_copy = config.use_pointer_copy
            rope_mode = config.rope_mode
            gradient_checkpointing = config.gradient_checkpointing

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.use_ortho_reg = use_ortho_reg
        self.use_asymmetric_rope = use_asymmetric_rope
        self.use_pointer_copy = use_pointer_copy
        self.rope_mode = rope_mode
        self.gradient_checkpointing = gradient_checkpointing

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
                    use_asymmetric_rope=use_asymmetric_rope,
                    rope_mode=rope_mode,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        if len(self.layers) > 0:
            self.d_fact = self.layers[0].attn.d_fact
            self.d_social = self.layers[0].attn.d_social
            self.d_modality = self.layers[0].attn.d_modality
        else:
            self.d_fact = int(round(hidden_size * fact_ratio))
            self.d_social = int(round(hidden_size * social_ratio))
            self.d_modality = hidden_size - self.d_fact - self.d_social
        self.subj_query_proj = nn.Linear(2 * self.d_social, self.d_social, bias=False)
        self.subj_key_proj = nn.Linear(self.d_social, self.d_social, bias=False)
        self.subj_predictor = nn.Linear(self.d_social, vocab_size, bias=False)
        self.pointer_scale = nn.Parameter(torch.tensor(1.0))
        self.apply(self._init_weights)
        for layer in self.layers:
            nn.init.zeros_(layer.interaction_gate.up_proj.weight)
        if not self.use_pointer_copy:
            for param in (
                self.subj_query_proj.weight,
                self.subj_key_proj.weight,
                self.subj_predictor.weight,
                self.pointer_scale,
            ):
                param.requires_grad_(False)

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
        use_ckpt = self.gradient_checkpointing and self.training and not return_attn_weights
        for layer in self.layers:
            if use_ckpt:
                def _layer_fn(
                    h: torch.Tensor,
                    _layer: ProposedJapaneseBlock = layer,
                ) -> torch.Tensor:
                    out_h, _ = _layer(
                        h,
                        token_pos_ids=token_pos_ids,
                        clause_span_ids=batch.clause_span_ids,
                        fact_mask=fact_mask,
                        social_mask=social_mask,
                        modality_mask=modality_mask,
                        return_attn_weights=False,
                    )
                    return out_h

                x = checkpoint(_layer_fn, x, use_reentrant=False)
            else:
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
        if self.use_pointer_copy:
            subj_logits = self._compute_subj_logits(hidden_states, batch)
        else:
            subj_logits = logits
        return ModelOutput(
            logits=logits,
            hidden_states=hidden_states,
            subj_logits=subj_logits,
            attn_weights=last_attn_weights,
        )

    def _compute_subj_logits(
        self,
        hidden_states: torch.Tensor,
        batch: ModelInputBatch,
    ) -> torch.Tensor:
        """Compute V_social-only <FIELD>-><SUBJ> query logits with in-context pointer copy."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        h_social = hidden_states[..., self.d_fact : self.d_fact + self.d_social]

        subj_mask = batch.input_ids == SUBJ_ID
        causal_tril = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
        ).unsqueeze(0)
        same_clause = (
            batch.clause_span_ids.unsqueeze(2) == batch.clause_span_ids.unsqueeze(1)
        )
        clause_subj = same_clause & subj_mask.unsqueeze(1) & causal_tril
        weights = clause_subj.to(h_social.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
        same_clause_subj_h = torch.bmm(weights, h_social)

        subj_query = self.subj_query_proj(torch.cat([h_social, same_clause_subj_h], dim=-1))
        base_subj_logits = self.subj_predictor(subj_query)

        subj_keys = self.subj_key_proj(h_social)
        ptr_scores = torch.matmul(subj_query, subj_keys.transpose(-2, -1)) / math.sqrt(
            max(self.d_social, 1)
        )
        strict_causal = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=-1
        ).unsqueeze(0)
        valid_key = (
            (batch.input_ids != PAD_ID)
            & (batch.input_ids != BOS_ID)
            & (batch.input_ids != EOS_ID)
            & (batch.input_ids != SUBJ_ID)
            & (batch.input_ids != FIELD_ID)
        ).unsqueeze(1)
        ptr_mask = strict_causal & valid_key
        has_valid_key = ptr_mask.any(dim=-1, keepdim=True)

        safe_scores = ptr_scores.float().masked_fill(~ptr_mask, -1e4)
        ptr_probs = F.softmax(safe_scores, dim=-1) * ptr_mask.to(torch.float32)
        ptr_probs = ptr_probs * has_valid_key.to(torch.float32)

        key_ids = batch.input_ids.unsqueeze(1).expand(bsz, seq_len, seq_len)
        subj_logits = base_subj_logits.clone()
        subj_logits.scatter_add_(
            2, key_ids, (self.pointer_scale * ptr_probs).to(subj_logits.dtype)
        )
        return subj_logits
