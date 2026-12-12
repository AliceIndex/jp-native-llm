"""3-subspace partitioned attention masks and JapanesePartitionedAttention."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import (
    ROLE_ARG_SLOT,
    ROLE_BOUNDARY,
    ROLE_CONTENT,
    ROLE_FUNCTION,
    ROLE_HONORIFIC,
    ROLE_TOPIC,
    SUBSPACE_FACT,
    SUBSPACE_MODALITY,
    SUBSPACE_SOCIAL,
)
from src.model.rope import AsymmetricJapaneseRoPE, HybridAsymmetricRoPE, StandardRoPE


def build_partitioned_masks(
    role_ids: torch.Tensor,
    clause_span_ids: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build additive attention bias masks (B, 1, L, L) for V_fact, V_social, and V_modality.
    Allowed positions have 0.0; blocked positions have torch.finfo(dtype).min.
    """
    _, seq_len = role_ids.shape
    device = role_ids.device

    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)

    # 1. V_fact: causal & key is (ROLE_CONTENT | ROLE_BOUNDARY), plus diagonal
    fact_key = (role_ids & (ROLE_CONTENT | ROLE_BOUNDARY)) != 0
    fact_allow = (causal & fact_key.unsqueeze(1)) | diag

    # 2. V_social: causal & (same-clause rich roles | cross-clause ARG_SLOT/TOPIC/BOUNDARY), plus diagonal
    same_clause = clause_span_ids.unsqueeze(2) == clause_span_ids.unsqueeze(1)
    social_same_key = (
        role_ids & (ROLE_ARG_SLOT | ROLE_TOPIC | ROLE_HONORIFIC | ROLE_FUNCTION | ROLE_BOUNDARY)
    ) != 0
    social_cross_key = (role_ids & (ROLE_ARG_SLOT | ROLE_TOPIC | ROLE_BOUNDARY)) != 0
    social_key_allow = (same_clause & social_same_key.unsqueeze(1)) | (
        (~same_clause) & social_cross_key.unsqueeze(1)
    )
    social_allow = (causal & social_key_allow) | diag

    # 3. V_modality: causal & key is (HONORIFIC | FUNCTION | CONTENT | BOUNDARY), plus diagonal
    modality_key = (
        role_ids & (ROLE_HONORIFIC | ROLE_FUNCTION | ROLE_CONTENT | ROLE_BOUNDARY)
    ) != 0
    modality_allow = (causal & modality_key.unsqueeze(1)) | diag

    neg_inf = torch.finfo(dtype).min

    def _to_additive_mask(allow: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(allow.shape, dtype=dtype, device=device)
        mask.masked_fill_(~allow, neg_inf)
        return mask.unsqueeze(1)

    return (
        _to_additive_mask(fact_allow),
        _to_additive_mask(social_allow),
        _to_additive_mask(modality_allow),
    )


class JapanesePartitionedAttention(nn.Module):
    """Multi-head attention partitioned into V_fact, V_social, and V_modality subspaces."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 12,
        fact_ratio: float = 0.5,
        social_ratio: float = 0.25,
        modality_ratio: float = 0.25,
        theta_fact: float = 1_000_000.0,
        theta_social: float = 50_000.0,
        use_asymmetric_rope: bool = True,
        rope_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.h_fact = int(round(num_heads * fact_ratio))
        self.h_social = int(round(num_heads * social_ratio))
        self.h_modality = num_heads - self.h_fact - self.h_social
        if self.h_fact <= 0 or self.h_social <= 0 or self.h_modality <= 0:
            raise ValueError(
                f"All subspaces must have >= 1 head, got ({self.h_fact}, {self.h_social}, {self.h_modality})"
            )

        self.d_fact = self.h_fact * self.head_dim
        self.d_social = self.h_social * self.head_dim
        self.d_modality = self.h_modality * self.head_dim

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        resolved_mode = rope_mode if rope_mode is not None else ("asymmetric" if use_asymmetric_rope else "symmetric")
        if resolved_mode not in ("asymmetric", "symmetric", "hybrid"):
            raise ValueError(f"rope_mode must be asymmetric/symmetric/hybrid, got {resolved_mode!r}")
        self.rope_mode = resolved_mode
        self.use_asymmetric_rope = resolved_mode != "symmetric"
        if resolved_mode == "asymmetric":
            self.rope: nn.Module = AsymmetricJapaneseRoPE(
                head_dim=self.head_dim,
                theta_fact=theta_fact,
                theta_social=theta_social,
            )
        elif resolved_mode == "hybrid":
            self.rope = HybridAsymmetricRoPE(
                head_dim=self.head_dim,
                theta_fact_sym=10_000.0,
                theta_social=theta_social,
            )
        else:
            self.rope = StandardRoPE(head_dim=self.head_dim, theta=10000.0)

        # Block-diagonal output projections preserve subspace orthogonality
        self.o_proj_fact = nn.Linear(self.d_fact, self.d_fact, bias=False)
        self.o_proj_social = nn.Linear(self.d_social, self.d_social, bias=False)
        self.o_proj_modality = nn.Linear(self.d_modality, self.d_modality, bias=False)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
        return_attn_weights: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not return_attn_weights:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            return out, None

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attn_mask
        weights = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        out = torch.matmul(weights, v)
        return out, weights.mean(dim=1)  # (B, L, L)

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
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        split_sizes = (self.h_fact, self.h_social, self.h_modality)
        if self.use_asymmetric_rope:
            q_f, q_s, q_m = torch.split(q, split_sizes, dim=1)
            k_f, k_s, k_m = torch.split(k, split_sizes, dim=1)
            q_f, k_f, q_s, k_s, q_m, k_m = self.rope(
                q_f, k_f, q_s, k_s, q_m, k_m, token_pos_ids, clause_span_ids
            )
        else:
            q, k = self.rope(q, k, token_pos_ids)
            q_f, q_s, q_m = torch.split(q, split_sizes, dim=1)
            k_f, k_s, k_m = torch.split(k, split_sizes, dim=1)
        v_f, v_s, v_m = torch.split(v, split_sizes, dim=1)

        out_f, w_f = self._attend(q_f, k_f, v_f, fact_mask, return_attn_weights)
        out_s, w_s = self._attend(q_s, k_s, v_s, social_mask, return_attn_weights)
        out_m, w_m = self._attend(q_m, k_m, v_m, modality_mask, return_attn_weights)

        out_f = self.o_proj_fact(out_f.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_fact))
        out_s = self.o_proj_social(
            out_s.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_social)
        )
        out_m = self.o_proj_modality(
            out_m.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_modality)
        )

        output = torch.cat((out_f, out_s, out_m), dim=-1)
        attn_weights: Optional[Dict[str, torch.Tensor]] = None
        if return_attn_weights:
            assert w_f is not None and w_s is not None and w_m is not None
            attn_weights = {
                SUBSPACE_FACT: w_f,
                SUBSPACE_SOCIAL: w_s,
                SUBSPACE_MODALITY: w_m,
            }
        return output, attn_weights
