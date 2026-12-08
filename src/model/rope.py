"""Rotary Position Embeddings: StandardRoPE and AsymmetricJapaneseRoPE."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # positions: (B, L) or (1, L), inv_freq: (head_dim // 2,)
    freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)  # (B, L, head_dim)
    cos = emb.cos().unsqueeze(1).to(dtype=q.dtype)  # (B, 1, L, head_dim)
    sin = emb.sin().unsqueeze(1).to(dtype=q.dtype)  # (B, 1, L, head_dim)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class StandardRoPE(nn.Module):
    """Standard Rotary Position Embedding using sequential token positions."""

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions is None:
            seq_len = q.shape[2]
            positions = torch.arange(seq_len, device=q.device, dtype=torch.long).unsqueeze(0)
        return _apply_rope(q, k, positions, self.inv_freq)


class AsymmetricJapaneseRoPE(nn.Module):
    """Asymmetric 3-subspace RoPE: clause-based V_fact, token-based V_social, NoPE V_modality."""

    def __init__(
        self,
        head_dim: int,
        theta_fact: float = 1_000_000.0,
        theta_social: float = 50_000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.register_buffer("inv_freq_fact", 1.0 / (theta_fact ** dim_indices), persistent=False)
        self.register_buffer("inv_freq_social", 1.0 / (theta_social ** dim_indices), persistent=False)

    def forward(
        self,
        q_f: torch.Tensor,
        k_f: torch.Tensor,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        token_pos_ids: torch.Tensor,
        clause_span_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_f, k_f = _apply_rope(q_f, k_f, clause_span_ids, self.inv_freq_fact)
        q_s, k_s = _apply_rope(q_s, k_s, token_pos_ids, self.inv_freq_social)
        # V_modality uses NoPE (no positional rotation)
        return q_f, k_f, q_s, k_s, q_m, k_m


class HybridAsymmetricRoPE(nn.Module):
    """Hybrid 3-subspace RoPE: StandardRoPE on V_fact (token_pos, theta=10k), Asymmetric on V_social/NoPE on V_modality."""

    def __init__(
        self,
        head_dim: int,
        theta_fact_sym: float = 10_000.0,
        theta_social: float = 50_000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.register_buffer("inv_freq_fact", 1.0 / (theta_fact_sym ** dim_indices), persistent=False)
        self.register_buffer("inv_freq_social", 1.0 / (theta_social ** dim_indices), persistent=False)

    def forward(
        self,
        q_f: torch.Tensor,
        k_f: torch.Tensor,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        token_pos_ids: torch.Tensor,
        clause_span_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del clause_span_ids  # V_fact uses token-level standard RoPE for lexical PPL
        q_f, k_f = _apply_rope(q_f, k_f, token_pos_ids, self.inv_freq_fact)
        q_s, k_s = _apply_rope(q_s, k_s, token_pos_ids, self.inv_freq_social)
        return q_f, k_f, q_s, k_s, q_m, k_m
