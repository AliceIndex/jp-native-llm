"""Common neural network layers: RMSNorm, SwiGLUFFN, and CrossSubspaceInteractionGate."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with float32 internal precision."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network without biases."""

    def __init__(self, hidden_size: int, ffn_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, ffn_size, bias=False)
        self.w3 = nn.Linear(hidden_size, ffn_size, bias=False)
        self.w2 = nn.Linear(ffn_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CrossSubspaceInteractionGate(nn.Module):
    """Lightweight bottleneck gate for gentle cross-subspace interaction."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 128,
        scale: float = 0.2,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.down_proj = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.up_proj = nn.Linear(bottleneck_dim, hidden_size, bias=False)
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        summary = F.silu(self.down_proj(x))
        gate = torch.sigmoid(self.up_proj(summary))
        return x * (1.0 + self.scale * (gate - 0.5))
