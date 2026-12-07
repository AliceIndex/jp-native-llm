"""Standard Pre-Norm Llama-style baseline language model for controlled comparison."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import PAD_ID
from src.model.layers import RMSNorm, SwiGLUFFN
from src.model.rope import StandardRoPE


class BaselineCausalAttention(nn.Module):
    """Standard multi-head causal self-attention with StandardRoPE."""

    def __init__(self, hidden_size: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rope = StandardRoPE(head_dim=self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(out)


class BaselineLlamaBlock(nn.Module):
    """Standard Pre-Norm Llama transformer block."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 12,
        ffn_size: int = 2048,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size)
        self.attn = BaselineCausalAttention(hidden_size=hidden_size, num_heads=num_heads)
        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = SwiGLUFFN(hidden_size=hidden_size, ffn_size=ffn_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class BaselineLlamaLM(nn.Module):
    """Standard Llama-style language model baseline."""

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 768,
        num_layers: int = 16,
        num_heads: int = 12,
        ffn_size: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.token_embed = nn.Embedding(vocab_size, hidden_size, padding_idx=PAD_ID)
        self.layers = nn.ModuleList(
            [
                BaselineLlamaBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    ffn_size=ffn_size,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward_with_hidden(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        hidden_states = self.final_norm(x)
        logits = self.lm_head(hidden_states)
        return logits, hidden_states

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(input_ids)
        return logits
