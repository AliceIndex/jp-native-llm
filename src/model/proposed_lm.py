"""Proposed Japanese-Native Transformer LM with 3-subspace partitioning."""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.constants import BOS_ID, EOS_ID, FIELD_ID, GA_ID, IGNORE_INDEX, NI_ID, PAD_ID, ROLE_CONTENT, UNK_ID, WO_ID
from src.contracts import ModelInputBatch, ModelOutput
from src.model.attention import JapanesePartitionedAttention, build_partitioned_masks
from src.model.layers import CrossSubspaceInteractionGate, RMSNorm, SwiGLUFFN

FIRST_PERSON_SURFACE_TOKENS: Tuple[str, ...] = ("私", "わたし", "僕", "俺")
MAX_FIRST_PERSON_IDS: int = len(FIRST_PERSON_SURFACE_TOKENS)


def extract_first_person_token_ids(token_to_id: Dict[str, int]) -> Tuple[int, ...]:
    """Extract existing vocabulary IDs for Japanese first-person pronouns in priority order."""
    ids = [int(token_to_id[surf]) for surf in FIRST_PERSON_SURFACE_TOKENS if surf in token_to_id]
    return tuple(ids)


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
    lambda_arg: float = 0.15
    use_ortho_reg: bool = True
    use_asymmetric_rope: bool = True
    use_pointer_copy: bool = True
    rope_mode: Optional[str] = None
    gradient_checkpointing: bool = False
    first_person_token_ids: Optional[Tuple[int, ...]] = None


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
        first_person_token_ids: Optional[Sequence[int]] = None,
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
            first_person_token_ids = config.first_person_token_ids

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
        self.arg_query_weight = nn.Parameter(torch.empty(3, 2 * self.d_social, self.d_social))
        self.arg_key_proj = nn.Linear(self.d_social, self.d_social, bias=False)
        self.arg_predictor = nn.Linear(self.d_social, vocab_size, bias=False)
        self.pointer_scale = nn.Parameter(torch.full((3,), 8.0))
        self.base_arg_gate = nn.Parameter(torch.full((3,), -1.0))
        self.first_person_gate = nn.Linear(self.d_social, 1, bias=True)
        self.first_person_scale = nn.Parameter(torch.tensor(1.5))
        self.register_buffer(
            "first_person_ids",
            torch.full((MAX_FIRST_PERSON_IDS,), -1, dtype=torch.int64),
        )
        self.set_first_person_token_ids(first_person_token_ids)
        self.apply(self._init_weights)
        nn.init.normal_(self.arg_query_weight, mean=0.0, std=0.02)
        nn.init.constant_(self.first_person_gate.bias, -1.0)
        for layer in self.layers:
            nn.init.zeros_(layer.interaction_gate.up_proj.weight)
        if not self.use_pointer_copy:
            for param in (
                self.arg_query_weight,
                self.arg_key_proj.weight,
                self.arg_predictor.weight,
                self.pointer_scale,
                self.base_arg_gate,
                self.first_person_gate.weight,
                self.first_person_gate.bias,
                self.first_person_scale,
            ):
                param.requires_grad_(False)

    def set_first_person_token_ids(self, token_ids: Optional[Sequence[int]]) -> None:
        """Register up to MAX_FIRST_PERSON_IDS vocabulary IDs for <GA> first-person fallback."""
        self.first_person_ids.fill_(-1)
        if not token_ids:
            return
        for idx, tid in enumerate(token_ids[:MAX_FIRST_PERSON_IDS]):
            self.first_person_ids[idx] = int(tid)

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
        arg_logits, arg_positions = self._compute_arg_logits(hidden_states, logits, batch)
        return ModelOutput(
            logits=logits,
            hidden_states=hidden_states,
            arg_logits=arg_logits,
            arg_positions=arg_positions,
            attn_weights=last_attn_weights,
        )

    def _compute_arg_logits(
        self,
        hidden_states: torch.Tensor,
        logits: torch.Tensor,
        batch: ModelInputBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute sparse V_social Multi-Role Pointer logits (N_fields, 3, vocab_size) for <GA>/<WO>/<NI>."""
        _, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        if batch.arg_targets is not None:
            field_mask = (batch.input_ids == FIELD_ID) & (batch.arg_targets != IGNORE_INDEX).any(
                dim=-1
            )
        else:
            field_mask = batch.input_ids == FIELD_ID

        arg_positions = field_mask.nonzero(as_tuple=False)  # (N_fields, 2)
        if arg_positions.size(0) == 0:
            return logits.new_empty((0, 3, self.vocab_size)), arg_positions

        b_idx = arg_positions[:, 0]
        t_idx = arg_positions[:, 1]

        if not self.use_pointer_copy:
            ablation_logits = logits[b_idx, t_idx].unsqueeze(1).expand(-1, 3, -1).contiguous()
            return ablation_logits, arg_positions

        h_social = hidden_states[..., self.d_fact : self.d_fact + self.d_social]
        h_field = h_social[b_idx, t_idx]  # (N, d_social)
        ctx_ids = batch.input_ids[b_idx]  # (N, L)
        ctx_roles = batch.role_ids[b_idx]  # (N, L)
        ctx_clauses = batch.clause_span_ids[b_idx]  # (N, L)
        ctx_h_social = h_social[b_idx]  # (N, L, d_social)

        field_clause = batch.clause_span_ids[b_idx, t_idx].unsqueeze(1)  # (N, 1)
        pos_range = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)  # (1, L)
        strict_causal = pos_range < t_idx.unsqueeze(1)  # (N, L)
        same_clause = (ctx_clauses == field_clause) & strict_causal  # (N, L)

        slot_ids = torch.tensor((GA_ID, WO_ID, NI_ID), device=device, dtype=ctx_ids.dtype)
        slot_match = (ctx_ids.unsqueeze(1) == slot_ids.view(1, 3, 1)) & same_clause.unsqueeze(
            1
        )  # (N, 3, L)
        slot_w = slot_match.to(h_social.dtype)
        slot_w = slot_w / slot_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_slot = torch.bmm(slot_w, ctx_h_social)  # (N, 3, d_social)

        query_in = torch.cat([h_field.unsqueeze(1).expand(-1, 3, -1), h_slot], dim=-1)
        arg_queries = torch.einsum(
            "nrd,rdk->nrk", query_in, self.arg_query_weight.to(query_in.dtype)
        )  # (N, 3, d_social)
        base_arg_logits = self.arg_predictor(arg_queries)  # (N, 3, vocab_size)

        ctx_keys = self.arg_key_proj(ctx_h_social)  # (N, L, d_social)
        ptr_scores = torch.bmm(arg_queries, ctx_keys.transpose(1, 2)) / math.sqrt(
            max(self.d_social, 1)
        )  # (N, 3, L)

        # Restrict pointer candidates strictly to preceding content words (exclude particles/punct/special)
        is_content_key = (ctx_roles & ROLE_CONTENT) != 0
        not_special = (
            (ctx_ids != PAD_ID)
            & (ctx_ids != BOS_ID)
            & (ctx_ids != EOS_ID)
            & (ctx_ids != GA_ID)
            & (ctx_ids != WO_ID)
            & (ctx_ids != NI_ID)
            & (ctx_ids != FIELD_ID)
            & (ctx_ids != UNK_ID)
        )
        valid_key = is_content_key & not_special  # (N, L)
        ptr_mask = (strict_causal & valid_key).unsqueeze(1).expand(-1, 3, -1)  # (N, 3, L)
        has_valid_key = ptr_mask.any(dim=-1, keepdim=True)  # (N, 3, 1)

        safe_scores = ptr_scores.float().masked_fill(~ptr_mask, -1e4)
        ptr_probs = (
            F.softmax(safe_scores, dim=-1)
            * ptr_mask.to(torch.float32)
            * has_valid_key.to(torch.float32)
        )  # (N, 3, L)

        key_ids = ctx_ids.unsqueeze(1).expand(-1, 3, -1)  # (N, 3, L)
        vocab_ptr_probs = torch.zeros(
            (arg_positions.size(0), 3, self.vocab_size),
            device=device,
            dtype=torch.float32,
        )
        vocab_ptr_probs.scatter_add_(2, key_ids, ptr_probs)

        eps = 1e-4
        neg_log_eps = -math.log(eps)
        norm_log_ptr = (torch.log(vocab_ptr_probs + eps) - math.log(eps)) / neg_log_eps
        pointer_logits = self.pointer_scale.view(1, 3, 1).float() * norm_log_ptr

        base_alpha = 0.10 * torch.sigmoid(self.base_arg_gate).view(1, 3, 1).float()
        eff_alpha = torch.where(has_valid_key, base_alpha, torch.ones_like(base_alpha))
        arg_logits_f32 = pointer_logits + eff_alpha * base_arg_logits.float()

        # <GA>-only (channel 0) first-person fallback gate ("私" / "わたし" / "僕" / "俺")
        fp_gate_prob = torch.sigmoid(self.first_person_gate(h_field.float()))  # (N, 1)
        fp_boost = self.first_person_scale.float() * fp_gate_prob  # (N, 1)
        fp_valid = (self.first_person_ids >= 0) & (self.first_person_ids < self.vocab_size)
        fp_weights = torch.tensor((1.0, 0.5, 0.5, 0.5), device=device, dtype=torch.float32)
        fp_add = fp_boost * (fp_valid.float() * fp_weights).unsqueeze(0)  # (N, 4)
        safe_fp_ids = self.first_person_ids.clamp(min=0, max=self.vocab_size - 1)
        ga_logits = arg_logits_f32[:, 0, :].scatter_add(
            1, safe_fp_ids.unsqueeze(0).expand(arg_positions.size(0), -1), fp_add
        )
        arg_logits_f32 = torch.cat([ga_logits.unsqueeze(1), arg_logits_f32[:, 1:, :]], dim=1)
        arg_logits = arg_logits_f32.to(logits.dtype)
        return arg_logits, arg_positions
