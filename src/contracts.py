"""Data contracts (dataclasses) exchanged between tokenizer, model, loss, and evaluator."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from src.constants import SUBSPACE_NAMES


def _validate_tensor(
    tensor: torch.Tensor,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtypes: tuple[torch.dtype, ...],
    expected_device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.shape != expected_shape:
        raise ValueError(
            f"{name} shape mismatch: expected {expected_shape}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype not in expected_dtypes:
        expected_str = " or ".join(str(d) for d in expected_dtypes)
        raise ValueError(
            f"{name} dtype mismatch: expected {expected_str}, got {tensor.dtype}"
        )
    if tensor.device != expected_device:
        raise ValueError(
            f"{name} device mismatch: expected {expected_device}, got {tensor.device}"
        )


@dataclass
class ModelInputBatch:
    """
    IMEトークナイザが出力し、ProposedJapaneseLM が受け取る4テンソル契約。
    すべてのテンソルは同一の device 上に配置され、第1・第2次元は (B, L) で完全に一致すること。
    """

    input_ids: torch.Tensor        # shape: (B, L), dtype: torch.int64 (long)
    role_ids: torch.Tensor         # shape: (B, L), dtype: torch.uint8
    phrase_span_ids: torch.Tensor  # shape: (B, L), dtype: torch.int32
    clause_span_ids: torch.Tensor  # shape: (B, L), dtype: torch.int32
    raw_char_counts: List[int]     # 長さ B のリスト（BPC計算用の元テキスト文字数）
    tokens_str: Optional[List[List[str]]] = None  # デバッグ・アテンション可視化用の表層文字列
    arg_targets: Optional[torch.Tensor] = None    # shape: (B, L, 3), dtype: torch.int64, <GA>/<WO>/<NI> 復元教師ラベル

    def __post_init__(self) -> None:
        if not isinstance(self.input_ids, torch.Tensor):
            raise TypeError(
                f"input_ids must be a torch.Tensor, got {type(self.input_ids).__name__}"
            )
        if self.input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be 2D (B, L), got {self.input_ids.ndim}D with shape {tuple(self.input_ids.shape)}"
            )

        batch_size, seq_len = self.input_ids.shape
        device = self.input_ids.device

        _validate_tensor(self.input_ids, "input_ids", (batch_size, seq_len), (torch.int64,), device)
        _validate_tensor(self.role_ids, "role_ids", (batch_size, seq_len), (torch.uint8,), device)
        _validate_tensor(
            self.phrase_span_ids, "phrase_span_ids", (batch_size, seq_len), (torch.int32,), device
        )
        _validate_tensor(
            self.clause_span_ids, "clause_span_ids", (batch_size, seq_len), (torch.int32,), device
        )

        if len(self.raw_char_counts) != batch_size:
            raise ValueError(
                f"raw_char_counts length mismatch: expected {batch_size}, got {len(self.raw_char_counts)}"
            )
        if any(c < 0 for c in self.raw_char_counts):
            raise ValueError("raw_char_counts must contain non-negative integers")

        if self.tokens_str is not None:
            if len(self.tokens_str) != batch_size:
                raise ValueError(
                    f"tokens_str batch length mismatch: expected {batch_size}, got {len(self.tokens_str)}"
                )
            for idx, row in enumerate(self.tokens_str):
                if len(row) != seq_len:
                    raise ValueError(
                        f"tokens_str[{idx}] sequence length mismatch: expected {seq_len}, got {len(row)}"
                    )

        if self.arg_targets is not None:
            _validate_tensor(
                self.arg_targets, "arg_targets", (batch_size, seq_len, 3), (torch.int64,), device
            )


@dataclass
class ModelOutput:
    """
    ProposedJapaneseLM の forward パス出力契約。
    """

    logits: torch.Tensor           # shape: (B, L, vocab_size), dtype: float32 or bfloat16
    hidden_states: torch.Tensor    # shape: (B, L, hidden_size), 最終層正規化後の隠れ状態
    arg_logits: Optional[torch.Tensor] = None      # shape: (N_fields, 3, vocab_size), <GA>/<WO>/<NI> 予測ロジット
    arg_positions: Optional[torch.Tensor] = None   # shape: (N_fields, 2), [batch_idx, seq_pos] of active <FIELD>
    attn_weights: Optional[Dict[str, torch.Tensor]] = None
    # attn_weights を返す場合のキーは "V_fact", "V_social", "V_modality" とし、
    # 各テンソルの shape は (B, L, L)（ヘッド平均済み）とする。

    def __post_init__(self) -> None:
        if not isinstance(self.logits, torch.Tensor):
            raise TypeError(
                f"logits must be a torch.Tensor, got {type(self.logits).__name__}"
            )
        if not isinstance(self.hidden_states, torch.Tensor):
            raise TypeError(
                f"hidden_states must be a torch.Tensor, got {type(self.hidden_states).__name__}"
            )
        if self.logits.ndim != 3:
            raise ValueError(
                f"logits must be 3D (B, L, vocab_size), got {self.logits.ndim}D with shape {tuple(self.logits.shape)}"
            )
        if self.hidden_states.ndim != 3:
            raise ValueError(
                f"hidden_states must be 3D (B, L, hidden_size), got {self.hidden_states.ndim}D with shape {tuple(self.hidden_states.shape)}"
            )

        batch_size, seq_len, _ = self.logits.shape
        device = self.logits.device

        _validate_tensor(
            self.logits,
            "logits",
            self.logits.shape,
            (torch.float32, torch.bfloat16, torch.float16),
            device,
        )
        if self.hidden_states.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                f"hidden_states (B, L) mismatch: expected {(batch_size, seq_len)}, "
                f"got {tuple(self.hidden_states.shape[:2])}"
            )
        if not self.hidden_states.is_floating_point():
            raise ValueError(
                f"hidden_states must have a floating-point dtype, got {self.hidden_states.dtype}"
            )
        if self.hidden_states.device != device:
            raise ValueError(
                f"hidden_states device mismatch: expected {device}, got {self.hidden_states.device}"
            )

        vocab_size = self.logits.shape[2]
        if self.arg_logits is not None:
            if not isinstance(self.arg_logits, torch.Tensor):
                raise TypeError(
                    f"arg_logits must be a torch.Tensor, got {type(self.arg_logits).__name__}"
                )
            if self.arg_logits.ndim != 3 or self.arg_logits.shape[1] != 3 or self.arg_logits.shape[2] != vocab_size:
                raise ValueError(
                    f"arg_logits shape mismatch: expected (N, 3, {vocab_size}), got {tuple(self.arg_logits.shape)}"
                )
            _validate_tensor(
                self.arg_logits,
                "arg_logits",
                self.arg_logits.shape,
                (torch.float32, torch.bfloat16, torch.float16),
                device,
            )

        if self.arg_positions is not None:
            if not isinstance(self.arg_positions, torch.Tensor):
                raise TypeError(
                    f"arg_positions must be a torch.Tensor, got {type(self.arg_positions).__name__}"
                )
            if self.arg_positions.ndim != 2 or self.arg_positions.shape[1] != 2:
                raise ValueError(
                    f"arg_positions shape mismatch: expected (N, 2), got {tuple(self.arg_positions.shape)}"
                )
            _validate_tensor(
                self.arg_positions,
                "arg_positions",
                self.arg_positions.shape,
                (torch.int64,),
                device,
            )

        if self.arg_logits is not None and self.arg_positions is not None:
            if self.arg_logits.shape[0] != self.arg_positions.shape[0]:
                raise ValueError(
                    f"arg_logits/arg_positions count mismatch: "
                    f"{self.arg_logits.shape[0]} vs {self.arg_positions.shape[0]}"
                )

        if self.attn_weights is not None:
            expected_keys = set(SUBSPACE_NAMES)
            actual_keys = set(self.attn_weights.keys())
            if actual_keys != expected_keys:
                raise ValueError(
                    f"attn_weights keys mismatch: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
                )
            for key, tensor in self.attn_weights.items():
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"attn_weights['{key}'] must be a torch.Tensor, got {type(tensor).__name__}"
                    )
                if tensor.shape != (batch_size, seq_len, seq_len):
                    raise ValueError(
                        f"attn_weights['{key}'] shape mismatch: expected {(batch_size, seq_len, seq_len)}, "
                        f"got {tuple(tensor.shape)}"
                    )
                if not tensor.is_floating_point():
                    raise ValueError(
                        f"attn_weights['{key}'] must have a floating-point dtype, got {tensor.dtype}"
                    )
                if tensor.device != device:
                    raise ValueError(
                        f"attn_weights['{key}'] device mismatch: expected {device}, got {tensor.device}"
                    )
