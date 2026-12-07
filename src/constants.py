"""Single source of truth for special token IDs, grammatical role bitmasks, and subspace partition ratios."""

from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# 4.1 Special Token ID Reserved Region (0 - 31)
# ---------------------------------------------------------------------------
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
SUBJ_ID: int = 3
FIELD_ID: int = 4
UNK_ID: int = 5
RESERVED_OFFSET: int = 32

IGNORE_INDEX: int = -100

SPECIAL_TOKEN_STRINGS: Dict[int, str] = {
    PAD_ID: "<PAD>",
    BOS_ID: "<BOS>",
    EOS_ID: "<EOS>",
    SUBJ_ID: "<SUBJ>",
    FIELD_ID: "<FIELD>",
    UNK_ID: "<UNK>",
}

NTP_EXCLUDED_TOKEN_IDS: Tuple[int, ...] = (PAD_ID, SUBJ_ID, FIELD_ID)

# ---------------------------------------------------------------------------
# 4.2 Grammatical Role Bitmasks (role_ids: uint8 / 8-bit flags)
# ---------------------------------------------------------------------------
ROLE_NONE: int = 0x00
ROLE_CONTENT: int = 0x01     # 0000_0001: 詞（内容語）
ROLE_FUNCTION: int = 0x02    # 0000_0010: 辞（機能語）
ROLE_SUBJ_SLOT: int = 0x04   # 0000_0100: 主語スロット（<SUBJ> および主格名詞）
ROLE_HONORIFIC: int = 0x08   # 0000_1000: 敬語・対人表現
ROLE_BOUNDARY: int = 0x10    # 0001_0000: 構造境界（句読点、接続詞、<BOS>/<EOS>/<FIELD>）

# ---------------------------------------------------------------------------
# 4.3 Hidden State 3-Subspace Partition Ratios
# ---------------------------------------------------------------------------
SUBSPACE_FACT: str = "V_fact"
SUBSPACE_SOCIAL: str = "V_social"
SUBSPACE_MODALITY: str = "V_modality"

SUBSPACE_NAMES: Tuple[str, ...] = (
    SUBSPACE_FACT,
    SUBSPACE_SOCIAL,
    SUBSPACE_MODALITY,
)

SUBSPACE_RATIOS: Dict[str, float] = {
    SUBSPACE_FACT: 0.50,
    SUBSPACE_SOCIAL: 0.25,
    SUBSPACE_MODALITY: 0.25,
}


def compute_subspace_dims(hidden_size: int, head_dim: int) -> Dict[str, int]:
    """Compute and validate per-subspace hidden dimensions as integer multiples of head_dim."""
    if hidden_size <= 0 or head_dim <= 0:
        raise ValueError(
            f"hidden_size and head_dim must be positive, got hidden_size={hidden_size}, head_dim={head_dim}"
        )
    if hidden_size % head_dim != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by head_dim ({head_dim})"
        )

    dims: Dict[str, int] = {}
    for name, ratio in SUBSPACE_RATIOS.items():
        dim = int(round(hidden_size * ratio))
        if dim <= 0 or dim % head_dim != 0:
            raise ValueError(
                f"Subspace '{name}' dimension ({dim}) must be a positive multiple of head_dim ({head_dim})"
            )
        dims[name] = dim

    if sum(dims.values()) != hidden_size:
        raise ValueError(
            f"Sum of subspace dims ({sum(dims.values())}) does not equal hidden_size ({hidden_size})"
        )
    return dims
