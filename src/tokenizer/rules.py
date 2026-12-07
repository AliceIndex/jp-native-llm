"""Pure linguistic rules for POS-to-role mapping, honorific detection, and <SUBJ> insertion."""

from typing import Any, Sequence, Set, Tuple

from src.constants import (
    ROLE_BOUNDARY,
    ROLE_CONTENT,
    ROLE_FUNCTION,
    ROLE_HONORIFIC,
    ROLE_NONE,
)

HONORIFIC_LEMMAS: Set[str] = {
    "いただく",
    "くださる",
    "差し上げる",
    "申し上げる",
    "申す",
    "いたす",
    "なさる",
    "おっしゃる",
    "いらっしゃる",
    "ご覧になる",
    "拝見する",
    "伺う",
    "参る",
    "おる",
    "ます",
    "です",
    "れる",
    "られる",
}

HONORIFIC_PREFIXES: Set[str] = {"ご", "お", "御"}

SUBJECT_PARTICLES: Set[str] = {"は", "が", "も"}

CONJUNCTION_TRIGGERS: Set[str] = {
    "したがって",
    "しかし",
    "だが",
    "けれども",
    "ところが",
    "ところで",
    "そのため",
    "ゆえに",
    "すると",
    "そして",
    "また",
    "つまり",
    "なお",
}

CLAUSE_END_PUNCTUATION: Set[str] = {"。", "．", "！", "？", "!", "?"}

PHRASE_PAUSE_PUNCTUATION: Set[str] = {"、", "，", ","}

_CONTENT_POS_SET: Set[str] = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "代名詞"}


def classify_morpheme(morpheme: Any) -> Tuple[int, bool]:
    """Map a SudachiPy Morpheme to (role_mask, is_independent)."""
    pos = morpheme.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    pos1 = pos[1] if len(pos) > 1 else ""
    lemma = morpheme.dictionary_form()
    surface = morpheme.surface()

    role = ROLE_NONE
    is_independent = False

    if pos0 in _CONTENT_POS_SET:
        if pos1 == "非自立可能" or lemma in HONORIFIC_LEMMAS:
            role |= ROLE_FUNCTION
            is_independent = False
        else:
            role |= ROLE_CONTENT
            is_independent = True
    elif pos0 in {"助詞", "助動詞"}:
        role |= ROLE_FUNCTION
        is_independent = False
    elif pos0 == "接続詞":
        role |= ROLE_BOUNDARY | ROLE_FUNCTION
        is_independent = False
    elif pos0 == "補助記号":
        role |= ROLE_BOUNDARY
        is_independent = False
    elif pos0 == "接頭辞":
        if surface in HONORIFIC_PREFIXES:
            role |= ROLE_HONORIFIC | ROLE_FUNCTION
            is_independent = False
        else:
            role |= ROLE_CONTENT
            is_independent = True
    else:
        role |= ROLE_CONTENT
        is_independent = True

    if lemma in HONORIFIC_LEMMAS:
        role |= ROLE_HONORIFIC

    return role, is_independent


def has_explicit_subject_ahead(
    morphemes: Sequence[Any],
    start_idx: int,
    lookahead: int = 8,
) -> bool:
    """Scan ahead up to `lookahead` morphemes to check for an explicit subject particle."""
    end_idx = min(len(morphemes), start_idx + lookahead)
    for idx in range(start_idx, end_idx):
        m = morphemes[idx]
        pos = m.part_of_speech()
        pos0 = pos[0] if len(pos) > 0 else ""
        pos1 = pos[1] if len(pos) > 1 else ""
        surface = m.surface()

        if pos0 == "補助記号":
            return False
        if pos0 == "動詞" and pos1 == "一般":
            return False
        if pos0 == "助詞" and surface in SUBJECT_PARTICLES:
            return True

    return False


def get_conjunction_span_end(morphemes: Sequence[Any], start_idx: int) -> int:
    """If `morphemes[start_idx:]` starts a conjunction trigger, return the exclusive end index; else -1."""
    m = morphemes[start_idx]
    pos = m.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    surface = m.surface()

    if pos0 == "接続詞" or surface in CONJUNCTION_TRIGGERS:
        return start_idx + 1

    # Handle multi-morpheme conjunctions in SudachiPy (e.g. "したがっ" + "て" -> "したがって")
    accumulated = ""
    max_span = min(len(morphemes), start_idx + 4)
    for end in range(start_idx + 1, max_span + 1):
        accumulated += morphemes[end - 1].surface()
        if accumulated in CONJUNCTION_TRIGGERS:
            return end
        if not any(trig.startswith(accumulated) for trig in CONJUNCTION_TRIGGERS):
            break

    return -1
