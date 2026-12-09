"""SudachiPy-based IME lattice tokenizer outputting the 4-tensor ModelInputBatch contract."""

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

from sudachipy import Dictionary, SplitMode
import torch

from src.constants import (
    BOS_ID,
    EOS_ID,
    FIELD_ID,
    IGNORE_INDEX,
    PAD_ID,
    RESERVED_OFFSET,
    ROLE_BOUNDARY,
    ROLE_CONTENT,
    ROLE_SUBJ_SLOT,
    SPECIAL_TOKEN_STRINGS,
    SUBJ_ID,
    UNK_ID,
)
from src.contracts import ModelInputBatch
from src.tokenizer.rules import (
    CLAUSE_END_PUNCTUATION,
    CONJUNCTION_TRIGGERS,
    PHRASE_PAUSE_PUNCTUATION,
    classify_morpheme,
    get_conjunction_span_end,
    has_explicit_subject_ahead,
)

_SPLIT_MODE_MAP: Dict[str, SplitMode] = {
    "A": SplitMode.A,
    "B": SplitMode.B,
    "C": SplitMode.C,
}

_SKIP_DECODE_IDS = {PAD_ID, BOS_ID, EOS_ID, SUBJ_ID, FIELD_ID}


class ProposedIMETokenizer:
    """Japanese IME-style morphological tokenizer with <SUBJ>/<FIELD> slot insertion."""

    def __init__(
        self,
        max_vocab_size: int = 32000,
        split_mode: str = "A",
        freeze_vocab: bool = False,
        vocab_path: Optional[str] = None,
    ) -> None:
        if split_mode not in _SPLIT_MODE_MAP:
            raise ValueError(f"split_mode must be one of {list(_SPLIT_MODE_MAP)}, got {split_mode!r}")
        if max_vocab_size <= RESERVED_OFFSET:
            raise ValueError(f"max_vocab_size must be > {RESERVED_OFFSET}, got {max_vocab_size}")

        self.max_vocab_size = max_vocab_size
        self.split_mode = split_mode
        self.freeze_vocab = freeze_vocab
        self._sudachi_mode = _SPLIT_MODE_MAP[split_mode]
        self._tokenizer = Dictionary().tokenizer()

        if vocab_path is not None:
            payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
            if "max_vocab_size" in payload and int(payload["max_vocab_size"]) != max_vocab_size:
                raise ValueError(
                    f"vocab_size mismatch: expected {max_vocab_size}, got max_vocab_size={payload['max_vocab_size']} in {vocab_path!r}"
                )
            token_to_id: Dict[str, int] = {
                str(k): int(v) for k, v in payload["token_to_id"].items()
            }
            if len(token_to_id) != max_vocab_size:
                raise ValueError(
                    f"vocab_size mismatch: expected {max_vocab_size}, got {len(token_to_id)} in {vocab_path!r}"
                )
            for tid, tok_str in SPECIAL_TOKEN_STRINGS.items():
                if token_to_id.get(tok_str) != tid:
                    raise ValueError(
                        f"Special token mismatch in {vocab_path!r}: expected {tok_str!r}={tid}, "
                        f"got {token_to_id.get(tok_str)}"
                    )
            self.token_to_id = token_to_id
            self.id_to_token = {v: k for k, v in token_to_id.items()}
            normal_ids = [tid for tid in token_to_id.values() if tid >= RESERVED_OFFSET]
            self._next_id = max(normal_ids, default=RESERVED_OFFSET - 1) + 1
            self.freeze_vocab = True
            return

        self.token_to_id: Dict[str, int] = {
            token: tid for tid, token in SPECIAL_TOKEN_STRINGS.items()
        }
        self.id_to_token: Dict[int, str] = {
            tid: token for tid, token in SPECIAL_TOKEN_STRINGS.items()
        }
        self._next_id: int = RESERVED_OFFSET

        if not self.freeze_vocab and self.max_vocab_size >= 4096:
            self._seed_basic_characters()

    def _seed_basic_characters(self) -> None:
        """Pre-register ASCII, Hiragana, and Katakana characters for open-vocabulary fallback."""
        ranges = [
            range(0x21, 0x7F),      # Printable ASCII (excluding space)
            range(0x3041, 0x3097),  # Hiragana
            range(0x30A1, 0x30FB),  # Katakana
        ]
        for code_range in ranges:
            for code in code_range:
                self._get_or_add_token_id(chr(code))
        for extra in ("ー", "、", "。", "・", "「", "」", "（", "）"):
            self._get_or_add_token_id(extra)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _get_or_add_token_id(self, surface: str) -> int:
        if surface in self.token_to_id:
            return self.token_to_id[surface]
        if self.freeze_vocab or self._next_id >= self.max_vocab_size:
            return UNK_ID
        tid = self._next_id
        self._next_id += 1
        self.token_to_id[surface] = tid
        self.id_to_token[tid] = surface
        return tid

    def save_vocab(self, filepath: str) -> None:
        """Save vocabulary mapping and tokenizer settings as JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_vocab_size": self.max_vocab_size,
            "split_mode": self.split_mode,
            "token_to_id": self.token_to_id,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_vocab(
        cls,
        filepath: str,
        freeze_vocab: bool = True,
        expected_vocab_size: Optional[int] = None,
    ) -> "ProposedIMETokenizer":
        """Restore a tokenizer instance from a saved JSON vocabulary file."""
        payload = json.loads(Path(filepath).read_text(encoding="utf-8"))
        max_vocab_size = int(payload["max_vocab_size"])
        if expected_vocab_size is not None and max_vocab_size != expected_vocab_size:
            raise ValueError(
                f"vocab_size mismatch: expected {expected_vocab_size}, got {max_vocab_size}"
            )
        instance = cls(
            max_vocab_size=max_vocab_size,
            split_mode=str(payload["split_mode"]),
            freeze_vocab=freeze_vocab,
        )
        token_to_id: Dict[str, int] = {str(k): int(v) for k, v in payload["token_to_id"].items()}
        if expected_vocab_size is not None and len(token_to_id) != expected_vocab_size:
            raise ValueError(
                f"vocab_size mismatch: expected {expected_vocab_size}, got {len(token_to_id)}"
            )
        instance.token_to_id = token_to_id
        instance.id_to_token = {v: k for k, v in token_to_id.items()}
        normal_ids = [tid for tid in token_to_id.values() if tid >= RESERVED_OFFSET]
        instance._next_id = max(normal_ids, default=RESERVED_OFFSET - 1) + 1
        return instance

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decode a sequence of token IDs back into a string."""
        pieces: List[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in _SKIP_DECODE_IDS:
                continue
            pieces.append(self.id_to_token.get(tid, SPECIAL_TOKEN_STRINGS[UNK_ID]))
        return "".join(pieces)

    def _resolve_sub_tokens(self, surface: str) -> List[str]:
        """Resolve a morpheme surface into vocabulary tokens with 1-char OOV fallback."""
        if surface in self.token_to_id:
            return [surface]
        if not self.freeze_vocab and self._next_id < self.max_vocab_size:
            if len(surface) >= 2:
                for ch in surface:
                    self._get_or_add_token_id(ch)
            return [surface]
        if len(surface) >= 2:
            return list(surface)
        return [surface]

    def _plan_subject_drops(
        self, morphemes: List[Any], subject_drop_prob: float
    ) -> Dict[int, Tuple[int, int]]:
        """Select explicit noun + subject-particle spans to drop into <SUBJ> slots."""
        drops: Dict[int, Tuple[int, int]] = {}
        n = len(morphemes)
        i = 0
        while i < n:
            m = morphemes[i]
            surface = m.surface()
            if not surface or surface.strip() == "":
                i += 1
                continue
            pos0 = m.part_of_speech()[0] if len(m.part_of_speech()) > 0 else ""
            role, _ = classify_morpheme(m)
            if pos0 in {"名詞", "代名詞"} and (role & ROLE_CONTENT):
                start_i = i
                j = i + 1
                while j < n:
                    mj = morphemes[j]
                    sj = mj.surface()
                    if not sj or sj.strip() == "":
                        j += 1
                        continue
                    p0j = mj.part_of_speech()[0] if len(mj.part_of_speech()) > 0 else ""
                    rj, _ = classify_morpheme(mj)
                    if p0j in {"名詞", "代名詞"} and (rj & ROLE_CONTENT):
                        j += 1
                        continue
                    break
                if j < n:
                    mp = morphemes[j]
                    sp = mp.surface()
                    p0p = mp.part_of_speech()[0] if len(mp.part_of_speech()) > 0 else ""
                    if p0p == "助詞" and sp in {"は", "が"}:
                        if random.random() < subject_drop_prob:
                            head_surface = morphemes[start_i].surface()
                            sub_toks = self._resolve_sub_tokens(head_surface)
                            target_tid = self._get_or_add_token_id(sub_toks[0])
                            if target_tid != UNK_ID:
                                drops[start_i] = (j, target_tid)
                        i = j + 1
                        continue
                i = j
            else:
                i += 1
        return drops

    def encode_single(
        self,
        text: str,
        max_len: int = 512,
        is_training: bool = False,
        subject_drop_prob: float = 0.5,
    ) -> Dict[str, Any]:
        """Encode a single text into aligned id, role, phrase, clause, token, and subj_target lists."""
        if max_len < 3:
            raise ValueError(f"max_len must be >= 3 to fit <BOS> and <EOS>, got {max_len}")

        ids: List[int] = [BOS_ID]
        roles: List[int] = [ROLE_BOUNDARY]
        phrases: List[int] = [0]
        clauses: List[int] = [0]
        tokens: List[str] = [SPECIAL_TOKEN_STRINGS[BOS_ID]]
        subj_targets: List[int] = [IGNORE_INDEX]

        phrase_id = 1
        clause_id = 1
        pending_subj_check = True
        clause_has_subject = False
        clause_has_predicate = False
        pending_field_subj_target = IGNORE_INDEX
        raw_char_count = 0
        conj_end_idx = -1

        morphemes = list(self._tokenizer.tokenize(text, self._sudachi_mode))
        dropped_spans = (
            self._plan_subject_drops(morphemes, subject_drop_prob) if is_training else {}
        )
        drop_until_idx = -1

        for idx, m in enumerate(morphemes):
            if idx <= drop_until_idx:
                continue
            if len(ids) >= max_len - 2:
                break

            if idx in dropped_spans:
                particle_idx, target_tid = dropped_spans[idx]
                ids.append(SUBJ_ID)
                roles.append(ROLE_SUBJ_SLOT)
                phrases.append(phrase_id)
                clauses.append(clause_id)
                tokens.append(SPECIAL_TOKEN_STRINGS[SUBJ_ID])
                subj_targets.append(IGNORE_INDEX)
                pending_field_subj_target = target_tid
                phrase_id += 1
                pending_subj_check = False
                clause_has_subject = True
                clause_has_predicate = False
                drop_until_idx = particle_idx
                continue

            surface = m.surface()
            if not surface or surface.strip() == "":
                continue

            pos = m.part_of_speech()
            pos0 = pos[0] if len(pos) > 0 else ""
            pos1 = pos[1] if len(pos) > 1 else ""
            role, is_independent = classify_morpheme(m)

            if idx >= conj_end_idx:
                conj_end_idx = get_conjunction_span_end(morphemes, idx)
            in_conjunction = idx < conj_end_idx

            is_punct = (
                surface in PHRASE_PAUSE_PUNCTUATION or surface in CLAUSE_END_PUNCTUATION
            )

            # Step A: <SUBJ> insertion check (deferred across conjunctions & punctuation)
            if pending_subj_check and not is_punct and not in_conjunction:
                if has_explicit_subject_ahead(morphemes, idx):
                    clause_has_subject = True
                else:
                    ids.append(SUBJ_ID)
                    roles.append(ROLE_SUBJ_SLOT)
                    phrases.append(phrase_id)
                    clauses.append(clause_id)
                    tokens.append(SPECIAL_TOKEN_STRINGS[SUBJ_ID])
                    subj_targets.append(IGNORE_INDEX)
                    phrase_id += 1
                pending_subj_check = False

            # Step B: Update phrase span ID for independent content words
            if is_independent:
                if not (roles[-1] & ROLE_CONTENT):
                    phrase_id += 1

            # Step C: Mark preceding content token with ROLE_SUBJ_SLOT on subject particles
            if pos0 == "助詞" and surface in {"は", "が"}:
                if roles[-1] & ROLE_CONTENT:
                    roles[-1] |= ROLE_SUBJ_SLOT
                clause_has_subject = True
            elif pos0 == "動詞":
                clause_has_predicate = True

            # Step D: Append morpheme token (with 1-char fallback for OOV multi-char tokens)
            sub_tokens = self._resolve_sub_tokens(surface)

            for tok_str in sub_tokens:
                if len(ids) >= max_len - 1:
                    break
                tid = self._get_or_add_token_id(tok_str)
                ids.append(tid)
                roles.append(role)
                phrases.append(phrase_id)
                clauses.append(clause_id)
                tokens.append(tok_str)
                subj_targets.append(IGNORE_INDEX)
                raw_char_count += len(tok_str)

            # Step E: Update triggers for subsequent tokens
            if in_conjunction or pos0 == "接続詞" or surface in CONJUNCTION_TRIGGERS:
                pending_subj_check = True
            elif surface in PHRASE_PAUSE_PUNCTUATION:
                if not clause_has_subject or clause_has_predicate:
                    pending_subj_check = True
                    clause_has_subject = False
                    clause_has_predicate = False
            elif surface in CLAUSE_END_PUNCTUATION:
                if len(ids) < max_len - 1:
                    ids.append(FIELD_ID)
                    roles.append(ROLE_BOUNDARY)
                    phrases.append(phrase_id)
                    clauses.append(clause_id)
                    tokens.append(SPECIAL_TOKEN_STRINGS[FIELD_ID])
                    subj_targets.append(pending_field_subj_target)
                pending_field_subj_target = IGNORE_INDEX
                phrase_id += 1
                clause_id += 1
                pending_subj_check = True
                clause_has_subject = False
                clause_has_predicate = False

        # Termination
        ids.append(EOS_ID)
        roles.append(ROLE_BOUNDARY)
        phrases.append(phrase_id)
        clauses.append(clause_id)
        tokens.append(SPECIAL_TOKEN_STRINGS[EOS_ID])
        subj_targets.append(IGNORE_INDEX)
        raw_char_count = max(raw_char_count, 1)

        return {
            "ids": ids,
            "roles": roles,
            "phrases": phrases,
            "clauses": clauses,
            "tokens": tokens,
            "subj_targets": subj_targets,
            "raw_char_count": raw_char_count,
        }

    def batch_encode(
        self,
        texts: List[str],
        max_len: int = 512,
        device: Union[torch.device, str] = "cpu",
        is_training: bool = False,
        subject_drop_prob: float = 0.5,
    ) -> ModelInputBatch:
        """Encode and pad a batch of texts into a validated ModelInputBatch."""
        if not texts:
            raise ValueError("texts must be a non-empty list")

        encoded = [
            self.encode_single(
                t, max_len=max_len, is_training=is_training, subject_drop_prob=subject_drop_prob
            )
            for t in texts
        ]
        batch_max_len = max(len(item["ids"]) for item in encoded)

        batch_ids: List[List[int]] = []
        batch_roles: List[List[int]] = []
        batch_phrases: List[List[int]] = []
        batch_clauses: List[List[int]] = []
        batch_tokens: List[List[str]] = []
        batch_subj_targets: List[List[int]] = []
        raw_char_counts: List[int] = []

        pad_str = SPECIAL_TOKEN_STRINGS[PAD_ID]
        for item in encoded:
            pad_len = batch_max_len - len(item["ids"])
            batch_ids.append(item["ids"] + [PAD_ID] * pad_len)
            batch_roles.append(item["roles"] + [0] * pad_len)
            batch_phrases.append(item["phrases"] + [0] * pad_len)
            batch_clauses.append(item["clauses"] + [0] * pad_len)
            batch_tokens.append(item["tokens"] + [pad_str] * pad_len)
            batch_subj_targets.append(item["subj_targets"] + [IGNORE_INDEX] * pad_len)
            raw_char_counts.append(item["raw_char_count"])

        target_device = torch.device(device)
        subj_targets_tensor: Optional[torch.Tensor] = (
            torch.tensor(batch_subj_targets, dtype=torch.int64, device=target_device)
            if is_training
            else None
        )
        return ModelInputBatch(
            input_ids=torch.tensor(batch_ids, dtype=torch.int64, device=target_device),
            role_ids=torch.tensor(batch_roles, dtype=torch.uint8, device=target_device),
            phrase_span_ids=torch.tensor(batch_phrases, dtype=torch.int32, device=target_device),
            clause_span_ids=torch.tensor(batch_clauses, dtype=torch.int32, device=target_device),
            raw_char_counts=raw_char_counts,
            tokens_str=batch_tokens,
            subj_targets=subj_targets_tensor,
        )
