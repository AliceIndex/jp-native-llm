"""SudachiPy-based IME lattice tokenizer outputting ModelInputBatch with <GA>/<WO>/<NI> slots."""

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from sudachipy import Dictionary, SplitMode
import torch

from src.constants import (
    BOS_ID,
    EOS_ID,
    FIELD_ID,
    GA_ID,
    IGNORE_INDEX,
    NI_ID,
    PAD_ID,
    RESERVED_OFFSET,
    ROLE_BOUNDARY,
    ROLE_CONTENT,
    ROLE_GA_SLOT,
    ROLE_NI_SLOT,
    ROLE_TOPIC,
    ROLE_WO_SLOT,
    SPECIAL_TOKEN_STRINGS,
    UNK_ID,
    WO_ID,
)
from src.contracts import ModelInputBatch
from src.tokenizer.rules import (
    CLAUSE_END_PUNCTUATION,
    CONJUNCTION_TRIGGERS,
    PHRASE_PAUSE_PUNCTUATION,
    analyze_clause_missing_slots,
    classify_morpheme,
    get_conjunction_span_end,
    infer_predicate_valence,
    is_adnominal_predicate,
    is_agentive_topic_head,
)

_SPLIT_MODE_MAP: Dict[str, SplitMode] = {
    "A": SplitMode.A,
    "B": SplitMode.B,
    "C": SplitMode.C,
}

_SKIP_DECODE_IDS = {PAD_ID, BOS_ID, EOS_ID, GA_ID, WO_ID, NI_ID, FIELD_ID}

_ROLE_TO_SLOT_SPEC: Dict[str, Tuple[int, int, int]] = {
    "GA": (GA_ID, ROLE_GA_SLOT, 0),
    "WO": (WO_ID, ROLE_WO_SLOT, 1),
    "NI": (NI_ID, ROLE_NI_SLOT, 2),
}


class ProposedIMETokenizer:
    """Japanese IME-style morphological tokenizer with <GA>/<WO>/<NI>/<FIELD> slot insertion."""

    def __init__(
        self,
        max_vocab_size: int = 48000,
        split_mode: str = "B",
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

    def _split_clause_spans(self, morphemes: List[Any]) -> List[Tuple[int, int]]:
        """Segment morpheme list into clause intervals [start, end)."""
        n = len(morphemes)
        if n == 0:
            return []
        spans: List[Tuple[int, int]] = []
        start = 0
        saw_pause = False
        idx = 0
        while idx < n:
            surf = morphemes[idx].surface()
            if not surf or surf.strip() == "":
                idx += 1
                continue
            if surf in CLAUSE_END_PUNCTUATION:
                spans.append((start, idx + 1))
                start = idx + 1
                saw_pause = False
                idx += 1
                continue
            if saw_pause and idx > start:
                pos0 = morphemes[idx].part_of_speech()[0] if morphemes[idx].part_of_speech() else ""
                if pos0 == "接続詞" or get_conjunction_span_end(morphemes, idx) != -1:
                    spans.append((start, idx))
                    start = idx
                    saw_pause = False
                    continue
            saw_pause = surf in PHRASE_PAUSE_PUNCTUATION
            idx += 1

        if start < n:
            spans.append((start, n))
        return spans

    def _find_clause_insertion_index(
        self, morphemes: List[Any], c_start: int, c_end: int
    ) -> int:
        """Find morpheme index immediately after leading conjunctions/pause punctuation."""
        idx = c_start
        conj_end = -1
        while idx < c_end:
            surf = morphemes[idx].surface()
            if not surf or surf.strip() == "":
                idx += 1
                continue
            if idx >= conj_end:
                conj_end = get_conjunction_span_end(morphemes, idx)
            if idx < conj_end or surf in PHRASE_PAUSE_PUNCTUATION:
                idx += 1
                continue
            return idx
        return c_end

    def _plan_arg_drops(
        self,
        morphemes: List[Any],
        clause_spans: List[Tuple[int, int]],
        arg_drop_prob: float,
        coref_drop_prob: float = 0.70,
        non_coref_drop_prob: float = 0.05,
    ) -> Tuple[Dict[int, Tuple[int, str, int]], Dict[int, Set[str]]]:
        """Select explicit noun + case/topic particle spans to drop, prioritizing coreferent nouns."""
        drops: Dict[int, Tuple[int, str, int]] = {}
        clause_dropped_roles: Dict[int, Set[str]] = {}
        if arg_drop_prob <= 0.0:
            return drops, clause_dropped_roles

        prior_content_tids: Set[int] = set()

        for c_idx, (c_start, c_end) in enumerate(clause_spans):
            main_pred_idx, _ = infer_predicate_valence(morphemes, c_start, c_end)
            clause_dropped_morphemes: Set[int] = set()

            if main_pred_idx is not None:
                # Start scanning after the last adnominal predicate so relative clauses stay intact
                scan_start = c_start
                for k in range(c_start, main_pred_idx):
                    ksurf = morphemes[k].surface()
                    if not ksurf or ksurf.strip() == "":
                        continue
                    kpos0 = morphemes[k].part_of_speech()[0] if morphemes[k].part_of_speech() else ""
                    if kpos0 in {"動詞", "形容詞", "形状詞"} and is_adnominal_predicate(
                        morphemes, k, c_end
                    ):
                        scan_start = k + 1
                        while scan_start < main_pred_idx and (
                            (morphemes[scan_start].part_of_speech()[0] == "助動詞")
                            or morphemes[scan_start].surface().strip() == ""
                        ):
                            scan_start += 1

                used_roles: Set[str] = set()
                i = scan_start
                while i < c_end:
                    m = morphemes[i]
                    surface = m.surface()
                    if not surface or surface.strip() == "":
                        i += 1
                        continue
                    pos0 = m.part_of_speech()[0] if m.part_of_speech() else ""
                    role, _ = classify_morpheme(m)
                    if pos0 in {"名詞", "代名詞"} and (role & ROLE_CONTENT):
                        start_i = i
                        j = i + 1
                        while j < c_end:
                            mj = morphemes[j]
                            sj = mj.surface()
                            if not sj or sj.strip() == "":
                                j += 1
                                continue
                            p0j = mj.part_of_speech()[0] if mj.part_of_speech() else ""
                            rj, _ = classify_morpheme(mj)
                            if p0j in {"名詞", "代名詞"} and (rj & ROLE_CONTENT):
                                j += 1
                                continue
                            break
                        if j < c_end:
                            mp = morphemes[j]
                            sp = mp.surface()
                            p0p = mp.part_of_speech()[0] if mp.part_of_speech() else ""
                            p1p = mp.part_of_speech()[1] if len(mp.part_of_speech()) > 1 else ""
                            drop_role: Optional[str] = None
                            if p0p == "助詞" and p1p == "格助詞" and sp in {"が", "を", "に"}:
                                drop_role = {"が": "GA", "を": "WO", "に": "NI"}[sp]
                            elif (
                                p0p == "助詞"
                                and p1p == "係助詞"
                                and sp == "は"
                                and is_agentive_topic_head(morphemes[j - 1])
                            ):
                                drop_role = "GA"

                            if drop_role is not None and drop_role not in used_roles:
                                span_tids: List[int] = []
                                for m_k in range(start_i, j):
                                    surf_k = morphemes[m_k].surface()
                                    if not surf_k or surf_k.strip() == "":
                                        continue
                                    for sub_tok in self._resolve_sub_tokens(surf_k):
                                        span_tids.append(self._get_or_add_token_id(sub_tok))

                                valid_span_tids = [tid for tid in span_tids if tid != UNK_ID]
                                coref_hits = [
                                    tid for tid in valid_span_tids if tid in prior_content_tids
                                ]
                                is_coref = len(coref_hits) > 0
                                target_tid = (
                                    coref_hits[0]
                                    if is_coref
                                    else (valid_span_tids[0] if valid_span_tids else UNK_ID)
                                )

                                if arg_drop_prob >= 1.0:
                                    eff_prob = 1.0
                                else:
                                    eff_prob = coref_drop_prob if is_coref else non_coref_drop_prob

                                if target_tid != UNK_ID and random.random() < eff_prob:
                                    drops[start_i] = (j, drop_role, target_tid)
                                    used_roles.add(drop_role)
                                    clause_dropped_morphemes.update(range(start_i, j + 1))
                                i = j + 1
                                continue
                        i = j
                    else:
                        i += 1

                if used_roles:
                    clause_dropped_roles[c_idx] = used_roles

            # Register non-dropped content tokens from this clause as copyable context for later clauses
            for m_k in range(c_start, c_end):
                if m_k in clause_dropped_morphemes:
                    continue
                mk = morphemes[m_k]
                sk = mk.surface()
                if not sk or sk.strip() == "":
                    continue
                rk, _ = classify_morpheme(mk)
                if rk & ROLE_CONTENT:
                    for sub_tok in self._resolve_sub_tokens(sk):
                        tid = self._get_or_add_token_id(sub_tok)
                        if tid != UNK_ID:
                            prior_content_tids.add(tid)

        return drops, clause_dropped_roles

    def encode_single(
        self,
        text: str,
        max_len: int = 512,
        is_training: bool = False,
        subject_drop_prob: float = 0.5,
        arg_drop_prob: Optional[float] = None,
        coref_drop_prob: float = 0.70,
        non_coref_drop_prob: float = 0.05,
    ) -> Dict[str, Any]:
        """Encode a single text into aligned id, role, phrase, clause, token, and arg_target lists."""
        if max_len < 3:
            raise ValueError(f"max_len must be >= 3 to fit <BOS> and <EOS>, got {max_len}")

        eff_drop_prob = subject_drop_prob if arg_drop_prob is None else arg_drop_prob

        ids: List[int] = [BOS_ID]
        roles: List[int] = [ROLE_BOUNDARY]
        phrases: List[int] = [0]
        clauses: List[int] = [0]
        tokens: List[str] = [SPECIAL_TOKEN_STRINGS[BOS_ID]]
        arg_targets: List[List[int]] = [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]

        phrase_id = 1
        clause_id = 1
        raw_char_count = 0

        morphemes = list(self._tokenizer.tokenize(text, self._sudachi_mode))
        clause_spans = self._split_clause_spans(morphemes)
        dropped_spans, clause_dropped_roles = (
            self._plan_arg_drops(
                morphemes,
                clause_spans,
                eff_drop_prob,
                coref_drop_prob=coref_drop_prob,
                non_coref_drop_prob=non_coref_drop_prob,
            )
            if is_training
            else ({}, {})
        )

        def _append_slot(slot_role: str) -> None:
            nonlocal phrase_id
            slot_id, slot_mask, _ = _ROLE_TO_SLOT_SPEC[slot_role]
            ids.append(slot_id)
            roles.append(slot_mask)
            phrases.append(phrase_id)
            clauses.append(clause_id)
            tokens.append(SPECIAL_TOKEN_STRINGS[slot_id])
            arg_targets.append([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
            phrase_id += 1

        for c_idx, (c_start, c_end) in enumerate(clause_spans):
            if len(ids) >= max_len - 2:
                break

            missing_roles = analyze_clause_missing_slots(morphemes, c_start, c_end)
            already_dropped = clause_dropped_roles.get(c_idx, set())
            roles_to_insert = [r for r in missing_roles if r not in already_dropped]
            insert_idx = (
                self._find_clause_insertion_index(morphemes, c_start, c_end)
                if roles_to_insert
                else -1
            )
            inserted_head_slots = False
            pending_arg_targets = [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
            drop_until_idx = -1

            for idx in range(c_start, c_end):
                if idx <= drop_until_idx:
                    continue
                if len(ids) >= max_len - 2:
                    break

                if not inserted_head_slots and idx == insert_idx and roles_to_insert:
                    for slot_role in roles_to_insert:
                        if len(ids) >= max_len - 2:
                            break
                        _append_slot(slot_role)
                    inserted_head_slots = True

                if idx in dropped_spans:
                    particle_idx, drop_role, target_tid = dropped_spans[idx]
                    _, _, role_channel = _ROLE_TO_SLOT_SPEC[drop_role]
                    _append_slot(drop_role)
                    pending_arg_targets[role_channel] = target_tid
                    drop_until_idx = particle_idx
                    continue

                m = morphemes[idx]
                surface = m.surface()
                if not surface or surface.strip() == "":
                    continue

                pos = m.part_of_speech()
                pos0 = pos[0] if len(pos) > 0 else ""
                pos1 = pos[1] if len(pos) > 1 else ""
                role, is_independent = classify_morpheme(m)

                if is_independent and not (roles[-1] & ROLE_CONTENT):
                    phrase_id += 1

                if pos0 == "助詞":
                    if pos1 == "格助詞" and surface in {"が", "を", "に"}:
                        if roles[-1] & ROLE_CONTENT:
                            slot_bit = {"が": ROLE_GA_SLOT, "を": ROLE_WO_SLOT, "に": ROLE_NI_SLOT}[
                                surface
                            ]
                            roles[-1] |= slot_bit
                    elif pos1 == "係助詞" and surface == "は":
                        if roles[-1] & ROLE_CONTENT:
                            roles[-1] |= ROLE_TOPIC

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
                    arg_targets.append([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
                    raw_char_count += len(tok_str)

                if surface in CLAUSE_END_PUNCTUATION:
                    if len(ids) < max_len - 1:
                        ids.append(FIELD_ID)
                        roles.append(ROLE_BOUNDARY)
                        phrases.append(phrase_id)
                        clauses.append(clause_id)
                        tokens.append(SPECIAL_TOKEN_STRINGS[FIELD_ID])
                        arg_targets.append(list(pending_arg_targets))
                    pending_arg_targets = [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
                    phrase_id += 1
                    clause_id += 1

            # Advance clause_id if this clause ended at a sentence-internal conjunction boundary
            last_non_ws = ""
            for k in range(c_end - 1, c_start - 1, -1):
                s = morphemes[k].surface()
                if s and s.strip() != "":
                    last_non_ws = s
                    break
            if last_non_ws and last_non_ws not in CLAUSE_END_PUNCTUATION:
                clause_id += 1

        # Termination
        ids.append(EOS_ID)
        roles.append(ROLE_BOUNDARY)
        phrases.append(phrase_id)
        clauses.append(clause_id)
        tokens.append(SPECIAL_TOKEN_STRINGS[EOS_ID])
        arg_targets.append([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
        raw_char_count = max(raw_char_count, 1)

        return {
            "ids": ids,
            "roles": roles,
            "phrases": phrases,
            "clauses": clauses,
            "tokens": tokens,
            "arg_targets": arg_targets,
            "raw_char_count": raw_char_count,
        }

    def batch_encode(
        self,
        texts: List[str],
        max_len: int = 512,
        device: Union[torch.device, str] = "cpu",
        is_training: bool = False,
        subject_drop_prob: float = 0.5,
        arg_drop_prob: Optional[float] = None,
        coref_drop_prob: float = 0.70,
        non_coref_drop_prob: float = 0.05,
    ) -> ModelInputBatch:
        """Encode and pad a batch of texts into a validated ModelInputBatch."""
        if not texts:
            raise ValueError("texts must be a non-empty list")

        encoded = [
            self.encode_single(
                t,
                max_len=max_len,
                is_training=is_training,
                subject_drop_prob=subject_drop_prob,
                arg_drop_prob=arg_drop_prob,
                coref_drop_prob=coref_drop_prob,
                non_coref_drop_prob=non_coref_drop_prob,
            )
            for t in texts
        ]
        batch_max_len = max(len(item["ids"]) for item in encoded)

        batch_ids: List[List[int]] = []
        batch_roles: List[List[int]] = []
        batch_phrases: List[List[int]] = []
        batch_clauses: List[List[int]] = []
        batch_tokens: List[List[str]] = []
        batch_arg_targets: List[List[List[int]]] = []
        raw_char_counts: List[int] = []

        pad_str = SPECIAL_TOKEN_STRINGS[PAD_ID]
        for item in encoded:
            pad_len = batch_max_len - len(item["ids"])
            batch_ids.append(item["ids"] + [PAD_ID] * pad_len)
            batch_roles.append(item["roles"] + [0] * pad_len)
            batch_phrases.append(item["phrases"] + [0] * pad_len)
            batch_clauses.append(item["clauses"] + [0] * pad_len)
            batch_tokens.append(item["tokens"] + [pad_str] * pad_len)
            batch_arg_targets.append(
                item["arg_targets"] + [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]] * pad_len
            )
            raw_char_counts.append(item["raw_char_count"])

        target_device = torch.device(device)
        arg_targets_tensor: Optional[torch.Tensor] = (
            torch.tensor(batch_arg_targets, dtype=torch.int64, device=target_device)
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
            arg_targets=arg_targets_tensor,
        )
