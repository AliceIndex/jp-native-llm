"""Build a fixed, reproducible vocabulary (data/vocab_v2.json) from the mixed corpus stream."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sudachipy import Dictionary, SplitMode

try:
    from scripts.train_compare import load_config, set_seed
except ImportError:  # Allow direct execution: python scripts/build_vocab.py
    from train_compare import load_config, set_seed
from src.constants import RESERVED_OFFSET, SPECIAL_TOKEN_STRINGS, UNK_ID
from src.data.stream_loader import build_interleaved_stream
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer

_SPLIT_MODE_MAP: Dict[str, SplitMode] = {
    "A": SplitMode.A,
    "B": SplitMode.B,
    "C": SplitMode.C,
}

COLLOQUIAL_PROBES: Tuple[str, ...] = (
    "マジで！？それめっちゃ面白いじゃん！明日また話そうよ。",
    "ちょっと待って、今どこにいるの？駅に着いたら連絡してね。",
    "おはようございます！昨日の会議の資料、確認していただけましたか？",
    "うーん、どうしようかな。やっぱりもうちょっと考えてみるよ。",
)

LITERARY_PROBES: Tuple[str, ...] = (
    "日本列島はユーラシア大陸の東縁に位置する弧状列島である。",
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。",
    "政府は本日の閣議において新たな経済対策の骨子を決定した。",
    "春はあけぼの。やうやう白くなりゆく山際、少し明りて紫だちたる雲の細くたなびきたる。",
)


def _iter_fallback_characters() -> Iterable[str]:
    """Yield ASCII, Hiragana, Katakana, and common Japanese symbols."""
    for code in range(0x21, 0x7F):
        yield chr(code)
    for code in range(0x3041, 0x3097):
        yield chr(code)
    for code in range(0x30A1, 0x30FB):
        yield chr(code)
    for ch in "ー、。・〜！？「」『』（）［］【】…―：；＋－×÷＝％＆＠＃＄￥":
        yield ch


def _compute_probe_coverage(
    tokenizer: ProposedIMETokenizer,
    probes: Tuple[str, ...],
) -> Dict[str, Any]:
    total_tokens = 0
    unk_tokens = 0
    for text in probes:
        enc = tokenizer.encode_single(text, max_len=256)
        ids = enc["ids"][1:-1]  # exclude <BOS> and <EOS>
        total_tokens += len(ids)
        unk_tokens += sum(1 for tid in ids if tid == UNK_ID)
    rate = round(1.0 - (unk_tokens / max(total_tokens, 1)), 4)
    return {
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "token_coverage_rate": rate,
    }


def build_vocab_from_texts(
    texts: Iterable[str],
    target_vocab_size: int = 48000,
    split_mode: str = "B",
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Count SudachiPy morphemes over texts and build a fixed token_to_id mapping."""
    if split_mode not in _SPLIT_MODE_MAP:
        raise ValueError(f"split_mode must be one of {list(_SPLIT_MODE_MAP)}, got {split_mode!r}")
    if target_vocab_size <= RESERVED_OFFSET:
        raise ValueError(f"target_vocab_size must be > {RESERVED_OFFSET}, got {target_vocab_size}")

    sudachi_tok = Dictionary().tokenizer()
    mode = _SPLIT_MODE_MAP[split_mode]

    freq: Counter[str] = Counter()
    observed_chars: Counter[str] = Counter()
    docs_processed = 0
    total_morphemes = 0

    for text in texts:
        txt = (text or "").strip()
        if not txt:
            continue
        docs_processed += 1
        for m in sudachi_tok.tokenize(txt, mode):
            surface = m.surface()
            if not surface or surface.strip() == "":
                continue
            freq[surface] += 1
            total_morphemes += 1
            if len(surface) == 1:
                observed_chars[surface] += 1
            else:
                for ch in surface:
                    if not ch.isspace():
                        observed_chars[ch] += 1

    token_to_id: Dict[str, int] = {
        tok_str: tid for tid, tok_str in SPECIAL_TOKEN_STRINGS.items()
    }
    for reserved_id in range(len(SPECIAL_TOKEN_STRINGS), RESERVED_OFFSET):
        if len(token_to_id) >= target_vocab_size:
            break
        token_to_id[f"<RESERVED_{reserved_id}>"] = reserved_id

    next_id = RESERVED_OFFSET

    def _add_token(surface: str) -> bool:
        nonlocal next_id
        if surface in token_to_id or len(token_to_id) >= target_vocab_size:
            return False
        token_to_id[surface] = next_id
        next_id += 1
        return True

    # 1. Core 1-char fallback set (ASCII, Hiragana, Katakana, punctuation)
    for ch in _iter_fallback_characters():
        _add_token(ch)

    # 2. Observed 1-char characters (including basic kanji) ordered by frequency
    for ch, _ in observed_chars.most_common():
        if len(token_to_id) >= target_vocab_size:
            break
        _add_token(ch)

    # 3. Most frequent SudachiPy morpheme surfaces
    for surface, _ in freq.most_common():
        if len(token_to_id) >= target_vocab_size:
            break
        _add_token(surface)

    # 4. Pad remaining slots with CJK Unified Ideographs if corpus was small
    for code in range(0x4E00, 0x9FFF):
        if len(token_to_id) >= target_vocab_size:
            break
        _add_token(chr(code))

    # 5. Pad any remaining slots on synthetic/tiny corpora up to target_vocab_size
    while len(token_to_id) < target_vocab_size:
        _add_token(f"<UNUSED_{next_id}>")

    if len(token_to_id) != target_vocab_size:
        raise RuntimeError(
            f"Built vocabulary size ({len(token_to_id)}) != target_vocab_size ({target_vocab_size})"
        )

    stats: Dict[str, Any] = {
        "docs_processed": docs_processed,
        "total_tokens_processed": total_morphemes,
        "unique_morphemes_observed": len(freq),
        "actual_vocab_size": len(token_to_id),
    }
    return token_to_id, stats


def save_vocab_and_meta(
    token_to_id: Dict[str, int],
    stats: Dict[str, Any],
    cfg: Dict[str, Any],
    target_vocab_size: int,
    split_mode: str,
    num_docs: int,
    seed: int,
    output_path: str,
    meta_output_path: str,
) -> Tuple[Path, Path]:
    """Write vocab.json and vocab_meta.json with colloquial/literary coverage metrics."""
    vocab_file = Path(output_path)
    vocab_file.parent.mkdir(parents=True, exist_ok=True)
    vocab_payload = {
        "max_vocab_size": target_vocab_size,
        "split_mode": split_mode,
        "token_to_id": token_to_id,
    }
    vocab_file.write_text(json.dumps(vocab_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    tok = ProposedIMETokenizer(
        max_vocab_size=target_vocab_size,
        split_mode=split_mode,
        vocab_path=str(vocab_file),
    )
    meta_payload: Dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_docs_requested": num_docs,
        "seed": seed,
        "split_mode": split_mode,
        "target_vocab_size": target_vocab_size,
        "datasets": cfg.get("data", {}).get("datasets", []),
        **stats,
        "colloquial_coverage": _compute_probe_coverage(tok, COLLOQUIAL_PROBES),
        "literary_coverage": _compute_probe_coverage(tok, LITERARY_PROBES),
    }
    meta_file = Path(meta_output_path)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab_file, meta_file


def resolve_vocab_output_paths(
    cfg: Dict[str, Any],
    target_vocab_size: int,
    output_arg: Optional[str] = None,
    meta_output_arg: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve v2 vocabulary JSON and metadata paths without overwriting legacy 32k defaults."""
    tok_cfg = cfg.get("tokenizer", {})
    if output_arg is not None:
        vocab_out = str(output_arg)
    elif tok_cfg.get("vocab_path") and int(tok_cfg.get("max_vocab_size", target_vocab_size)) == target_vocab_size:
        vocab_out = str(tok_cfg["vocab_path"])
    elif target_vocab_size == 48000:
        vocab_out = "data/vocab_v2.json"
    elif target_vocab_size == 32000:
        vocab_out = "data/vocab.json"
    elif target_vocab_size % 1000 == 0:
        vocab_out = f"data/vocab_{target_vocab_size // 1000}k.json"
    else:
        vocab_out = f"data/vocab_{target_vocab_size}.json"

    if meta_output_arg is not None:
        meta_out = str(meta_output_arg)
    elif vocab_out == "data/vocab.json":
        meta_out = "data/vocab_meta.json"
    else:
        vp = Path(vocab_out)
        meta_out = vp.with_name(f"{vp.stem}_meta.json").as_posix()

    return vocab_out, meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed vocabulary from mixed Japanese corpus.")
    parser.add_argument("--config", type=str, default="configs/proposed_135m.yaml")
    parser.add_argument("--num_docs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--output_vocab", "--output", dest="output", type=str, default=None)
    parser.add_argument("--output_meta", "--meta_output", dest="meta_output", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)
    cfg["seed"] = int(args.seed)

    tok_cfg = cfg["tokenizer"]
    target_vocab_size = (
        int(args.vocab_size)
        if args.vocab_size is not None
        else int(tok_cfg.get("max_vocab_size", 48000))
    )
    num_docs = (
        int(args.num_docs)
        if args.num_docs is not None
        else (60000 if target_vocab_size >= 48000 else 30000)
    )
    split_mode = str(tok_cfg["split_mode"])
    output_path, meta_output_path = resolve_vocab_output_paths(
        cfg=cfg,
        target_vocab_size=target_vocab_size,
        output_arg=args.output,
        meta_output_arg=args.meta_output,
    )
    max_chars = int(cfg.get("data", {}).get("max_chars_per_doc", 1200))

    print(
        f"[build_vocab] Streaming up to {num_docs} docs "
        f"(seed={args.seed}, target_vocab_size={target_vocab_size}, split_mode={split_mode})...",
        flush=True,
    )
    ds = build_interleaved_stream(cfg)
    sampled_texts: List[str] = []
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) >= 20:
            sampled_texts.append(txt[:max_chars])
            if len(sampled_texts) % 10000 == 0:
                print(f"[build_vocab] Sampled {len(sampled_texts)}/{num_docs} docs...", flush=True)
            if len(sampled_texts) >= num_docs:
                break

    token_to_id, stats = build_vocab_from_texts(
        sampled_texts, target_vocab_size=target_vocab_size, split_mode=split_mode
    )
    vocab_file, meta_file = save_vocab_and_meta(
        token_to_id=token_to_id,
        stats=stats,
        cfg=cfg,
        target_vocab_size=target_vocab_size,
        split_mode=split_mode,
        num_docs=num_docs,
        seed=args.seed,
        output_path=output_path,
        meta_output_path=meta_output_path,
    )
    print(f"[build_vocab] Saved fixed vocab ({stats['actual_vocab_size']} tokens) to {vocab_file}")
    print(f"[build_vocab] Saved vocab metadata to {meta_file}")


if __name__ == "__main__":
    main()
