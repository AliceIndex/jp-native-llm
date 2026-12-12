"""Streaming corpus loader and normalizer for mixed Japanese pretraining datasets."""

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from datasets import IterableDataset, interleave_datasets, load_dataset

DEFAULT_V2_DATASETS: List[Dict[str, Any]] = [
    {
        "name": "izumi-lab/wikipedia-ja-20230720",
        "split": "train",
        "text_column": "text",
        "prob": 0.35,
    },
    {
        "name": "izumi-lab/wikinews-ja-20230728",
        "split": "train",
        "text_column": "text",
        "prob": 0.15,
    },
    {
        "name": "nu-dialogue/real-persona-chat",
        "split": "train",
        "text_column": "utterances",
        "prob": 0.25,
    },
    {
        "name": "OpenAssistant/oasst2",
        "split": "train",
        "text_column": "text",
        "prob": 0.10,
        "lang": "ja",
        "min_chars": 20,
    },
    {
        "name": "globis-university/aozorabunko-clean",
        "split": "train",
        "text_column": "text",
        "prob": 0.15,
    },
]

FALLBACK_DATASETS: List[Dict[str, Any]] = [
    {
        "name": "izumi-lab/wikipedia-ja-20230720",
        "split": "train",
        "text_column": "text",
        "prob": 1.0,
    },
    {
        "name": "globis-university/aozorabunko-clean",
        "split": "train",
        "text_column": "text",
        "prob": 1.0,
    },
]

SHORT_BACKCHANNEL_PHRASES: Set[str] = {
    "はい",
    "いいえ",
    "うん",
    "うーん",
    "そうだね",
    "そうですね",
    "ありがとう",
    "ありがとうございます",
    "了解",
    "了解です",
    "わかりました",
    "なるほど",
    "へえ",
    "ふーん",
    "おけ",
    "OK",
    "ok",
}


def resolve_dataset_entries(ds_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Resolve `data.datasets` list or legacy single-dataset config into a uniform list."""
    if "datasets" in ds_cfg and ds_cfg["datasets"]:
        entries: List[Dict[str, Any]] = []
        raw_list = ds_cfg["datasets"]
        default_prob = 1.0 / len(raw_list)
        for item in raw_list:
            name = item.get("name") or item.get("dataset_name")
            if not name:
                raise ValueError(f"Dataset entry missing 'name': {item}")
            name_str = str(name)
            lang = item.get("lang")
            min_chars = item.get("min_chars")
            if name_str == "OpenAssistant/oasst2":
                if lang is None:
                    lang = "ja"
                if min_chars is None:
                    min_chars = 20
            entries.append(
                {
                    "name": name_str,
                    "split": str(item.get("split", "train")),
                    "text_column": str(item.get("text_column", "text")),
                    "prob": float(item.get("prob", default_prob)),
                    "lang": str(lang) if lang is not None else None,
                    "min_chars": int(min_chars) if min_chars is not None else None,
                    "data_files": item.get("data_files"),
                }
            )
        return entries

    single_name = ds_cfg.get("dataset_name") or ds_cfg.get("name")
    if not single_name:
        raise ValueError("Config must specify either 'data.datasets' or 'dataset.name' / 'dataset_name'.")
    name_str = str(single_name)
    lang = ds_cfg.get("lang")
    min_chars = ds_cfg.get("min_chars")
    if name_str == "OpenAssistant/oasst2":
        if lang is None:
            lang = "ja"
        if min_chars is None:
            min_chars = 20
    return [
        {
            "name": name_str,
            "split": str(ds_cfg.get("split", "train")),
            "text_column": str(ds_cfg.get("text_column", "text")),
            "prob": 1.0,
            "lang": str(lang) if lang is not None else None,
            "min_chars": int(min_chars) if min_chars is not None else None,
            "data_files": ds_cfg.get("data_files"),
        }
    ]


def format_dialogue_session(row: Dict[str, Any], text_col: str = "conversations") -> str:
    """Concatenate multi-turn dialogue utterances in chronological order into one session text."""
    turns = row.get(text_col)
    if isinstance(turns, str):
        return turns
    if not isinstance(turns, list):
        return str(turns or "")

    utterances: List[str] = []
    for idx, turn in enumerate(turns):
        if isinstance(turn, dict):
            val = turn.get("value") or turn.get("text") or turn.get("utterance") or ""
        else:
            val = str(turn or "")
        val = val.strip()
        if not val:
            continue
        # Strip roleplay system prompt header in JINIAC/real-persona-chat first turn
        if idx == 0 and val.startswith("あなたはチャットボットです。") and "\n\n" in val:
            val = val.split("\n\n", 1)[1].strip()
        if val:
            utterances.append(val)
    return "\n".join(utterances)


def is_valid_filtered_row(
    row: Dict[str, Any],
    text_col: str = "text",
    lang: Optional[str] = None,
    min_chars: int = 0,
) -> bool:
    """Filter rows by language tag, minimum length, and short backchannel exclusion."""
    if lang is not None and row.get("lang") != lang:
        return False
    raw_val = row.get(text_col)
    if not isinstance(raw_val, str):
        text = str(raw_val or "").strip()
    else:
        text = raw_val.strip()
    if not text:
        return False
    if text.rstrip("。！？!?.、") in SHORT_BACKCHANNEL_PHRASES:
        return False
    if min_chars > 0 and len(text) < min_chars:
        return False
    return True


def load_and_normalize_stream(
    entry: Dict[str, Any],
    dataset_loader: Optional[Callable[..., Any]] = None,
) -> Any:
    """Load a streaming HF dataset, filter if configured, and normalize schema to {'text': str}."""
    loader = dataset_loader if dataset_loader is not None else load_dataset
    name = entry["name"]
    split = entry["split"]
    text_col = entry["text_column"]
    lang = entry.get("lang")
    min_chars = entry.get("min_chars")
    data_files = entry.get("data_files")

    if dataset_loader is None and lang is not None and data_files is None:
        safe_name = name.replace("/", "__").replace("\\", "__")
        min_len = int(min_chars) if min_chars is not None else 0
        cache_file = Path("outputs/stream_cache") / f"{safe_name}_{split}_{lang}_min{min_len}.json"
        if cache_file.is_file():
            cached_texts: List[str] = json.loads(cache_file.read_text(encoding="utf-8"))
            print(
                f"[stream_loader] Loaded {len(cached_texts)} cached '{name}' docs (lang={lang}) from {cache_file}",
                flush=True,
            )
        else:
            print(
                f"[stream_loader] Materializing filtered '{name}' (lang={lang}, min_chars={min_len}) once...",
                flush=True,
            )
            raw_ds = load_dataset(name, split=split, streaming=True)
            cached_texts = []
            for row in raw_ds:
                if is_valid_filtered_row(row, text_col=text_col, lang=lang, min_chars=min_len):
                    if text_col in ("conversations", "utterances") or isinstance(row.get(text_col), list):
                        txt = format_dialogue_session(row, text_col)
                    else:
                        txt = str(row.get(text_col) or "").strip()
                    if txt:
                        cached_texts.append(txt)
            if not cached_texts:
                raise ValueError(f"No rows matched lang={lang!r} in '{name}'")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cached_texts, ensure_ascii=False), encoding="utf-8")
            print(
                f"[stream_loader] Cached {len(cached_texts)} filtered docs for '{name}' -> {cache_file}",
                flush=True,
            )

        def _cached_gen(texts: List[str]) -> Iterable[Dict[str, str]]:
            for t in texts:
                yield {"text": t}

        return IterableDataset.from_generator(_cached_gen, gen_kwargs={"texts": cached_texts})

    try:
        if data_files is not None:
            ds = loader(name, data_files=data_files, split=split, streaming=True)
        else:
            ds = loader(name, split=split, streaming=True)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" in str(exc) and name == "nu-dialogue/real-persona-chat":
            name = "JINIAC/real-persona-chat"
            text_col = "conversations"
            ds = loader(name, split=split, streaming=True)
        else:
            raise

    col_names = getattr(ds, "column_names", None)
    if col_names is not None and text_col not in col_names:
        raise KeyError(f"Column '{text_col}' not found in '{name}' (available: {list(col_names)})")

    # Peek first row to verify stream readability and column presence when column_names is None
    first_row = next(iter(ds))
    if not isinstance(first_row, dict) or text_col not in first_row:
        avail = list(first_row.keys()) if isinstance(first_row, dict) else type(first_row)
        raise KeyError(f"Column '{text_col}' not found in '{name}' (available: {avail})")

    if lang is not None or min_chars is not None:
        min_len = int(min_chars) if min_chars is not None else 0
        ds = ds.filter(
            lambda row, col=text_col, target_lang=lang, threshold=min_len: is_valid_filtered_row(
                row, text_col=col, lang=target_lang, min_chars=threshold
            )
        )

    if text_col in ("conversations", "utterances") or isinstance(first_row.get(text_col), list):
        ds = ds.map(lambda row, col=text_col: {"text": format_dialogue_session(row, col)})
        if hasattr(ds, "select_columns"):
            ds = ds.select_columns(["text"])
    elif hasattr(ds, "select_columns"):
        ds = ds.select_columns([text_col])
        if text_col != "text" and hasattr(ds, "rename_column"):
            ds = ds.rename_column(text_col, "text")
    elif text_col != "text" and hasattr(ds, "map"):
        ds = ds.map(lambda row, col=text_col: {"text": row.get(col) or ""})

    return ds


def build_interleaved_stream(
    cfg: Dict[str, Any],
    dataset_loader: Optional[Callable[..., Any]] = None,
) -> Any:
    """Build an interleaved streaming dataset from config, with automatic fallback."""
    ds_cfg = cfg.get("data") or cfg.get("dataset")
    if not ds_cfg:
        raise KeyError("Config must contain 'data' or 'dataset' section.")

    entries = resolve_dataset_entries(ds_cfg)
    seed = int(cfg.get("seed", 42))

    loaded_streams: List[Any] = []
    loaded_probs: List[float] = []
    for entry in entries:
        try:
            stream = load_and_normalize_stream(entry, dataset_loader=dataset_loader)
            loaded_streams.append(stream)
            loaded_probs.append(max(float(entry["prob"]), 0.0))
        except Exception as exc:
            print(f"[dataset] Warning: failed to load '{entry['name']}' ({exc}); skipping.")

    if not loaded_streams:
        print("[dataset] Warning: all configured datasets failed; attempting public Japanese fallbacks.")
        for fb in FALLBACK_DATASETS:
            try:
                stream = load_and_normalize_stream(fb, dataset_loader=dataset_loader)
                loaded_streams.append(stream)
                loaded_probs.append(float(fb["prob"]))
                print(f"[dataset] Fallback loaded: '{fb['name']}'")
                break
            except Exception as exc:
                print(f"[dataset] Warning: fallback '{fb['name']}' failed ({exc}).")

    if not loaded_streams:
        raise RuntimeError("Failed to load any configured or fallback Japanese dataset.")

    if len(loaded_streams) == 1:
        return loaded_streams[0]

    total_prob = sum(loaded_probs)
    if total_prob <= 0:
        probs = [1.0 / len(loaded_streams)] * len(loaded_streams)
    else:
        probs = [p / total_prob for p in loaded_probs]

    return interleave_datasets(
        loaded_streams,
        probabilities=probs,
        seed=seed,
        stopping_strategy="all_exhausted",
    )


def stream_texts(
    cfg: Dict[str, Any],
    dataset_loader: Optional[Callable[..., Any]] = None,
) -> Tuple[List[str], Iterable[str]]:
    """Split a mixed streaming dataset into deterministic validation texts and a training generator."""
    ds_cfg = cfg.get("data") or cfg.get("dataset")
    if not ds_cfg:
        raise KeyError("Config must contain 'data' or 'dataset' section.")

    ds = build_interleaved_stream(cfg, dataset_loader=dataset_loader)
    max_chars = int(ds_cfg.get("max_chars_per_doc", 1200))
    val_count = int(ds_cfg.get("val_samples", 64))
    skip_count = int(ds_cfg.get("skip_train_samples", 200))

    val_texts: List[str] = []
    iterator = iter(ds)
    while len(val_texts) < val_count:
        row = next(iterator, None)
        if row is None:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 80:
            val_texts.append(txt[:max_chars])

    skipped = 0
    while skipped < skip_count:
        if next(iterator, None) is None:
            break
        skipped += 1

    def _train_gen() -> Iterable[str]:
        for row in iterator:
            txt = (row.get("text") or "").strip()
            if len(txt) >= 80:
                yield txt[:max_chars]

    return val_texts, _train_gen()
