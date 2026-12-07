"""Unit tests for mixed-corpus streaming loader and config backward compatibility."""

from typing import Any, Dict, List
from datasets import IterableDataset
import pytest

from scripts import train_compare


def _make_mock_iterable(rows: List[Dict[str, Any]]) -> IterableDataset:
    def _gen():
        for r in rows:
            yield r

    return IterableDataset.from_generator(_gen)


def _long_text(prefix: str, idx: int) -> str:
    return f"{prefix}_{idx}_" + ("これは日本語のテスト文章です。敬語や授受動詞も含まれます。" * 4)


def test_interleaved_stream_mixing_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    wiki_rows = [{"curid": i, "text": _long_text("WIKI", i)} for i in range(40)]
    aozora_rows = [{"body": _long_text("AOZORA", i), "meta": "x"} for i in range(40)]
    news_rows = [{"text": _long_text("NEWS", i), "url": "u"} for i in range(40)]

    mapping = {
        "ds/wiki": wiki_rows,
        "ds/aozora": aozora_rows,
        "ds/news": news_rows,
    }

    def fake_load_dataset(name: str, split: str = "train", streaming: bool = True) -> IterableDataset:
        assert streaming is True
        return _make_mock_iterable(mapping[name])

    monkeypatch.setattr(train_compare, "load_dataset", fake_load_dataset)

    cfg = {
        "seed": 42,
        "data": {
            "datasets": [
                {"name": "ds/wiki", "split": "train", "text_column": "text", "prob": 0.5},
                {"name": "ds/aozora", "split": "train", "text_column": "body", "prob": 0.35},
                {"name": "ds/news", "split": "train", "text_column": "text", "prob": 0.15},
            ],
            "val_samples": 10,
            "skip_train_samples": 5,
            "max_chars_per_doc": 200,
        },
    }

    val_a, train_a = train_compare.stream_texts(cfg)
    val_b, _ = train_compare.stream_texts(cfg)

    # Identical validation texts for fair Baseline vs Proposed comparison
    assert val_a == val_b
    assert len(val_a) == 10
    assert all(len(t) <= 200 for t in val_a)

    train_docs = [next(iter([x])) for _, x in zip(range(20), train_a)]
    combined = val_a + train_docs
    assert any(t.startswith("WIKI_") for t in combined)
    assert any(t.startswith("AOZORA_") for t in combined)


def test_legacy_single_dataset_config_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"content": _long_text("LEGACY", i)} for i in range(15)]

    def fake_load_dataset(name: str, split: str = "train", streaming: bool = True) -> IterableDataset:
        assert name == "legacy/jp-wiki"
        return _make_mock_iterable(rows)

    monkeypatch.setattr(train_compare, "load_dataset", fake_load_dataset)

    cfg = {
        "seed": 42,
        "dataset": {
            "dataset_name": "legacy/jp-wiki",
            "split": "train",
            "text_column": "content",
            "val_samples": 3,
            "skip_train_samples": 2,
            "max_chars_per_doc": 120,
        },
    }

    val_texts, train_stream = train_compare.stream_texts(cfg)
    assert len(val_texts) == 3
    assert val_texts[0].startswith("LEGACY_0_")
    first_train = next(iter(train_stream))
    assert first_train.startswith("LEGACY_5_")


def test_partial_and_full_fallback_on_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    good_rows = [{"text": _long_text("GOOD", i)} for i in range(20)]
    fb_rows = [{"text": _long_text("FALLBACK", i)} for i in range(20)]

    def fake_load_dataset(name: str, split: str = "train", streaming: bool = True) -> IterableDataset:
        if name == "broken/ds":
            raise ConnectionError("404 not found")
        if name == "badcol/ds":
            return _make_mock_iterable([{"wrong_col": "abc"}])
        if name == "good/ds":
            return _make_mock_iterable(good_rows)
        if name == "izumi-lab/wikipedia-ja-20230720":
            return _make_mock_iterable(fb_rows)
        raise RuntimeError(f"Unexpected dataset {name}")

    monkeypatch.setattr(train_compare, "load_dataset", fake_load_dataset)

    # Case 1: One broken + one missing column + one valid -> skips broken ones and uses valid
    cfg_partial = {
        "seed": 42,
        "data": {
            "datasets": [
                {"name": "broken/ds", "text_column": "text", "prob": 0.4},
                {"name": "badcol/ds", "text_column": "text", "prob": 0.3},
                {"name": "good/ds", "text_column": "text", "prob": 0.3},
            ],
            "val_samples": 4,
            "skip_train_samples": 0,
            "max_chars_per_doc": 120,
        },
    }
    val_partial, _ = train_compare.stream_texts(cfg_partial)
    assert len(val_partial) == 4
    assert all(t.startswith("GOOD_") for t in val_partial)

    # Case 2: All configured datasets fail -> falls back to public Japanese fallback dataset
    cfg_all_bad = {
        "seed": 42,
        "data": {
            "datasets": [
                {"name": "broken/ds", "text_column": "text", "prob": 1.0},
            ],
            "val_samples": 4,
            "skip_train_samples": 0,
            "max_chars_per_doc": 120,
        },
    }
    val_fb, _ = train_compare.stream_texts(cfg_all_bad)
    assert len(val_fb) == 4
    assert all(t.startswith("FALLBACK_") for t in val_fb)
