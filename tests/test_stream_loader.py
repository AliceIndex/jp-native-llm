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


def test_stream_loader_oasst2_filtering_and_real_persona_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data import stream_loader

    oasst_rows = [
        {"text": "これは十分な長さを持つ日本語の質問と回答のテスト文です。", "lang": "ja"},
        {"text": "This is an English message that must be filtered out.", "lang": "en"},
        {"text": "はい", "lang": "ja"},
        {"text": "ありがとう！", "lang": "ja"},
        {"text": "短い", "lang": "ja"},
        {"text": "了解です。", "lang": "ja"},
        {"text": "二つ目の有効な日本語メッセージで、長さが二十文字以上あります。", "lang": "ja"},
    ]
    jiniac_rows = [
        {
            "conversations": [
                {"from": "user", "value": "あなたはチャットボットです。\n\nこんにちは！"},
                {"from": "assistant", "value": "こんにちは、今日はいい天気ですね。"},
            ]
        }
    ]

    def fake_loader(name: str, split: str = "train", streaming: bool = True) -> IterableDataset:
        assert streaming is True
        if name == "OpenAssistant/oasst2":
            return _make_mock_iterable(oasst_rows)
        if name == "nu-dialogue/real-persona-chat":
            raise RuntimeError("Dataset scripts are no longer supported, please use parquet")
        if name == "JINIAC/real-persona-chat":
            return _make_mock_iterable(jiniac_rows)
        raise AssertionError(f"Unexpected dataset {name}")

    oasst_ds = stream_loader.load_and_normalize_stream(
        {
            "name": "OpenAssistant/oasst2",
            "split": "train",
            "text_column": "text",
            "prob": 0.1,
            "lang": "ja",
            "min_chars": 20,
        },
        dataset_loader=fake_loader,
    )
    oasst_out = list(oasst_ds)
    assert len(oasst_out) == 2
    assert all(list(row.keys()) == ["text"] for row in oasst_out)
    assert oasst_out[0]["text"].startswith("これは十分な長さを持つ日本語")
    assert oasst_out[1]["text"].startswith("二つ目の有効な日本語メッセージ")

    persona_ds = stream_loader.load_and_normalize_stream(
        {
            "name": "nu-dialogue/real-persona-chat",
            "split": "train",
            "text_column": "utterances",
            "prob": 0.25,
        },
        dataset_loader=fake_loader,
    )
    persona_out = list(persona_ds)
    assert persona_out == [{"text": "こんにちは！\nこんにちは、今日はいい天気ですね。"}]


def test_stream_loader_v2_five_corpus_mix_all_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data import stream_loader

    captured_kwargs: Dict[str, Any] = {}

    def fake_interleave(datasets_list: List[Any], **kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return datasets_list[0]

    monkeypatch.setattr(stream_loader, "interleave_datasets", fake_interleave)

    mapping = {
        "izumi-lab/wikipedia-ja-20230720": [{"text": _long_text("WIKI", i)} for i in range(3)],
        "izumi-lab/wikinews-ja-20230728": [{"text": _long_text("NEWS", i)} for i in range(3)],
        "nu-dialogue/real-persona-chat": [
            {"utterances": [{"text": "こんにちは、今日の調子はどうですか？"}, {"text": "元気ですよ！"}]}
        ],
        "OpenAssistant/oasst2": [
            {"text": _long_text("OASST", i), "lang": "ja"} for i in range(3)
        ],
        "globis-university/aozorabunko-clean": [{"text": _long_text("AOZORA", i)} for i in range(3)],
    }

    def fake_loader(name: str, split: str = "train", streaming: bool = True) -> IterableDataset:
        return _make_mock_iterable(mapping[name])

    cfg = {"seed": 42, "data": {"datasets": stream_loader.DEFAULT_V2_DATASETS}}
    stream_loader.build_interleaved_stream(cfg, dataset_loader=fake_loader)

    assert captured_kwargs["stopping_strategy"] == "all_exhausted"
    assert captured_kwargs["seed"] == 42
    assert captured_kwargs["probabilities"] == pytest.approx([0.35, 0.15, 0.25, 0.10, 0.15])
