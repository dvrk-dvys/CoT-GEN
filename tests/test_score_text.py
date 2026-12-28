"""The non-TikTok scorer shares the experiment formulas and keeps labels private."""

import sys

import polars as pl
import pytest

pytest.importorskip("numpy")
from cot_gen.data.information import FEATURES, FusionFeatures, information_batch
from cot_gen.schemas import Example
from scripts.score_text import main, read, score


def test_plain_csv_with_linebreaks_and_no_targets(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text('id,body\n001,"a\nb"\n002,a\n003,""\n')
    frame = score(read(source), text_column="body", id_column="id")
    assert frame["sentence_id"].to_list() == ["001", "002", "003"]
    assert frame["word_count"].to_list() == [2, 1, 0]
    assert frame["entropy"].to_list() == [1, 0, 0]
    assert frame["perplexity"][-1] == 1
    assert "body" not in frame.columns
    assert frame["aspects"].to_list() == [[], [], []]


def test_generic_groups_and_holdout():
    frame = pl.DataFrame(
        dict(
            text=["a b", "a b", "a a a", "b b b", "c"],
            group=["g", "g", "h", "g", "g"],
            split=["train", "validation", "train", "test", "excluded"],
        )
    )
    result = score(frame, group_column="group")
    assert len(result) == 4
    assert result["surprisal"][0] == 0  # Empty reference has only the unknown bucket.
    assert result["surprisal"][1] > 0
    assert result.head(2).equals(score(frame.head(2), group_column="group"))
    with pytest.raises(ValueError, match="No training reference"):
        score(frame.slice(1, 1), group_column="group")
    with pytest.raises(ValueError, match="Duplicate"):
        score(frame.with_columns(sentence_id=pl.lit("same")), group_column="group")


def test_semeval_matches_training_and_preserves_occurrences():
    def row(sid, split, text):
        return Example(
            sentence_id=sid,
            source="fixture",
            split=split,
            text=text,
            aspects=[
                dict(aspect_id=i, term="a", start=i, end=i + 1, implicit=False, polarity="neutral")
                for i, ch in enumerate(text)
                if ch == "a"
            ],
        )

    training = [
        row("Laptops:train:1", "train", "b a b a"),
        row("Laptops:train:2", "train", "b"),
        row("Restaurants:train:1", "train", "a a"),
    ]
    validation = [row("Laptops:train:3", "validation", "a b a")]
    docs = training + validation
    output = score(pl.DataFrame([r.model_dump() for r in docs]), semeval14=True)
    batch = information_batch(training, validation)
    fitted = FusionFeatures("information").fit(training)
    for r, values in zip(docs, output.to_dicts(), strict=True):
        assert values["reference"] == r.sentence_id.partition(":")[0]
        for a, target in zip(r.aspects, values["aspects"], strict=True):
            actual = tuple(values[k] for k in FEATURES[:-1]) + (target["aspect_surprisal"],)
            assert target["aspect_id"] == a.aspect_id
            assert actual == batch.scores[r.sentence_id, a.start, a.end]
            assert actual == fitted.raw(r.text, a, r.sentence_id, exclude=r.split == "train")[2:]
    first, second = output.to_dicts()[-1]["aspects"]
    assert first["aspect_surprisal"] != second["aspect_surprisal"]


def test_cli_jsonl_one_new_output(tmp_path, monkeypatch):
    source = tmp_path / "a.jsonl"
    source.write_text('{"text":"a b","aspects":[{"term":"b","start":2,"end":3}]}\n')
    output = tmp_path / "scores.parquet"
    monkeypatch.setattr(
        sys, "argv", ["score_text", "--input", str(source), "--output", str(output)]
    )
    main()
    assert pl.read_parquet(output).height == 1
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        main()
    assert output.read_bytes() == before
    with pytest.raises(ValueError, match="offsets"):
        score(pl.DataFrame([dict(text="abc", aspects=[dict(start=0, end=1, term="b")])]))
