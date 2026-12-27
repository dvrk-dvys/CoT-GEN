from collections import Counter
from pathlib import Path

import polars as pl
import pytest

from cot_gen.data.collate import collate_fn
from cot_gen.data.converters import acos_example, semeval, write_dataset
from cot_gen.data.dataset import AspectDataset
from cot_gen.schemas import Example


def test_full_semeval_round_trip(tmp_path):
    examples = semeval(Path("data"))
    assert len(examples) == 7686
    assert sum(len(e.aspects) for e in examples) == 7839
    assert max(len(e.aspects) for e in examples) == 13
    assert Counter(e.split for e in examples) == {
        "train": 5471,
        "validation": 613,
        "excluded": 2,
        "test": 1600,
    }
    assert all(a.implicit is None for e in examples for a in e.aspects if a.polarity == "conflict")
    path = tmp_path / "test.parquet"
    write_dataset(examples, path)
    assert [Example(**r) for r in pl.read_parquet(path).to_dicts()] == examples
    splits = [
        {e.text for e in AspectDataset(path, split)} for split in ("train", "validation", "test")
    ]
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
    batch = collate_fn([examples[0], next(e for e in examples if not e.aspects)])
    assert [a.key for a in batch.targets[0]] == [(41, 45), (74, 86)]
    assert batch.targets[1] == []
    assert [a.implicit for a in batch.examples[0].aspects] == [True, False]
    with pytest.raises(ValueError):
        collate_fn([examples[0], examples[0]])


def test_acos_missing_and_ambiguous():
    row = {"input": ["screen and screen"], "output": "[['screen','display','positive','good']]"}
    assert acos_example(row, "test", 1).split == "excluded"
    row["input"] = ["a screen"]
    row["output"] = [
        ["screen", "display", "positive", "NULL"],
        ["NULL", "general", "negative", "poor"],
    ]
    e = acos_example(row, "test", 1)
    assert len(e.aspects) == 1 and e.aspects[0].implicit is None
    assert "poor" in e.original_annotations
    row["output"].append(["screen", "price", "negative", "pricey"])
    assert acos_example(row, "test", 1).aspects[0].polarity == "conflict"


def test_acos_dev_split_and_separate_sources(tmp_path):
    import json

    from cot_gen.data.converters import acos

    source = tmp_path / "Generation"
    source.mkdir()
    for name in ("train", "dev", "test"):
        row = {"input": [f"{name} screen"], "output": [["screen", "display", "positive", "NULL"]]}
        (source / f"{name}.jsonl").write_text(json.dumps(row) + "\n")

    semeval_path = tmp_path / "semeval14.parquet"
    write_dataset(semeval(Path("data"))[:1], semeval_path)
    original = semeval_path.read_bytes()
    path = tmp_path / "acos.parquet"
    write_dataset(acos(tmp_path), path)
    assert semeval_path.read_bytes() == original
    assert AspectDataset(path, "validation")[0].text == "dev screen"
    assert pl.read_parquet(path)["source"].unique().to_list() == ["NEUDM/acos"]
    assert AspectDataset(path, "train")[0].aspects[0].implicit is None
