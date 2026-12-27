from pathlib import Path

import pytest

from scripts.gen_training_data import summarize


def test_repeated_text_and_repeated_ids_are_separate():
    assert summarize(Path(__file__).parent / "fixtures" / "comments.csv") == {
        "rows": 5,
        "distinct_ids": 4,
        "missing_ids": 0,
        "duplicate_id_rows": 1,
        "repeated_text_rows": 1,
        "empty_comments": 0,
        "multiline_comments": 1,
    }


def test_empty_fields_are_counted_separately(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("\ufeffComment ID,Comment\n,\n, \n")
    counts = summarize(path)
    assert counts["empty_comments"] == counts["missing_ids"] == 2
    assert counts["duplicate_id_rows"] == counts["repeated_text_rows"] == 0


@pytest.mark.parametrize("data", ["Comment\n", "Comment ID,Comment\n1,extra,field\n"])
def test_malformed_exports_are_rejected(tmp_path, data):
    path = tmp_path / "invalid.csv"
    path.write_text(data)
    with pytest.raises(ValueError):
        summarize(path)
