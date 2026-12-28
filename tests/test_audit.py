from pathlib import Path

import polars as pl
import pytest

from scripts.gen_training_data import summarize
from scripts.inspect_tiktok import export_raw_tiktok


def test_raw_tiktok_preserves_original_rows_and_columns(tmp_path):
    header = "Comment ID,Comment,Reply Count\n"
    (tmp_path / "TTCommentExporter-1-2-comments.csv").write_text(
        header + '001,"first\nline",\n001,again,0\n'
    )
    (tmp_path / "TTCommentExporter-2-1-comments-replies.csv").write_text(header + "002,yes,1\n")
    (tmp_path / "TTCommentExporter-1-2-comments_cleaned.csv").write_text(header + "1,no,0\n")
    output = tmp_path / "raw_tiktok.parquet"
    export_raw_tiktok(tmp_path, output)
    raw = pl.read_parquet(output)
    assert raw.columns == ["Comment ID", "Comment", "Reply Count"]
    assert raw.rows() == [("001", "first\nline", ""), ("001", "again", "0"), ("002", "yes", "1")]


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
