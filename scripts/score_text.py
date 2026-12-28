"""Score documents without an exporter, annotation service, tokenizer model or trainer.

Each row is a whole document. Supply optional split and reference groups to
keep domains separate and avoid learning from held-out text. Output omits text.
"""

import argparse
from pathlib import Path

import polars as pl

from cot_gen.data.text_metrics import FEATURES, Counts, aspect_surprisal, text_scores, tokens

SCHEMA = {
    "sentence_id": pl.String,
    "reference": pl.String,
    "split": pl.String,
    "word_count": pl.Int64,
    **{k: pl.Float64 for k in FEATURES[:-1]},
    "perplexity": pl.Float64,
    "aspects": pl.List(
        pl.Struct(
            {
                "aspect_id": pl.Int64,
                "start": pl.Int64,
                "end": pl.Int64,
                "aspect_surprisal": pl.Float64,
            }
        )
    ),
}


def read(path):
    if path.suffix.lower() == ".csv":
        return pl.read_csv(path, infer_schema=False).fill_null("")
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return pl.read_ndjson(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    raise ValueError("Supply CSV, JSONL or Parquet")


def score(frame, *, text_column="text", id_column=None, group_column=None, semeval14=False):
    """Without splits all rows form one leave-one-document-out sample per group."""
    if id_column is None and "sentence_id" in frame.columns:
        id_column = "sentence_id"
    for column in (text_column, id_column, group_column):
        if column is not None and column not in frame.columns:
            raise ValueError(f"Unknown column {column}")
    if semeval14 and (group_column or not id_column or "split" not in frame.columns):
        raise ValueError("SemEval requires sentence IDs and splits and supplies its own groups")
    references = {}
    records = []
    seen = set()
    for i, row in enumerate(frame.iter_rows(named=True)):
        split = row.get("split", "train")
        if split == "excluded":
            continue
        if split not in ("train", "validation", "test", "review"):
            raise ValueError(f"Unknown split on row {i}")
        sid = row[id_column] if id_column else i
        group = row[group_column] if group_column else "corpus"
        if semeval14:
            group, sep, _ = str(sid).partition(":")
            if not sep or group not in ("Laptops", "Restaurants"):
                raise ValueError("Expected prepared SemEval IDs")
        if sid is None or group is None or not str(sid).strip() or not str(group).strip():
            raise ValueError(f"Missing ID or group on row {i}")
        key = str(group), str(sid)
        if key in seen:
            raise ValueError(f"Duplicate document ID in reference group on row {i}")
        seen.add(key)
        text = row[text_column]
        if not isinstance(text, str):
            raise ValueError(f"Expected text on row {i}")
        if split == "train":
            references.setdefault(key[0], Counts()).update([w.lower() for w in text.split()], 1)
        records.append((*key, split, text, row.get("aspects") or []))

    results = []
    for group, sid, split, text, aspects in records:
        if group not in references:
            raise ValueError(f"No training reference for group {group}")
        ref = references[group]
        spans = tokens(text)
        words = [m.group().lower() for m in spans]
        if split == "train":
            ref.update(words, -1)
        common, bits = text_scores(ref, spans, words)
        if split == "train":
            ref.update(words, 1)
        targets = []
        for idx, a in enumerate(aspects):
            if not isinstance(a, dict):
                raise ValueError("Expected a list of aspect objects with start and end")
            start, end = a.get("start"), a.get("end")
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(text)
                or ("term" in a and text[start:end] != a["term"])
            ):
                raise ValueError(f"Invalid aspect offsets in {sid}")
            targets.append(
                dict(
                    aspect_id=a.get("aspect_id", idx),
                    start=start,
                    end=end,
                    aspect_surprisal=aspect_surprisal(spans, bits, start, end),
                )
            )
        results.append((sid, group, split, len(words), *common, 2 ** common[-1], targets))
    if not results:
        raise ValueError("No documents to score")
    return pl.DataFrame(results, schema=SCHEMA, orient="row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--group-column")
    group.add_argument(
        "--semeval14", action="store_true", help="Group by laptop and restaurant ID prefixes"
    )
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".parquet":
            raise ValueError("Output must be a new .parquet file")
        if args.output.exists():
            raise ValueError("Output already exists. Choose a new path.")
        scores = score(
            read(args.input),
            text_column=args.text_column,
            id_column=args.id_column,
            group_column=args.group_column,
            semeval14=args.semeval14,
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as file:
            scores.write_parquet(file)
        print(
            scores.group_by("reference", "split")
            .agg(pl.len().alias("documents"), pl.col("aspects").list.len().sum().alias("targets"))
            .sort("reference", "split")
        )
        print(args.output)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
