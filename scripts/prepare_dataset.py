"""Import local annotated datasets into the training contract."""

import argparse
import hashlib
import json
from pathlib import Path

from cot_gen.data.converters import acos, fetch_acos, semeval, write_dataset
from cot_gen.data.dataset import AspectDataset
from cot_gen.schemas import Example


def generated_examples(root: Path) -> list[Example]:
    """Make an experimental split from complete runs, keeping source annotations intact.

    Identical texts can appear under different IDs or in different comment sections.
    Assign a validation bucket by text so repeated wording cannot leak across splits.
    The resulting metrics measure agreement with the annotation source.
    """
    if (root / "manifest.json").is_file():
        runs = [root]
    elif (root / "inputs").is_dir():
        runs = [root / csv.stem for csv in sorted((root / "inputs").glob("*.csv"))]
    else:
        runs = sorted(p.parent for p in root.glob("*/manifest.json"))
    if not runs:
        raise ValueError(f"No generator runs found in {root}")

    records = []
    sources = set()
    supervised = set()
    for run in runs:
        manifest = run / "manifest.json"
        path = run / "examples.parquet"
        if not manifest.is_file() or not path.is_file():
            raise ValueError(f"Missing annotations in {run}. Finish generation first.")
        info = json.loads(manifest.read_text())
        if info["status"] != "complete":
            raise ValueError(f"Incomplete run in {run}")
        examples = AspectDataset(path, "review")
        if len(examples) != info["settings"]["comments"]:
            raise ValueError(f"Incomplete review data in {run}")
        needs_review = {
            json.loads(issue.read_text())["sentence_id"]
            for issue in (run / "annotation_issues").glob("*.json")
        }
        for example in examples:
            excluded = example.sentence_id in needs_review
            sources.add(example.source)
            key = " ".join(example.text.casefold().split()).encode()
            bucket = int(hashlib.sha256(key).hexdigest(), 16) % 10
            example.split = "excluded" if excluded else ("validation" if bucket == 0 else "train")
            example.sentence_id = f"{run.name}:{example.sentence_id}"
            if not excluded and any(a.polarity != "conflict" for a in example.aspects):
                supervised.add(example.split)
            records.append(example)
    if len(sources) != 1:
        raise ValueError("Keep different annotation sources in separate training files")
    if supervised != {"train", "validation"}:
        raise ValueError("Both splits need labeled targets. Supply more annotated comments.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["semeval14", "acos", "generated"], default="semeval14"
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing ACOS splits")
    args = parser.parse_args()
    if args.download:
        if args.dataset != "acos":
            parser.error("--download is only available for ACOS")
        fetch_acos(args.input or Path("artifacts/sources/acos"))
    if args.dataset == "generated":
        if not args.input or not args.output or args.output.exists():
            parser.error("Use --input RUN_DIRECTORY and a new --output PARQUET for generated data")
        try:
            records = generated_examples(args.input)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.dataset == "semeval14":
        records = semeval(args.input or Path("data"))
    else:
        records = acos(args.input or Path("artifacts/sources/acos"))
    path = args.output or Path(f"artifacts/datasets/{args.dataset}.parquet")
    print(path)
    print(write_dataset(records, path))


if __name__ == "__main__":
    main()
