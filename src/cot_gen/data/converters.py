"""One-time imports. Only this module needs to know what an XML file is."""

import ast
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import polars as pl

from cot_gen.schemas import SCHEMA, Aspect, Example


def semeval(root: Path):
    records = []
    for domain in ("Laptops", "Restaurants"):
        for split, suffix in (("train", "Train_v2"), ("test", "Test_Gold")):
            path = root / domain.lower() / f"{domain}_{suffix}_Implicit_Labeled.xml"
            for sentence in ET.parse(path).getroot().findall("sentence"):
                aspects = []
                for idx, tag in enumerate(sentence.findall("aspectTerms/aspectTerm")):
                    a = tag.attrib
                    polarity = a["polarity"]
                    implicit = (
                        None
                        if polarity == "conflict"
                        else {"True": True, "False": False}[a["implicit_sentiment"]]
                    )
                    aspects.append(
                        Aspect(
                            aspect_id=idx,
                            term=a["term"],
                            start=int(a["from"]),
                            end=int(a["to"]),
                            polarity=polarity,
                            implicit=implicit,
                            opinion_words=a.get("opinion_words"),
                        )
                    )
                records.append(
                    Example(
                        sentence_id=f"{domain}:{split}:{sentence.attrib['id']}",
                        text=sentence.findtext("text"),
                        source=path.name,
                        split=split,
                        aspects=aspects,
                    )
                )
    # Keep official test sets intact, quarantining matching training examples.
    held_out = {r.text for r in records if r.split == "test"}
    for r in records:
        if r.split == "train":
            if r.text in held_out:
                r.split = "excluded"
            elif int(hashlib.sha256(r.text.encode()).hexdigest(), 16) % 10 == 0:
                r.split = "validation"
    return records


def acos_example(row, split, index):
    """NEUDM/acos. Keep the original quads, including unmentioned targets."""
    (text,) = row["input"]
    quads = row["output"]
    if isinstance(quads, str):
        quads = ast.literal_eval(quads)
    mentions = {}
    ambiguous = False
    for term, _category, polarity, opinion in quads:
        if term.upper() == "NULL":
            continue
        matches = list(re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I))
        if len(matches) != 1:
            ambiguous = True
            continue
        start, end = matches[0].span()
        k = (start, end)
        old = mentions.get(k)
        label = polarity if not old or old.polarity == polarity else "conflict"
        mentions[k] = Aspect(
            start=start,
            end=end,
            aspect_id=old.aspect_id if old else len(mentions),
            term=text[start:end],
            polarity=label,
            implicit=None,
            opinion_words=None if opinion.upper() == "NULL" else opinion,
        )
    spans = sorted(mentions)
    overlaps = any(a[1] > b[0] for a, b in zip(spans, spans[1:]))
    return Example(
        sentence_id=f"acos:{split}:{index}",
        source="NEUDM/acos",
        split="excluded" if ambiguous or overlaps else split,
        text=text,
        aspects=[] if overlaps else list(mentions.values()),
        original_annotations=json.dumps(quads),
    )


ACOS_REVISION = "e07d280765f34629c063116b740ccd29268dbba1"


def fetch_acos(root: Path):
    directory = root / "Generation"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev", "test"):
        path = directory / f"{name}.jsonl"
        if path.exists():
            continue
        url = f"https://huggingface.co/datasets/NEUDM/acos/resolve/{ACOS_REVISION}/Generation/{path.name}"
        tmp = path.with_suffix(".tmp")
        with urlopen(url, timeout=60) as source, tmp.open("wb") as target:
            shutil.copyfileobj(source, target)
        tmp.replace(path)


def acos(root: Path):
    result = []
    for split in ("train", "validation", "test"):
        path = root / f"{split}.parquet"
        raw = root / "Generation" / ("dev.jsonl" if split == "validation" else f"{split}.jsonl")
        if raw.exists():
            rows = (
                json.loads(line)
                for line in raw.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        elif path.exists():
            rows = pl.read_parquet(path).iter_rows(named=True)
        else:
            rows = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        result.extend(acos_example(row, split, i) for i, row in enumerate(rows))
    held_out = set()
    for split in ("test", "validation", "train"):
        rows = [r for r in result if r.split == split]
        for r in rows:
            if r.text in held_out:
                r.split = "excluded"
        held_out.update(r.text for r in rows)
    return result


def write_dataset(records, path):
    if not records or len({r.sentence_id for r in records}) != len(records):
        raise ValueError("Expected examples with unique sentence IDs")
    table = pl.DataFrame([r.model_dump() for r in records], schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    table.write_parquet(tmp)
    if not pl.read_parquet(tmp).equals(table):
        raise ValueError("Parquet round trip failed")
    tmp.replace(path)
    return (
        table.group_by("split")
        .agg(pl.len().alias("sentences"), pl.col("aspects").list.len().sum().alias("aspects"))
        .sort("split")
    )
