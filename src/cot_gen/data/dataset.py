"""A map-style dataset usable by PyTorch or by the lightweight API client."""

from pathlib import Path

import polars as pl

from cot_gen.schemas import Example


class AspectDataset:
    def __init__(self, path: Path, split: str, limit=None, domain=None):
        frame = pl.read_parquet(path).filter(pl.col("split") == split)
        if domain:
            frame = frame.filter(pl.col("sentence_id").str.starts_with(domain.capitalize() + ":"))
        if limit:
            frame = frame.head(limit)
        if frame.is_empty() or frame["sentence_id"].n_unique() != frame.height:
            raise ValueError(f"{split} must contain unique examples")
        self.examples = [Example.model_validate(r) for r in frame.iter_rows(named=True)]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]
