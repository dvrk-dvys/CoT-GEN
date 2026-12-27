"""Collect ragged targets before any architecture-specific tokenization."""

from dataclasses import dataclass

from cot_gen.schemas import Example, Span


@dataclass
class Batch:
    examples: list[Example]

    @property
    def texts(self):
        return [r.text for r in self.examples]

    @property
    def targets(self):
        return [[Span(start=a.start, end=a.end) for a in r.aspects] for r in self.examples]


def collate_fn(records):
    if not records or len({r.sentence_id for r in records}) != len(records):
        raise ValueError("Expected distinct sentence IDs in batch")
    return Batch(list(records))
