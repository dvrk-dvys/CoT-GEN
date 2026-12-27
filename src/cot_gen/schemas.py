"""Model-independent records. Offsets are Python string indices, end exclusive."""

from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

POLARITIES = ("negative", "neutral", "positive")
VERSION = 1


class Span(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @property
    def key(self):
        return self.start, self.end

    def mark(self, text: str) -> str:
        return (
            text[: self.start]
            + "<target>"
            + text[self.start : self.end]
            + "</target>"
            + text[self.end :]
        )


class Aspect(Span):
    aspect_id: int = Field(ge=0)
    term: str = Field(min_length=1)
    polarity: Literal["negative", "neutral", "positive", "conflict"]
    implicit: bool | None
    opinion_words: str | None = None


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1] = VERSION
    sentence_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    split: Literal["train", "validation", "test", "review", "excluded"]
    text: str
    aspects: list[Aspect]
    original_annotations: str | None = None

    @model_validator(mode="after")
    def check_spans(self):
        last_end = 0
        ids = set()
        for a in sorted(self.aspects, key=lambda a: a.key):
            if (
                a.start < last_end
                or a.end > len(self.text)
                or self.text[a.start : a.end] != a.term
                or a.aspect_id in ids
            ):
                raise ValueError(f"Bad, overlapping or duplicate aspect in {self.sentence_id}")
            last_end = a.end
            ids.add(a.aspect_id)
        return self


class Prediction(Span):
    polarity: Literal["negative", "neutral", "positive"]
    implicit: bool
    implicit_probability: float | None = Field(default=None, ge=0, le=1)
    polarity_probabilities: dict[str, float] | None = None

    @model_validator(mode="after")
    def check_distribution(self):
        p = self.polarity_probabilities
        if p is not None and (
            set(p) != set(POLARITIES)
            or not all(0 <= v <= 1 for v in p.values())
            or abs(sum(p.values()) - 1) > 0.001
        ):
            raise ValueError("Invalid polarity probabilities")
        return self


SCHEMA = {
    "version": pl.Int32,
    "sentence_id": pl.String,
    "source": pl.String,
    "split": pl.String,
    "text": pl.String,
    "aspects": pl.List(
        pl.Struct(
            {
                "start": pl.Int64,
                "end": pl.Int64,
                "aspect_id": pl.Int64,
                "term": pl.String,
                "polarity": pl.String,
                "implicit": pl.Boolean,
                "opinion_words": pl.String,
            }
        )
    ),
    "original_annotations": pl.String,
}
