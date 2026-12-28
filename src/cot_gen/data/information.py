"""Split-safe information features for the frozen encoder experiment.

Count within comment boundaries. The reference corpus for each video or review domain contains
only training comments. Remove the entire scored comment when training.
"""

from dataclasses import dataclass

import numpy as np

from cot_gen.data.collate import Batch, collate_fn
from cot_gen.data.text_metrics import FEATURES, Counts, occurrence_scores, tokens
from cot_gen.data.text_metrics import entropy as entropy
from cot_gen.data.text_metrics import mean_pmi as mean_pmi
from cot_gen.data.text_metrics import surprisal as surprisal


def section(record):
    group, sep, _ = record.sentence_id.partition(":")
    if not sep or not (group.isdigit() or group in {"Laptops", "Restaurants"}):
        raise ValueError("Expected a TikTok video or SemEval domain prefix")
    return group


@dataclass
class InformationBatch(Batch):
    # Keep one vector per occurrence. Two identical terms can have different surprise.
    scores: dict[tuple[str, int, int], tuple[float, ...]]


def information_batch(training, validation):
    if any(r.split != "validation" for r in validation):
        raise ValueError("Expected validation records")
    records = collate_fn([*training, *validation]).examples
    references = {}
    for record in training:
        if record.split != "train":
            raise ValueError("Only training comments can estimate probabilities")
        references.setdefault(section(record), Counts()).update(
            [m.group().lower() for m in tokens(record.text)], 1
        )

    scores = {}
    for record in records:
        if not record.aspects:
            continue
        spans = tokens(record.text)
        words = [m.group().lower() for m in spans]
        if section(record) not in references:
            raise ValueError("No training reference for this group")
        ref = references[section(record)]
        if record.split == "train":
            ref.update(words, -1)
        for a, values in zip(
            record.aspects, occurrence_scores(ref, spans, words, record.aspects), strict=True
        ):
            scores[record.sentence_id, a.start, a.end] = values
        if record.split == "train":
            ref.update(words, 1)
    return InformationBatch(records, scores)


COLUMNS = ("comment_length", "aspect_length", *FEATURES)


def feature_names(spec):
    """The length controls remain enabled in every metric ablation."""
    if spec == "none":
        return ()
    if spec == "lengths":
        return COLUMNS[:2]
    if spec == "information":
        return COLUMNS
    selected = spec.split(",")
    if len(set(selected)) != len(selected) or not set(selected).issubset(FEATURES):
        raise ValueError(
            f"Choose none, lengths, information or comma-separated names from {FEATURES}"
        )
    return (*COLUMNS[:2], *(name for name in FEATURES if name in selected))


def word_key(word):
    # Store counts keyed by digest rather than storing the source comments.
    import hashlib

    return hashlib.sha256(word.lower().encode()).hexdigest()


class FusionFeatures:
    """One train-only reference per video or review domain. Score new spans from raw character offsets."""

    def __init__(self, spec):
        self.spec = spec
        self.names = feature_names(spec)
        self.references = {}
        self.cache = {}

    def fit(self, records):
        self.references.clear()
        self.cache.clear()
        for r in records:
            if r.split != "train":
                raise ValueError("Feature fitting requires the training split")
            if len(self.names) > 2:
                ref = self.references.setdefault(section(r), Counts())
                ref.update([word_key(w) for w in r.text.split()], 1)
        rows = []
        for r in records:
            for a in r.aspects:
                if a.polarity != "conflict":
                    values = self.raw(r.text, a, r.sentence_id, exclude=True)
                    self.cache[r.sentence_id, a.start, a.end] = values
                    rows.append(values)
        if not rows:
            raise ValueError("No classified training targets for normalization")
        self.mean = np.mean(rows, axis=0)
        scale = np.std(rows, axis=0)
        self.scale = np.where(scale > 1e-10, scale, 1.0)
        return self

    def raw(self, text, span, sid, exclude=False):
        lengths = (len(text.split()), len(text[span.start : span.end].split()))
        if len(self.names) == 2:
            return (*lengths, 0.0, 0.0, 0.0, 0.0, 0.0)
        group = sid.partition(":")[0]
        if group not in self.references:
            raise ValueError(
                "Supply a known training video ID or SemEval domain with --section-id for information features"
            )
        ref = self.references[group]
        matches = tokens(text)
        words = [word_key(m.group()) for m in matches]
        if exclude:
            ref.update(words, -1)
        try:
            values = occurrence_scores(ref, matches, words, [span])[0]
            return (*lengths, *values)
        finally:
            if exclude:
                ref.update(words, 1)

    def vector(self, text, span, sid, training=False):
        raw = self.cache[sid, span.start, span.end] if training else self.raw(text, span, sid)
        # Keep identical initial weights and parameter counts across matched runs.
        normalized = (np.asarray(raw) - self.mean) / self.scale
        return [
            v if name in self.names else 0.0 for name, v in zip(COLUMNS, normalized, strict=True)
        ]

    def save(self, path):
        import json

        refs = {
            key: [[list(h), w, n] for (h, w), n in ref.events.items() if n]
            for key, ref in self.references.items()
        }
        path.write_text(
            json.dumps(
                dict(
                    version=1,
                    spec=self.spec,
                    columns=COLUMNS,
                    mean=self.mean.tolist(),
                    scale=self.scale.tolist(),
                    references=refs,
                    architecture="7-32-gelu-concat-128-gelu",
                )
            )
        )

    @classmethod
    def load(cls, path):
        import json

        data = json.loads(path.read_text())
        if data["version"] != 1 or tuple(data["columns"]) != COLUMNS:
            raise ValueError("Incompatible feature checkpoint")
        obj = cls(data["spec"])
        obj.mean = np.array(data["mean"])
        obj.scale = np.array(data["scale"])
        for key, events in data["references"].items():
            ref = obj.references[key] = Counts()
            for history, word, n in events:
                h = tuple(history)
                ref.events[h, word] = n
                ref.histories[h] += n
                if not h:
                    ref.vocab[word] = n
        return obj
