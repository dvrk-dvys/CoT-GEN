"""Portable text statistics. One reference per corpus, one update per document.

Whitespace tokens retain case for entropy. N-grams use lower case, stay inside
documents and back off from two previous tokens to one, then to the unigram.
Only the optional CLI needs a table reader. This module has no project imports.
"""

import math
import re
from collections import Counter

import numpy as np

FEATURES = ("entropy", "normalized_entropy", "mean_pmi", "surprisal", "aspect_surprisal")


def tokens(text):
    return list(re.finditer(r"\S+", text))


class Counts:
    def __init__(self):
        self.events = Counter()
        self.histories = Counter()
        self.vocab = Counter()

    def update(self, words, delta):
        for i, word in enumerate(words):
            self.vocab[word] += delta
            if not self.vocab[word]:
                del self.vocab[word]
            for order in range(min(i, 2) + 1):
                history = tuple(words[i - order : i])
                self.events[history, word] += delta
                self.histories[history] += delta

    def probability(self, history, word):
        """Add half a count per unigram including UNK, then back off with one pseudo-event."""
        p = (self.vocab[word] + 0.5) / (self.histories[()] + 0.5 * (len(self.vocab) + 1))
        for order in range(1, len(history) + 1):
            prefix = history[-order:]
            p = (self.events[prefix, word] + p) / (self.histories[prefix] + 1)
        return p


def entropy(words):
    return -sum((n / len(words)) * math.log2(n / len(words)) for n in Counter(words).values())


def mean_pmi(reference, words):
    """Mean smoothed log ratio of bigram conditional to unigram probability."""
    values = [
        math.log2(reference.probability((x,), y) / reference.probability((), y))
        for x, y in zip(words, words[1:])
    ]
    return sum(values) / len(values) if values else 0.0


def surprisal(reference, words):
    return [
        -math.log2(reference.probability(tuple(words[max(0, i - 2) : i]), word))
        for i, word in enumerate(words)
    ]


def text_scores(reference, spans, words):
    """Return the document scores and aligned per-token prediction costs in bits."""
    h = entropy([m.group() for m in spans])
    normalized = h / math.log2(len(words)) if len(words) > 1 else 0.0
    pmi = mean_pmi(reference, words)
    bits = surprisal(reference, words)
    mean_bits = float(np.mean(bits)) if bits else 0.0
    return (h, normalized, pmi, mean_bits), bits


def aspect_surprisal(spans, bits, start, end):
    """Use the exact character occurrence, even when the phrase repeats."""
    selected = [b for m, b in zip(spans, bits, strict=True) if m.start() < end and m.end() > start]
    if not selected:
        raise ValueError("Aspect does not overlap a token")
    return float(np.mean(selected))


def occurrence_scores(ref, spans, words, aspects):
    common, bits = text_scores(ref, spans, words)
    return [(*common, aspect_surprisal(spans, bits, a.start, a.end)) for a in aspects]
