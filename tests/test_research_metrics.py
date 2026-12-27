"""Small, offline checks independent of the historical Spark definitions."""

import math
from collections import Counter

import polars as pl
import pytest

from scripts.gen_training_data import GenDataset as Generator


def comments(texts, times=None):
    return pl.DataFrame(
        {
            "sentence_id": [str(i) for i in range(len(texts))],
            "parent_id": [""] + ["0"] * (len(texts) - 1),
            "text": texts,
            "Comment Time": times or ["01/01/2025, 00:00:00"] * len(texts),
        }
    )


def reference_probability(texts, x, y, z):
    """Independently rebuild the reference corpus, resetting history for every comment."""
    uni, bi, tri = Counter(), Counter(), Counter()
    for text in texts:
        words = ["", ""] + text.lower().split()
        for a, b, c in zip(words, words[1:], words[2:]):
            uni[c] += 1
            bi[b, c] += 1
            tri[a, b, c] += 1
    p1 = (uni[z] + 1) / (sum(uni.values()) + len(uni) + 1)
    p2 = (bi[y, z] + 4 * p1) / (sum(n for (b, _), n in bi.items() if b == y) + 4)
    return (tri[x, y, z] + 4 * p2) / (
        sum(n for (a, b, _), n in tri.items() if (a, b) == (x, y)) + 4
    )


def test_all_occurrences_removed_from_counts_and_vocabulary():
    texts = ["a b c a b c", "b c a", "c", "a b", "only only", ""]
    data = comments(texts)
    predictions = Generator.calc_leave_one_out_surprisal(Generator.prediction_tokens(data))
    for row in predictions.iter_rows(named=True):
        i = int(row["sentence_id"])
        others = texts[:i] + texts[i + 1 :]
        p = reference_probability(others, row["x"], row["y"], row["z"])
        assert row["bits"] == pytest.approx(-math.log2(p))
        assert 0 < row["probability"] < 1
        if row["start"] == 0:
            assert row["x"] == row["y"] == ""
    solo = Generator.calc_leave_one_out_surprisal(Generator.prediction_tokens(comments(["alone"])))
    assert solo["bits"].item() is None


def test_history_is_strictly_earlier_even_with_ties_and_missing_times(monkeypatch):
    earlier = "31/12/2024, 23:59:59"
    later = "01/01/2025, 00:00:00"
    data = comments(["a", "a", "b", "a c", "x"], [later, earlier, earlier, later, ""])
    t = Generator.prediction_tokens(data)
    scores = Generator.calc_chronological_surprisal(t).sort("sentence_id")
    assert scores["earlier_token_count"].to_list() == [2, 0, 0, 2]
    assert scores["chronological_surprisal"][0] == pytest.approx(
        -math.log2(reference_probability(["a", "b"], "", "", "a"))
    )
    assert scores["chronological_surprisal"][1] is None
    np = pytest.importorskip("numpy")

    def embeddings(texts):
        return np.array([[0.0, 1.0] if text == "b" else [1.0, 0.0] for text in texts])

    monkeypatch.setattr(Generator, "sentence_embeddings", staticmethod(embeddings))
    dated = data.join(t.select("sentence_id", "published").unique(), on="sentence_id")
    result = Generator.calc_semantic_novelty(dated)
    assert result["nearest_earlier_id"].to_list() == ["1", "1"]
    assert result["semantic_novelty"].to_list() == [0, 0]


def test_pairs_and_exact_occurrence_costs():
    aspects = pl.DataFrame(
        {
            "sentence_id": ["0", "0", "0", "1", "1"],
            "aspect_id": [0, 1, 2, 0, 1],
            "term": ["Screen", "screen", "battery", "battery", "screen"],
            "start": [2, 10, 17, 0, 8],
            "end": [8, 16, 24, 7, 14],
        }
    )
    tokens = Generator.prediction_tokens(comments(["🙂 Screen\n screen battery", "battery screen"]))
    tokens = tokens.with_columns(bits=pl.Series([6.0, 5.0, 4.0, 3.0, 2.0, 1.0]))
    costs = Generator.calc_aspect_surprisal(aspects, tokens).sort("sentence_id", "aspect_id")
    assert costs["aspect_surprisal"].to_list() == [5.0, 4.0, 3.0, 2.0, 1.0]
    pairs = Generator.calc_aspect_cooccurrence_mi(aspects, 4)
    assert pairs["cooccurrence_count"].item() == 2
    assert pairs["aspect_cooccurrence_mi"].item() == pytest.approx(1.0)
    assert Generator.calc_aspect_cooccurrence_mi(aspects, 2)["aspect_cooccurrence_mi"].item() == 0


def test_corrected_scores_side_by_side_and_order_independent(tmp_path):
    data = comments(["a b", "c d", "a b", "one", "a a a", ""])
    contexts = Generator.construct_comment_contexts(data)
    for frame in (data, contexts):
        name = "comments" if frame is data else "comment_contexts"
        frame.write_parquet(tmp_path / f"{name}.parquet")
    Generator.write_research_metrics(tmp_path, annotated=False)
    scores = pl.read_parquet(tmp_path / "predictive_scores.parquet").sort("sentence_id")
    assert scores["normalized_entropy"].to_list() == [1, 1, 1, 0, 0, None]
    assert scores["mean_pmi"][1] == pytest.approx(math.log2(5))
    assert scores["mean_pmi"][3] is None
    assert scores["predictive_surprisal"][3] > 0
    assert scores["predictive_surprisal"][5] is None
    threads = pl.read_parquet(tmp_path / "predictive_contexts.parquet")
    for row in threads.join(scores, on="sentence_id").iter_rows(named=True):
        assert row["contextual_information_difference"] == pytest.approx(
            row["predictive_surprisal"] - row["contextual_predictive_surprisal"]
        )
    data.reverse().write_parquet(tmp_path / "comments.parquet")
    Generator.write_research_metrics(tmp_path, annotated=False)
    reversed_scores = pl.read_parquet(tmp_path / "predictive_scores.parquet").sort("sentence_id")
    assert scores["predictive_surprisal"].equals(reversed_scores["predictive_surprisal"])
