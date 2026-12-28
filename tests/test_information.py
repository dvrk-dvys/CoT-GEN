"""The scored occurrence and validation labels cannot fit the reference model."""

import pytest

pytest.importorskip("numpy")
from cot_gen.data.information import information_batch
from cot_gen.schemas import Aspect, Example


def example(sid, text, split="train"):
    return Example(
        sentence_id=sid,
        text=text,
        split=split,
        source="fixture",
        aspects=[
            Aspect(aspect_id=0, term=text[0], start=0, end=1, implicit=False, polarity="neutral")
        ],
    )


def test_reference_excludes_self_validation_and_other_videos():
    base = example("1:a", "a a b")
    other = example("1:b", "b a")
    test = example("1:c", "a a b", "validation")
    score = information_batch([base, other], []).scores["1:a", 0, 1]
    batch = information_batch([other, example("2:a", "a a b")], [test])
    assert score == batch.scores["1:c", 0, 1]
    assert information_batch([base, other], [test]).scores["1:a", 0, 1] == score
    with pytest.raises(ValueError):
        information_batch([test], [])


def test_repeated_mentions_keep_distinct_surprisal():
    row = example("1:a", "a b a", "validation")
    row.aspects.append(
        Aspect(aspect_id=1, term="a", start=4, end=5, implicit=True, polarity="positive")
    )
    scores = information_batch([example("1:b", "b a b a")], [row]).scores
    assert scores["1:a", 0, 1][:-1] == scores["1:a", 4, 5][:-1]
    assert scores["1:a", 0, 1][-1] != scores["1:a", 4, 5][-1]


def test_feature_transform_and_persistence(tmp_path):
    from cot_gen.data.information import FusionFeatures, feature_names

    train = [example("1:a", "a a b"), example("1:b", "b a"), example("2:c", "a a b")]
    valid = example("1:c", "b b a", "validation")
    scores = information_batch(train, [valid]).scores
    features = FusionFeatures("information").fit(train)
    for r in train:
        assert features.cache[r.sentence_id, 0, 1][2:] == scores[r.sentence_id, 0, 1]
    path = tmp_path / "fusion.json"
    features.save(path)
    restored = FusionFeatures.load(path)
    a = valid.aspects[0]
    assert restored.raw(valid.text, a, valid.sentence_id)[2:] == scores[valid.sentence_id, 0, 1]
    assert restored.vector(valid.text, a, valid.sentence_id) == features.vector(
        valid.text, a, valid.sentence_id
    )
    with pytest.raises(ValueError, match="section-id"):
        restored.vector(valid.text, a, "unknown")
    with pytest.raises(ValueError, match="training split"):
        FusionFeatures("information").fit([valid])
    with pytest.raises(ValueError):
        feature_names("typo")
    control = FusionFeatures("lengths").fit(train)
    assert control.vector(valid.text, a, "")[2:] == [0] * 5
    partial = FusionFeatures("mean_pmi,surprisal").fit(train)
    assert partial.vector(valid.text, a, valid.sentence_id)[2:4] == [0, 0]
