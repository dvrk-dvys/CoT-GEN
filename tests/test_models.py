"""Offline optional profile checks with miniature models and synthetic labels."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")


def test_bio_spans_and_partial_token():
    from cot_gen.models.bert import BEGIN, IGNORE, INSIDE, OUTSIDE, align, decode
    from cot_gen.schemas import Span

    offsets = [(0, 0), (0, 3), (4, 7), (8, 9), (10, 13), (0, 0)]
    mentions = [Span(start=0, end=7), Span(start=10, end=13)]
    tags, groups = align(offsets, mentions)
    assert tags == [IGNORE, BEGIN, INSIDE, OUTSIDE, BEGIN, IGNORE]
    assert groups == [[1, 2], [4]]
    assert decode(offsets, tags) == mentions
    assert align(offsets, [Span(start=10, end=12)])[0][-2] == IGNORE


def test_inspection_mask_follows_occurrence_and_legacy_padding(tmp_path):
    from transformers import BertTokenizerFast

    from scripts.inspect_tiktok import inspect_mask

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhair\nand\nbat\n##tery\nlife\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    text = "Hair and hair"
    tokens, mask, status = inspect_mask(tokenizer, text, "hair", 9, 13)
    assert tokens == ["[CLS]", "hair", "and", "hair", "[SEP]"]
    assert mask == [0, 0, 0, 1, 0] and status == "exact"
    assert inspect_mask(tokenizer, text, "hair", None, None)[1:] == (None, "repeated_term")
    assert inspect_mask(tokenizer, text, "air", None, None)[1:] == (None, "missing_term")
    assert inspect_mask(tokenizer, text, "air", 1, 4)[1:] == ([0, 1, 0, 0, 0], "partial_token")

    text = "battery life"
    ids = tokenizer(text, padding="max_length", max_length=7).input_ids
    tokens, mask, status = inspect_mask(tokenizer, text, text, None, None, ids)
    assert tokens == ["[CLS]", "bat", "##tery", "life", "[SEP]", "[PAD]", "[PAD]"]
    assert mask == [0, 1, 1, 1, 0, 0, 0] and status == "exact"
    assert inspect_mask(tokenizer, text, text, None, None, ids[::-1])[1:] == (
        None,
        "token_ids_mismatch",
    )


def test_gradients_and_checkpoint(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from cot_gen.cli import parser_for
    from cot_gen.data.collate import collate_fn
    from cot_gen.models import bert
    from cot_gen.schemas import Aspect, Example
    from cot_gen.training.trainer import epoch

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    monkeypatch.setattr(bert.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(
        bert.AutoModel,
        "from_pretrained",
        lambda *a, **kw: BertModel(
            BertConfig(
                vocab_size=7,
                hidden_size=8,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=12,
            )
        ),
    )
    args = parser_for("train").parse_args(["--model", "bert", "--device", "cpu"])
    model = bert.Model(args)
    batch = collate_fn(
        [
            Example(
                text="a b",
                source="test",
                sentence_id="a",
                split="train",
                aspects=[
                    Aspect(
                        start=0, end=1, term="a", aspect_id=0, polarity="positive", implicit=True
                    ),
                    Aspect(
                        start=2, end=3, term="b", aspect_id=1, polarity="negative", implicit=False
                    ),
                ],
            )
        ]
    )
    before = model.bio.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    assert epoch(model, [batch], opt, 8) > 0
    assert not torch.equal(before, model.bio.weight)
    predictions = model.predict(batch.texts, batch.targets)
    assert len(predictions[0]) == 2
    model.save(tmp_path)
    args.checkpoint = tmp_path
    assert bert.Model(args).predict(batch.texts, batch.targets) == predictions
    model.max_length = 2
    with pytest.raises(ValueError, match="exceeds"):
        model.loss(batch)


def test_target_specific_prompts_and_reasoning():
    from types import SimpleNamespace

    from cot_gen.models.flan_t5 import Model
    from cot_gen.schemas import Span

    calls = []

    def hop(prompt):
        calls.append(prompt)
        return "example"

    model = SimpleNamespace(reasoning="thor", hop=hop)
    expr, pol = Model.prompts(model, "a a", Span(start=2, end=3))
    assert "a <target>a</target>" in expr
    assert len(calls) == 2 and "example" in calls[1] and "Opinion: example" in pol


def test_fusion_gradients_and_roundtrip(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from cot_gen.cli import parser_for
    from cot_gen.data.collate import collate_fn
    from cot_gen.models import bert
    from cot_gen.schemas import Aspect, Example, Prediction
    from cot_gen.training.fusion_study import diagnostics, paired, screen

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    monkeypatch.setattr(bert.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(
        bert.AutoModel,
        "from_pretrained",
        lambda *a, **kw: BertModel(
            BertConfig(
                vocab_size=7,
                hidden_size=8,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=12,
            )
        ),
    )

    def record(index, split):
        text = ["a b a", "b a", "a"][index]
        return Example(
            text=text,
            source="fixture",
            sentence_id=f"1:{split}{index}",
            split=split,
            aspects=[
                Aspect(
                    start=0,
                    end=1,
                    term=text[0],
                    aspect_id=0,
                    polarity=["negative", "neutral", "positive"][index],
                    implicit=index == 0,
                )
            ],
        )

    train = [record(i, "train") for i in range(3)]
    valid = [record(i, "validation") for i in range(3)]
    batch = collate_fn(train)
    args = parser_for("train").parse_args(
        ["--model", "bert", "--features", "information", "--device", "cpu"]
    )
    model = bert.Model(args)
    model.features.fit(train)
    model.loss(batch).backward()
    for layer in (
        model.encoder.embeddings.word_embeddings,
        model.numeric[0],
        model.fusion[0],
        model.bio,
        model.implicit,
        model.polarity,
    ):
        assert layer.weight.grad.abs().sum() > 0
    model.save(tmp_path)
    args.checkpoint = tmp_path
    copy = bert.Model(args)
    validation = collate_fn(valid)
    ids = [r.sentence_id for r in valid]
    for targets in (validation.targets, None):
        assert model.predict(validation.texts, targets, sentence_ids=ids) == copy.predict(
            validation.texts, targets, sentence_ids=ids
        )
    truth = [
        [Prediction(start=0, end=1, polarity=r.aspects[0].polarity, implicit=r.aspects[0].implicit)]
        for r in valid
    ]
    assert diagnostics(valid, truth, "gold")["implicitness_macro_f1"] == 1
    assert paired(valid, truth, truth, 42, draws=100)["upper"] == 0
    assert set(screen(model, train, valid, 42, repeats=2)["variants"]) == {
        "text",
        "lengths",
        "information",
    }

    # Exercise the actual CLI, F1 checkpoint selection, then both target sources.
    import json
    from types import SimpleNamespace

    import polars as pl

    from cot_gen.cli import main
    from cot_gen.training import fusion_study

    dataset = tmp_path / "fixture.parquet"
    pl.DataFrame([r.model_dump() for r in train + valid]).write_parquet(dataset)
    for spec in ("lengths", "information"):
        folder = tmp_path / f"{spec}-42"
        main(
            [
                "train",
                "--model",
                "bert",
                "--dataset",
                str(dataset),
                "--output",
                str(folder),
                "--epochs",
                "2",
                "--device",
                "cpu",
                "--features",
                spec,
                "--no-mlflow",
            ]
        )
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        best = json.loads((folder / "best.json").read_text())
        assert best["implicitness_macro_f1"] == max(r["implicitness_macro_f1"] for r in history)
    (tmp_path / "gliner.json").write_text(json.dumps({"report": {}}))
    options = SimpleNamespace(
        dataset=dataset,
        seed=42,
        output=tmp_path,
        max_length=512,
        device="cpu",
        download=False,
        no_mlflow=True,
    )
    fusion_study.study(options, valid, truth)
    result = json.loads((tmp_path / "study-42.json").read_text())
    assert result["results"]["information_gliner"]["matched_spans"] == 3
    assert len(result["screen"]["shuffles"]) == 30
    assert not any(key.startswith("without_") for key in result["screen"]["variants"])


def test_frozen_probe_keeps_review_domains_separate(tmp_path, monkeypatch):
    import numpy as np
    import polars as pl

    from cot_gen.training import compare_information as probe

    path = tmp_path / "combined.parquet"
    pl.DataFrame(
        [
            dict(
                sentence_id=f"{domain}:train:{i}",
                text="a",
                source="fixture",
                split=split,
                aspects=[
                    dict(aspect_id=0, term="a", start=0, end=1, polarity="positive", implicit=False)
                ],
            )
            for domain in ("Laptops", "Restaurants")
            for i, split in enumerate(("train", "validation", "test"))
        ]
    ).write_parquet(path)
    with pytest.raises(ValueError, match="--domain"):
        probe.load_data(path)

    def fake_encoder(records, batch_size):
        assert [r.split for r in records] == ["train", "validation"]
        assert all(r.sentence_id.startswith("Laptops:") for r in records)
        return np.ones((2, 3))

    monkeypatch.setattr(probe, "encode", fake_encoder)
    cache = tmp_path / "test.npz"
    assert probe.cached_vectors(path, cache, 2, "laptops").shape == (2, 3)
    with pytest.raises(ValueError, match="domain"):
        probe.cached_vectors(path, cache, 2, "restaurants")
