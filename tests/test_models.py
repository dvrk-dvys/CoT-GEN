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
