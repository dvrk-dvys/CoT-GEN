import json
import math
import runpy
import sys
from collections import Counter
from pathlib import Path

import polars as pl
import pytest

from cot_gen.data.dataset import AspectDataset
from scripts.gen_training_data import (
    BatchResponse,
    CommentAnnotation,
    annotate,
    checked,
    comments,
    construct_comment_contexts,
    construct_contextual_scores,
    generate,
)

CSV = Path("tests/fixtures/reviews.csv")
FIXTURE = CSV.with_name("annotations.json")


def test_offline_generation_and_contract(tmp_path):
    output = tmp_path / "run"
    generate(CSV, output, batch_size=3, recorded=FIXTURE)
    ds = AspectDataset(output / "examples.parquet", "review")
    items = {e.sentence_id: e for e in ds}
    assert len(items) == 4 and "\n" in items["001"].text
    assert [a.start for a in items["002"].aspects] == [0, 11]
    assert [a.start for a in items["003"].aspects] == [11]
    assert not items["004"].aspects
    assert len(pl.read_parquet(output / "aspects.parquet")) == 5
    contexts = pl.read_parquet(output / "comment_contexts.parquet")
    scores = pl.read_parquet(output / "information_scores.parquet")
    assert contexts.columns == ["position", "sentence_id", "parent_id", "context_id"]
    assert contexts.schema["position"] == pl.get_index_type()
    keys = ["context_id", "sentence_id"]
    assert contexts.select(keys).equals(scores.select(keys))
    assert contexts.filter(pl.col("sentence_id") == "002")["context_id"].to_list() == [
        "",
        "001",
        "002",
    ]
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    generate(CSV, output, batch_size=2, recorded=FIXTURE)
    assert len(list((output / "checkpoints").glob("*.json"))) == 2
    with pytest.raises(ValueError, match="changed"):
        generate(CSV, output)
    with pytest.raises(ValueError, match="unique"):
        comments(Path("tests/fixtures/comments.csv"))
    with pytest.raises(ValueError, match="allow-remote"):
        generate(CSV, tmp_path / "other", model="test")


def test_resume_partial_batch_and_empty_aspects(tmp_path):
    inputs = {str(i): "same" for i in range(5)}
    calls = []

    def api(rows):
        calls.append([row["sentence_id"] for row in rows])
        if len(calls) == 2:
            raise TimeoutError
        return BatchResponse(
            comments=[CommentAnnotation(sentence_id=s, aspects=[]) for s in reversed(calls[-1])]
        )

    with pytest.raises(TimeoutError):
        annotate(inputs, tmp_path, 3, api)
    assert len(annotate(dict(reversed(inputs.items())), tmp_path, 3, api)) == 5
    assert calls == [["0", "1", "2"], ["3", "4"], ["4", "3"]]


def test_invalid_responses():
    good = BatchResponse.model_validate_json(FIXTURE.read_bytes())
    inputs = dict(comments(CSV).select("sentence_id", "text").iter_rows())
    with pytest.raises(ValueError):
        checked(BatchResponse(comments=good.comments[:-1]), inputs)
    with pytest.raises(ValueError):
        checked(BatchResponse(comments=good.comments + good.comments[:1]), inputs)
    good.comments[-1].aspects[0].start += 1
    with pytest.raises(ValueError, match="alignment"):
        checked(good, inputs)


def test_polars_matches_reference_formula():
    data = pl.DataFrame(
        {
            "sentence_id": ["p", "r", "nested", "solo", "orphan", "blank"],
            "parent_id": ["", "p", "r", "", "absent", ""],
            "text": ["A a b c", "a a b d a a b d", "a b d", "a", "", "   "],
        }
    )
    contexts = construct_comment_contexts(data)
    assert set(contexts.filter(pl.col("context_id") == "p")["sentence_id"]) == {"p", "r"}
    assert set(contexts.filter(pl.col("context_id") == "r")["sentence_id"]) == {"nested", "r"}
    result = construct_contextual_scores(data)
    assert len(result) == len(contexts)
    for row in result.to_dicts():
        context = contexts.filter(pl.col("context_id") == row["context_id"])
        words = " ".join(context["text"]).lower().split()
        text = context.filter(pl.col("sentence_id") == row["sentence_id"])["text"][0]
        u = Counter(words)
        b = Counter(zip(words, words[1:]))
        t = Counter(zip(words, words[1:], words[2:]))
        local = text.lower().split()
        entropy = -sum(
            n / len(local) * math.log2(n / len(local)) for n in Counter(text.split()).values()
        )
        mi = 0
        for x, y in zip(local, local[1:]):
            p = b[x, y] / (len(words) - 1)
            mi += p * math.log2(p * len(words) ** 2 / (u[x] * u[y]))
        surprisal = -sum(
            math.log2(t[x, y, z] / b[x, y]) for x, y, z in zip(local, local[1:], local[2:])
        ) / max(1, len(local) - 2)
        assert row["shannon_entropy"] == pytest.approx(entropy)
        assert row["mutual_information_score"] == pytest.approx(mi)
        assert row["surprisal"] == pytest.approx(surprisal)
        assert row["perplexity"] == pytest.approx(2**surprisal)


def test_generator_script_modes(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace

    def run_script(*args):
        script = "scripts/gen_training_data.py"
        monkeypatch.setattr(sys, "argv", [script, *args])
        runpy.run_path(script, run_name="__main__")

    run_script("--audit", str(CSV))
    assert json.loads(capsys.readouterr().out)["multiline_comments"] == 1

    def fake_pipeline(language, **options):
        assert language == "en" and options["download_method"] is None
        return lambda text: SimpleNamespace(sentences=[])

    monkeypatch.setitem(sys.modules, "stanza", SimpleNamespace(Pipeline=fake_pipeline))
    run_script("--inspect-text", "A short review.")
    assert json.loads(capsys.readouterr().out) == []
    with pytest.raises(SystemExit):
        run_script("--audit", str(CSV), "--allow-remote")

    run_script("--raw-file-path", str(CSV), "--recorded", str(FIXTURE), "--output", str(tmp_path))
    assert "Processed 4 comments" in capsys.readouterr().out
    assert pl.read_parquet(tmp_path / "aspects.parquet").height == 5


def test_two_stage_extraction_and_resume(tmp_path, monkeypatch):
    """The same phrase can occur twice, with two different labels, in two identical texts."""
    from types import SimpleNamespace

    from scripts.gen_training_data import (
        ExtractionResponse,
        GenDataset,
        ImplicitnessPolarityResponse,
    )

    calls = []
    review = BatchResponse.model_validate_json(FIXTURE.read_bytes())
    by_id = {r.sentence_id: r for r in review.comments}

    def parse(*, model, response_format, messages):
        assert model == "simulated"
        prompt = messages[0]["content"]
        question = messages[1]["content"]
        rows, _ = json.JSONDecoder().raw_decode(question[question.index("[") :])
        assert "No NLP features" in prompt
        assert "reasoning_steps" in prompt
        if response_format is ImplicitnessPolarityResponse:
            assert f"{sum(len(r['aspects']) for r in rows)} supplied targets" in question
        calls.append(response_format)
        if response_format is ExtractionResponse:
            assert "which words or phrases are the aspect terms?" in prompt
            assert "Never calculate character offsets" in prompt
            assert all(set(r) == {"sentence_id", "text"} for r in rows)
            data = {
                "comments": [
                    {
                        "sentence_id": row["sentence_id"],
                        "aspects": [
                            dict(
                                term=a.term,
                                reasoning_steps=[{"explanation": a.evidence}],
                                occurrence=(1 if a.start == 0 else 2)
                                if row["text"] == "screen and screen"
                                else None,
                            )
                            for a in by_id[row["sentence_id"]].aspects
                        ],
                    }
                    for row in reversed(rows)
                ]
            }
        else:
            assert response_format is ImplicitnessPolarityResponse
            assert "tandoori salmon" in prompt and "dependency parsing" in prompt
            assert {r["sentence_id"] for r in rows} == {"001", "002", "003"}
            if calls.count(response_format) == 1:
                raise TimeoutError
            labels = []
            for row in rows:
                for a in row["aspects"]:
                    assert set(a) == {"aspect_id", "term", "occurrence"}
                    if row["sentence_id"] == "003":
                        assert (a["aspect_id"], a["occurrence"]) == (0, 2)
                    labels.append(
                        dict(
                            sentence_id=row["sentence_id"],
                            aspect_id=a["aspect_id"],
                            polarity=dict(
                                polarity="positive" if a["aspect_id"] == 0 else "negative",
                                reasoning_steps=[{"explanation": "test opinion"}],
                            ),
                            implicitness=dict(
                                implicitness=True, reasoning_steps=[{"explanation": "indirect"}]
                            ),
                            opinion_words=None,
                        )
                    )
            data = {"labels": labels[::-1]}
        message = SimpleNamespace(refusal=None, parsed=response_format.model_validate(data))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    chat = SimpleNamespace(completions=SimpleNamespace(parse=parse))
    monkeypatch.setattr(GenDataset, "client", SimpleNamespace(beta=SimpleNamespace(chat=chat)))
    run = GenDataset(CSV, tmp_path, model="simulated", allow_remote=True, batch_size=3)
    with pytest.raises(TimeoutError):
        run.run()
    assert not list((tmp_path / "checkpoints").glob("*.json"))
    run.run()
    run.run()
    # The first stage survived the timeout. The last batch has no targets.
    assert calls == [
        ExtractionResponse,
        ImplicitnessPolarityResponse,
        ImplicitnessPolarityResponse,
        ExtractionResponse,
    ]
    rows = pl.read_parquet(tmp_path / "examples.parquet").to_dicts()
    results = {r["sentence_id"]: r for r in rows}
    assert results["004"]["aspects"] == []
    assert [a["polarity"] for a in results["002"]["aspects"]] == ["positive", "negative"]
    assert results["003"]["aspects"][0]["start"] == 11
    assert "First mention" in results["002"]["original_annotations"]
    assert "test opinion" in results["002"]["original_annotations"]
    first = json.loads(results["002"]["original_annotations"])["aspects"][0]
    assert first["aspect_reasoning_steps"][0]["explanation"] == "First mention"
    assert first["implicitness_reasoning_steps"][0]["explanation"] == "indirect"
    assert first["polarity_reasoning_steps"][0]["explanation"] == "test opinion"
    with pytest.raises(ValueError, match="settings changed"):
        generate(CSV, tmp_path, model="simulated", allow_remote=True, max_aspects=2)


@pytest.mark.parametrize("ids", [[], [0, 0], [1]])
def test_wrong_aspect_labels_rejected(tmp_path, monkeypatch, ids):
    from scripts.gen_training_data import AspectTerm, CommentAspects, GenDataset

    def fake_request(self, prompt, rows, schema):
        return schema(
            labels=[
                dict(
                    sentence_id="x",
                    aspect_id=i,
                    polarity=dict(polarity="neutral", reasoning_steps=[{"explanation": "test"}]),
                    implicitness=dict(
                        implicitness=False, reasoning_steps=[{"explanation": "test"}]
                    ),
                    opinion_words=None,
                )
                for i in ids
            ]
        )

    monkeypatch.setattr(GenDataset, "prompt_gpt", fake_request)
    span = AspectTerm(term="phone", start=0, end=5, evidence="test")
    found = {"x": CommentAspects(sentence_id="x", aspects=[span])}
    with pytest.raises(ValueError, match="aspect label"):
        GenDataset(CSV, tmp_path).batch_extract_polarity_implicitness(
            [{"sentence_id": "x", "text": "phone"}], found
        )


def test_stanza_prompt_features_are_opt_in(tmp_path, monkeypatch):
    from scripts.gen_training_data import GenDataset

    with pytest.raises(ValueError, match="--include-stanza-in-prompts"):
        generate(CSV, tmp_path, include_stanza_in_prompts=True)

    def fake_features(data):
        return pl.DataFrame(
            [
                dict(
                    sentence_id="001",
                    word_id=1,
                    word="Good",
                    sentence_number=1,
                    lemma="good",
                    upos="ADJ",
                    head=2,
                    deprel="amod",
                    token_ner="O",
                    private_metadata="private",
                )
            ]
        )

    def fake_request(self, prompt, rows, schema):
        assert "private" not in json.dumps(rows)
        features = {r["sentence_id"]: r["nlp_features"] for r in rows}
        assert features["001"][0]["deprel"] == "amod"
        assert not features["002"]
        return schema(comments=[dict(sentence_id=r["sentence_id"], aspects=[]) for r in rows])

    monkeypatch.setattr("scripts.gen_training_data.lexical_features", fake_features)
    monkeypatch.setattr(GenDataset, "prompt_gpt", fake_request)
    generate(
        CSV,
        tmp_path,
        stanza=True,
        include_stanza_in_prompts=True,
        model="simulated",
        allow_remote=True,
    )


def test_defer_annotations_resume_without_repeating_stanza(tmp_path, monkeypatch):
    from scripts.gen_training_data import GenDataset

    calls = []

    def fake_features(data):
        calls.append("stanza")
        return data.select("sentence_id")

    def fake_extract(self, rows):
        calls.append("api")
        return BatchResponse(
            comments=[CommentAnnotation(sentence_id=r["sentence_id"], aspects=[]) for r in rows]
        )

    monkeypatch.setattr("scripts.gen_training_data.lexical_features", fake_features)
    monkeypatch.setattr(GenDataset, "extract_batch", fake_extract)
    local = GenDataset(CSV, tmp_path, model="simulated", stanza=True)
    live = GenDataset(CSV, tmp_path, model="simulated", stanza=True, allow_remote=True)
    with pytest.raises(ValueError, match="prepare-only"):
        live.run(prepare_only=True)
    local.run(prepare_only=True)
    assert calls == ["stanza"]
    manifest = tmp_path / "manifest.json"
    assert json.loads(manifest.read_text())["status"] == "awaiting_annotations"
    live.run()
    local.run(prepare_only=True)
    assert json.loads(manifest.read_text())["status"] == "complete"
    assert calls == ["stanza", "api"]


def test_generated_split_preserves_review_and_keeps_repeated_text_together(tmp_path):
    from scripts.prepare_dataset import generated_examples

    (tmp_path / "inputs").mkdir()
    first = tmp_path / "first"
    second = tmp_path / "second"
    for name in ("first", "second"):
        (tmp_path / "inputs" / f"{name}.csv").touch()
    with pytest.raises(ValueError, match="Missing annotations"):
        generated_examples(tmp_path)
    for path in (first, second):
        generate(CSV, path, batch_size=3, recorded=FIXTURE)
        examples = pl.read_parquet(path / "examples.parquet")
        expanded = pl.concat(
            [
                examples.with_columns(
                    (pl.col("text") + f" {i}").alias("text"),
                    (pl.col("sentence_id") + f"-{i}").alias("sentence_id"),
                )
                for i in range(25)
            ]
        )
        expanded.write_parquet(path / "examples.parquet")
        manifest = path / "manifest.json"
        info = json.loads(manifest.read_text())
        info["settings"]["comments"] = len(expanded)
        manifest.write_text(json.dumps(info))
    original = (first / "examples.parquet").read_bytes()
    issues = first / "annotation_issues"
    issues.mkdir()
    (issues / "pending.json").write_text(json.dumps({"sentence_id": "001-0"}))
    records = generated_examples(tmp_path)
    assert len({r.sentence_id for r in records}) == 200
    assert [r.sentence_id for r in records if r.split == "excluded"] == ["first:001-0"]
    train, validation = ({r.text for r in records if r.split == s} for s in ("train", "validation"))
    assert train and validation and not train.intersection(validation)
    assert (first / "examples.parquet").read_bytes() == original


def test_extraction_locates_unique_term_and_flags_ambiguous_spans(tmp_path, monkeypatch):
    from scripts.gen_training_data import ExtractionResponse, GenDataset

    calls = []

    def fake_request(self, prompt, rows, schema):
        assert schema is ExtractionResponse
        ids = [row["sentence_id"] for row in rows]
        calls.append(ids)
        return ExtractionResponse(
            comments=[
                {
                    "sentence_id": sid,
                    "aspects": [
                        {
                            "term": "screen",
                            "occurrence": None,
                            "reasoning_steps": [{"explanation": "test"}],
                        }
                    ],
                }
                for sid in ids
            ]
        )

    monkeypatch.setattr(GenDataset, "prompt_gpt", fake_request)
    gen = GenDataset(CSV, tmp_path, model="simulated", allow_remote=True)
    rows = [
        {"sentence_id": "unique", "text": "🙂 Screen"},
        {"sentence_id": "ambiguous", "text": "screen and screen"},
    ]
    result = gen.batch_extract_aspects(rows)
    assert [(a.term, a.start, a.end) for a in result["unique"].aspects] == [("Screen", 2, 8)]
    assert not result["ambiguous"].aspects
    assert calls == [["unique", "ambiguous"], ["ambiguous"], ["ambiguous"]]
    (issue,) = (tmp_path / "annotation_issues").glob("*.json")
    details = json.loads(issue.read_text())
    assert details["sentence_id"] == "ambiguous"
    assert "Missing occurrence" in details["reason"]
    assert gen.batch_extract_aspects(rows) == result
    assert len(calls) == 3


def test_local_offsets_use_source_spelling_and_count_whole_terms_only():
    from scripts.gen_training_data import AspectCandidate, locate_aspect

    text = "🙂 chair, Hair and hair. C++ is next."
    assert set(AspectCandidate.model_fields) == {"term", "occurrence", "reasoning_steps"}
    for term, occurrence, expected in [
        ("hair", 1, "Hair"),
        ("hair", 2, "hair"),
        ("C++", None, "C++"),
    ]:
        candidate = AspectCandidate(
            term=term, occurrence=occurrence, reasoning_steps=[{"explanation": "test"}]
        )
        span = locate_aspect(text, candidate)
        assert span.start == text.index(expected, 8)
        assert text[span.start : span.end] == span.term == expected

    for term, occurrence in [("air", None), ("hair", 0), ("hair", 3), ("", None)]:
        with pytest.raises(ValueError):
            locate_aspect(
                text,
                AspectCandidate(
                    term=term, occurrence=occurrence, reasoning_steps=[{"explanation": "test"}]
                ),
            )


def test_overlapping_terms_explain_why_alignment_failed():
    from scripts.gen_training_data import ExtractionResponse, align_extracted_aspects

    result = ExtractionResponse(
        comments=[
            dict(
                sentence_id="x",
                aspects=[
                    dict(term=term, occurrence=None, reasoning_steps=[{"explanation": "test"}])
                    for term in ["life", "battery life"]
                ],
            )
        ]
    )
    with pytest.raises(ValueError, match="Overlapping terms"):
        align_extracted_aspects(result, {"x": "good battery life"})


def test_stanza_features_in_both_live_questions(tmp_path):
    from scripts.gen_training_data import (
        ExtractionResponse,
        GenDataset,
        ImplicitnessPolarityResponse,
    )

    generator = GenDataset(CSV, tmp_path, max_aspects=2)
    row = dict(sentence_id="x", text="great screen", nlp_features=[dict(head=2, deprel="amod")])
    role, question = generator.batch_messages(generator.aspect_prompt(), [row], ExtractionResponse)
    assert 'per sentence is "2"' in role["content"]
    assert "['deprel', 'head']" in role["content"]
    assert "amod" in question["content"]
    row["aspects"] = [dict(term="screen", aspect_id=0, occurrence=1)]
    role, question = generator.batch_messages(
        generator.polarity_implicitness_prompt(), [row], ImplicitnessPolarityResponse
    )
    assert "['deprel', 'head']" in role["content"]
    assert "amod" in question["content"] and "1 supplied targets" in question["content"]
