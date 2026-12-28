import io
import json

import pytest

from cot_gen import cli
from cot_gen.evaluation.metrics import evaluate
from cot_gen.models import jev
from cot_gen.models.registry import validate
from cot_gen.schemas import Aspect, Example, Prediction


def args(action, *argv):
    return cli.parser_for(action).parse_args(argv)


@pytest.mark.parametrize(
    "action,argv",
    [
        ("train", ["--model", "jev"]),
        ("train", ["--model", "gliner2.5-small"]),
        ("train", ["--model", "bert", "--training-method", "lora"]),
        ("evaluate", ["--model", "jev"]),
        ("evaluate", ["--extractor", "gliner2.5-small", "--classifier", "jev"]),
        ("evaluate", ["--model", "gliner2.5-small", "--targets", "gold"]),
        ("evaluate", ["--model", "bert"]),
        ("predict", ["--model", "flan-t5-base", "--text", "hello"]),
        ("predict", ["--model", "gliner2.5-small", "--text", "a", "--span", "0", "1"]),
    ],
)
def test_fail_before_loading(action, argv):
    with pytest.raises(ValueError):
        validate(args(action, *argv))


def test_jev_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TYPESAFE_JEV_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Missing TYPESAFE_JEV_API_KEY"):
        jev.credential()
    path = tmp_path / ".env"
    path.write_text("TYPESAFE_JEV_API_KEY=\nTYPESAFE_API_KEY=legacy-file\n")
    assert jev.credential() == "legacy-file"
    path.write_text("TYPESAFE_JEV_API_KEY=new-file\nTYPESAFE_API_KEY=legacy-file\n")
    assert jev.credential() == "new-file"
    monkeypatch.setenv("TYPESAFE_API_KEY", "legacy-shell")
    assert jev.credential() == "legacy-shell"
    monkeypatch.setenv("TYPESAFE_JEV_API_KEY", "new-shell")
    assert jev.credential() == "new-shell"


def test_jev_mock_and_repeated_targets(monkeypatch):
    monkeypatch.setenv("TYPESAFE_JEV_API_KEY", "test-only")
    requests = []

    def mock(req, timeout):
        payload = json.loads(req.data)
        requests.append(payload)
        assert req.headers["Authorization"] == "Bearer test-only"
        assert set(payload["questions"]) == {"expression", "polarity"}
        return io.BytesIO(
            json.dumps(
                {
                    "answers": {
                        "expression": {
                            "choice": "implicit",
                            "probabilities": {"implicit": 0.9, "explicit": 0.1},
                        },
                        "polarity": {
                            "choice": "negative",
                            "probabilities": {"positive": 0.1, "neutral": 0.2, "negative": 0.7},
                        },
                    }
                }
            ).encode()
        )

    monkeypatch.setattr(jev, "urlopen", mock)
    result = cli.run(
        args(
            "predict",
            "--model",
            "jev",
            "--allow-remote",
            "--text",
            "a a",
            "--span",
            "0",
            "1",
            "--span",
            "2",
            "3",
        )
    )
    assert [p["implicit_probability"] for p in result] == [0.9, 0.9]
    assert [r["state"] for r in requests] == ["<target>a</target> a", "a <target>a</target>"]


def test_composed_adapters(monkeypatch):
    class Backend:
        def __init__(self, name):
            self.name = name

        def predict(self, texts, targets):
            if self.name == "gliner2.5-small":
                assert targets is None
            else:
                assert targets[0][0].key == (0, 1)
            return [[Prediction(start=0, end=1, implicit=False, polarity="neutral")]]

    monkeypatch.setattr(cli, "create", lambda name, _: Backend(name))
    result = cli.run(
        args(
            "predict",
            "--extractor",
            "gliner2.5-small",
            "--classifier",
            "flan-t5-base",
            "--text",
            "a",
        )
    )
    assert result[0]["term"] == "a"


def test_f1_is_not_implicitness():
    example = Example(
        sentence_id="x",
        source="fixture",
        split="test",
        text="a b",
        aspects=[
            Aspect(aspect_id=0, term="a", start=0, end=1, polarity="positive", implicit=True),
            Aspect(aspect_id=1, term="b", start=2, end=3, polarity="negative", implicit=False),
        ],
    )
    output = [
        [Prediction(start=0, end=1, implicit=False, polarity="positive", implicit_probability=0.25)]
    ]
    scores = evaluate([example], output, "predicted")
    assert scores["span_f1"] == pytest.approx(2 / 3)
    assert scores["F1_ISA"] == pytest.approx(1 / 3)
    assert scores["implicitness_macro_f1"] == scores["end_to_end_f1"] == 0
    assert scores["implicit_brier"] == 0.75**2
    with pytest.raises(ValueError):
        evaluate([example], output, "gold")


def test_temperature_scaling_validation_only():
    from cot_gen.evaluation.calibration import apply, fit

    sample = Example(
        sentence_id="x",
        source="fixture",
        split="validation",
        text="a",
        aspects=[
            Aspect(aspect_id=0, term="a", start=0, end=1, polarity="positive", implicit=False)
        ],
    )
    outputs = [
        [
            Prediction(
                start=0,
                end=1,
                implicit=True,
                polarity="positive",
                implicit_probability=0.99,
                polarity_probabilities={"negative": 0.2, "neutral": 0.2, "positive": 0.6},
            )
        ]
    ]
    temps = fit([sample], outputs)
    scaled = apply(outputs, temps)[0][0]
    assert 0.5 < scaled.implicit_probability < 0.99
    assert scaled.polarity_probabilities["positive"] > 0.6
    sample.split = "test"
    with pytest.raises(ValueError):
        fit([sample], outputs)
    with pytest.raises(ValueError):
        validate(args("evaluate", "--model", "flan-t5-base", "--fit-calibration", "unused.json"))


def test_offline_evaluation_domains_and_report(tmp_path, monkeypatch):
    from pathlib import Path

    from cot_gen.data.converters import semeval, write_dataset

    data = tmp_path / "local.parquet"
    write_dataset(semeval(Path("data")), data)
    report = tmp_path / "report.json"

    class Classifier:
        def predict(self, texts, targets):
            return [
                [
                    Prediction(start=a.start, end=a.end, implicit=False, polarity="neutral")
                    for a in row
                ]
                for row in targets
            ]

    monkeypatch.setattr(cli, "create", lambda name, _: Classifier())
    result = cli.run(
        args(
            "evaluate",
            "--no-mlflow",
            "--model",
            "flan-t5-base",
            "--dataset",
            str(data),
            "--report",
            str(report),
            "--batch-size",
            "3",
            "--domain",
            "restaurants",
        )
    )
    assert result == json.loads(report.read_text())
    assert result["sentences"] == 800 and result["gold_spans"] == 1134
    assert result["polarity_support"] == 1120
    assert result["span_f1"] is None


def test_per_adapter_collator_preserves_target_identity(monkeypatch):
    from dataclasses import replace

    from cot_gen.data.collate import collate_fn
    from cot_gen.models.registry import MODELS

    assert MODELS["bert"].collate_fn is collate_fn
    spec = MODELS["flan-t5-base"]
    monkeypatch.setitem(
        MODELS, "flan-t5-base", replace(spec, collate_fn=lambda rows: collate_fn(rows[::-1]))
    )
    examples = [
        Example(sentence_id=sid, text="same", source="fixture", split="test", aspects=[])
        for sid in ("one", "two")
    ]
    config = args("evaluate", "--model", "flan-t5-base", "--batch-size", "2")
    names = validate(config)
    monkeypatch.setattr(cli, "create", lambda name, _: object())
    with pytest.raises(ValueError, match="sentence order"):
        cli.predict_rows(config, names, examples)


@pytest.mark.parametrize("command", ["train", "predict", "evaluate"])
def test_module_dispatch(command, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run", lambda parsed: calls.append(parsed))
    argv = [command, "--model", "bert"]
    if command == "predict":
        argv += ["--text", "Good screen."]
    cli.main(argv)
    assert len(calls) == 1
    assert (calls[0].action, calls[0].model) == (command, "bert")
