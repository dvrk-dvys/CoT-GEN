"""Thin command-line layer over the interchangeable model adapters."""

import argparse
import json
import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import ValidationError

from cot_gen.data.dataset import AspectDataset
from cot_gen.evaluation import calibration
from cot_gen.evaluation.metrics import evaluate
from cot_gen.models.registry import MODELS, create, validate
from cot_gen.schemas import Aspect, Example, Span
from cot_gen.tracking import EXPERIMENT, track


def parser_for(action, parser=None):
    p = parser or argparse.ArgumentParser(description=f"{action.title()} aspect sentiment models")
    p.set_defaults(action=action, checkpoint=None)
    p.add_argument("--model", choices=MODELS, required=action == "train")
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--reasoning", choices=("direct", "thor"), default="direct")
    p.add_argument("--download", action="store_true", help="Allow model downloads on cache miss")
    if action != "predict":
        p.add_argument("--experiment", default=EXPERIMENT)
        p.add_argument("--run-name")
        p.add_argument("--no-mlflow", action="store_true", help="Skip local experiment tracking")
        p.add_argument(
            "--domain", choices=("laptops", "restaurants"), help="Select a SemEval domain"
        )
        p.add_argument("--dataset", default="semeval14", help="semeval14, acos or a Parquet path")
    if action == "train":
        p.add_argument(
            "--features",
            default="none",
            help="BERT: none, lengths, information, or comma-separated metrics",
        )
        p.add_argument("--register-as", help="Version the best checkpoint in the local registry")
        p.add_argument("--training-method", choices=("full", "lora"))
        p.add_argument("--epochs", type=int, default=1)
        p.add_argument("--accumulate", type=int, default=8)
        p.add_argument("--lr", type=float, default=2e-5)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--output", type=Path)
    else:
        p.add_argument(
            "--checkpoint", type=Path, help="BERT weights or standalone Flan LoRA directory"
        )
        p.add_argument(
            "--flan-adapter", type=Path, help="Separate LoRA directory when BERT extracts"
        )
        p.add_argument("--extractor", choices=MODELS)
        p.add_argument("--classifier", choices=MODELS)
        p.add_argument("--targets", choices=("gold", "predicted"))
        p.add_argument("--allow-remote", action="store_true", help="Permit paid Jev requests")
        p.add_argument("--calibration", type=Path, help="Apply temperatures fitted on validation")
        if action == "evaluate":
            p.add_argument("--limit", type=int)
            p.add_argument("--report", type=Path, help="Save metrics without source text")
            p.add_argument(
                "--fit-calibration", type=Path, help="Fit validation temperatures and save JSON"
            )
            p.add_argument("--split", choices=("validation", "test", "review"), default="test")
        else:
            p.add_argument(
                "--section-id", help="Training video ID or SemEval domain (Laptops or Restaurants)"
            )
            p.add_argument("--text", required=True)
            p.add_argument("--span", nargs=2, type=int, action="append", metavar=("START", "END"))
    return p


def predict_rows(args, names, examples):
    if "jev" in names:
        from cot_gen.models.jev import credential

        credential()
    if args.flan_adapter and "flan-t5-base" not in names:
        raise ValueError("--flan-adapter requires Flan-T5")
    target_rows = None
    for name in names:
        config = argparse.Namespace(**vars(args))
        if name == "flan-t5-base":
            config.checkpoint = args.flan_adapter or (None if "bert" in names else args.checkpoint)
        model = create(name, config)
        outputs = []
        for start in range(0, len(examples), args.batch_size):
            records = examples[start : start + args.batch_size]
            batch = MODELS[name].collate_fn(records)
            if [r.sentence_id for r in batch.examples] != [r.sentence_id for r in records]:
                raise ValueError("Collator changed sentence order or count")
            targets = batch.targets if args.targets == "gold" else None
            if target_rows is not None:
                targets = target_rows[start : start + args.batch_size]
            if name == "bert" and getattr(model, "features", None) and args.action == "evaluate":
                rows = model.predict(
                    batch.texts, targets, sentence_ids=[r.sentence_id for r in records]
                )
            else:
                rows = model.predict(batch.texts, targets)
            for i, (text, row) in enumerate(zip(batch.texts, rows, strict=True)):
                keys = {p.key for p in row}
                if len(keys) != len(row) or any(not 0 <= s < e <= len(text) for s, e in keys):
                    raise ValueError("Invalid predicted spans")
                if targets is not None and keys != {a.key for a in targets[i]}:
                    raise ValueError("Target alignment failed")
            outputs.extend(rows)
        target_rows = [[Span(start=p.start, end=p.end) for p in row] for row in outputs]
        del model
    return outputs


def run(args):
    names = validate(args)
    signature = {
        "models": names,
        "targets": getattr(args, "targets", None),
        "reasoning": args.reasoning,
        "checkpoint": str(args.checkpoint),
        "flan_adapter": str(getattr(args, "flan_adapter", None)),
    }
    temperatures = None
    if getattr(args, "calibration", None):
        params = json.loads(args.calibration.read_text())
        if params["signature"] != signature:
            raise ValueError("Calibration was fitted with a different model configuration")
        temperatures = params["temperatures"]
    if not args.download:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        token = dotenv_values(Path(".env"), interpolate=False).get("HF_TOKEN")
        if token:
            os.environ.setdefault("HF_TOKEN", token)
    if args.action != "predict":
        args.dataset = (
            Path(f"artifacts/datasets/{args.dataset}.parquet")
            if args.dataset in ("semeval14", "acos")
            else Path(args.dataset)
        )
    if args.action == "train":
        from cot_gen.training.trainer import train

        if args.features != "none" and args.model != "bert":
            raise ValueError("Numerical features require BERT")
        if args.no_mlflow and args.register_as:
            raise ValueError("--register-as requires MLflow tracking")
        train(args)
        return
    if args.action == "evaluate":
        with track(args) as run_log:
            examples = AspectDataset(args.dataset, args.split, args.limit, args.domain).examples
            predictions = predict_rows(args, names, examples)
            if args.fit_calibration:
                params = {
                    "signature": signature,
                    "temperatures": calibration.fit(examples, predictions),
                }
                save_json(args.fit_calibration, params)
            if temperatures:
                predictions = calibration.apply(predictions, temperatures)
            report = {
                **signature,
                "dataset": args.dataset.name,
                "domain": args.domain,
                "split": args.split,
                "sentences": len(examples),
                "temperatures": temperatures,
                **evaluate(examples, predictions, args.targets),
            }
            if args.report:
                save_json(args.report, report)
            if run_log:
                run_log.evaluation(report)
                if args.fit_calibration:
                    run_log.client.log_dict(run_log.id, params, "calibration.json")
            return report
    aspects = [
        Aspect(aspect_id=i, term=args.text[s:e], start=s, end=e, implicit=None, polarity="conflict")
        for i, (s, e) in enumerate(args.span or [])
    ]
    example = Example(
        sentence_id="input", source="cli", text=args.text, split="review", aspects=aspects
    )
    outputs = predict_rows(args, names, [example])
    row = (calibration.apply(outputs, temperatures) if temperatures else outputs)[0]
    return [dict(term=args.text[p.start : p.end], **p.model_dump()) for p in row]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m cot_gen", description="CoT-GEN aspect sentiment models"
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in (
        ("train", "Fine-tune BERT or Flan-T5 on a Parquet dataset"),
        ("predict", "Find and classify targets in one text"),
        ("evaluate", "Score predictions against a labeled dataset"),
    ):
        parser_for(action, commands.add_parser(action, help=description, description=description))
    try:
        result = run(parser.parse_args(argv))
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except ValidationError as exc:
        parser.error(str(exc.errors(include_input=False)))
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
