"""Offline evaluation on identical supplied, BERT and GLiNER targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cot_gen.data.dataset import AspectDataset
from cot_gen.data.information import FEATURES, information_batch
from cot_gen.evaluation.metrics import evaluate
from cot_gen.models.bert import Model as Bert
from cot_gen.models.bert import align
from cot_gen.schemas import POLARITIES, Prediction, Span
from cot_gen.tracking import fingerprint, track


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)


def diagnostics(records, rows, mode):
    """Matrices use gold rows and predicted columns on exact span matches."""
    report = evaluate(records, rows, mode)
    for field, labels in (("implicit", (False, True)), ("polarity", POLARITIES)):
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        for record, predictions in zip(records, rows, strict=True):
            lookup = {p.key: p for p in predictions}
            for a in record.aspects:
                if a.key not in lookup or a.polarity == "conflict" or getattr(a, field) is None:
                    continue
                i = labels.index(getattr(a, field))
                j = labels.index(getattr(lookup[a.key], field))
                matrix[i, j] += 1
        report[field + "_matrix"] = dict(labels=labels, counts=matrix.tolist())
        for i, label in enumerate(labels):
            total = int(matrix[i].sum() + matrix[:, i].sum())
            if total:
                report[f"{field}_{label}_f1"] = 2 * int(matrix[i, i]) / total
    return report


def gliner(args, records):
    """Save spans and attributes once. No source text is copied to the report."""
    from cot_gen.models.gliner import Model

    path = args.output / "gliner.json"
    if path.exists():
        cache = json.loads(path.read_text())
        if cache["dataset"] != fingerprint(args.dataset):
            raise ValueError("GLiNER cache belongs to another dataset")
        return [[Prediction.model_validate(p) for p in row] for row in cache["rows"]]
    config = argparse.Namespace(**vars(args))
    config.model = "gliner2.5-small"
    config.run_name = "gliner-native"
    with track(config) as log:
        model = Model(config)
        rows = []
        for i, r in enumerate(records):
            rows.extend(model.predict([r.text]))
            if (i + 1) % 100 == 0:
                print("GLiNER", i + 1, len(records), flush=True)
        report = diagnostics(records, rows, "predicted")
        report["split"] = "validation"
        if log:
            log.evaluation(report)
        print("GLiNER", report["span_f1"], report["end_to_end_f1"], flush=True)
        write(
            path,
            dict(
                dataset=fingerprint(args.dataset),
                report=report,
                rows=[[p.model_dump() for p in row] for row in rows],
            ),
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--approve-individual-feature-removal",
        action="store_true",
        help="Only after explicit approval, fit seed 42 probes omitting one metric at a time.",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gliner-only", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.set_defaults(
        model="bert",
        domain=None,
        device="cpu",
        download=False,
        max_length=512,
        action="evaluate",
        split="validation",
        experiment="CoT-GEN BERT",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    validation = AspectDataset(args.dataset, "validation").examples
    rows = gliner(args, validation)
    if not args.gliner_only:
        study(args, validation, rows)


def paired(records, left, right, seed, draws=10000):
    """Resample whole comments, retaining the dependency between their targets."""
    counts = []
    disagreements = []
    for i, (r, b, c) in enumerate(zip(records, left, right, strict=True)):
        lookups = [{p.key: p for p in row} for row in (b, c)]
        cm = np.zeros((2, 2, 2), dtype=int)
        for a in r.aspects:
            if a.implicit is None or a.polarity == "conflict":
                continue
            p, q = [lookup[a.key] for lookup in lookups]
            for j, prediction in enumerate((p, q)):
                cm[j, int(a.implicit), int(prediction.implicit)] += 1
            if (p.implicit, p.polarity) != (q.implicit, q.polarity):
                disagreements.append(
                    dict(
                        validation_row=i,
                        start=a.start,
                        end=a.end,
                        label=[a.implicit, a.polarity],
                        lengths=[p.implicit, p.polarity],
                        information=[q.implicit, q.polarity],
                    )
                )
        if cm.sum():
            counts.append(cm.flatten())
    if not counts:
        raise ValueError("No validation comments with known implicitness")
    n = len(counts)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    samples = (weights @ np.array(counts)).reshape(draws, 2, 2, 2)
    denom = samples.sum(2) + samples.sum(3)
    scores = (samples.diagonal(axis1=2, axis2=3) / np.maximum(denom, 1)).sum(2)
    interval = np.percentile(scores[:, 1] - scores[:, 0], [2.5, 97.5])
    return dict(
        comments=n,
        draws=draws,
        lower=float(interval[0]),
        upper=float(interval[1]),
        disagreements=disagreements,
    )


@torch.inference_mode()
def screen(model, train, validation, seed, repeats=30, *, approved_ablation=False):
    """A low-cost feature screen on the selected length-control encoder."""
    from threadpoolctl import threadpool_limits

    from cot_gen.training.compare_information import classify

    batch = information_batch(train, validation)
    vectors, lengths, scores, aspects = [], [], [], []
    n = 0
    model.eval()
    for r in batch.examples:
        if not r.aspects:
            continue
        hidden, _, offsets = model.encode([r.text])
        _, groups = align(offsets[0], r.aspects)
        for a, positions in zip(r.aspects, groups, strict=True):
            if a.polarity == "conflict":
                continue
            vectors.append(torch.cat([hidden[0, 0], hidden[0, positions].mean(0)]).cpu().numpy())
            lengths.append([len(r.text.split()), len(a.term.split())])
            scores.append(batch.scores[r.sentence_id, a.start, a.end])
            aspects.append(a)
            n += int(r.split == "train")
    values = np.asarray(scores)
    base = np.column_stack((vectors, lengths))
    with threadpool_limits(limits=1):
        results = {
            "text": classify(np.asarray(vectors), aspects, n),
            "lengths": classify(base, aspects, n),
            "information": classify(np.column_stack((base, values)), aspects, n),
        }
        if approved_ablation:
            for index, name in enumerate(FEATURES):
                reduced = np.delete(values, index, axis=1)
                results["without_" + name] = classify(np.column_stack((base, reduced)), aspects, n)
        rng = np.random.default_rng(seed)
        shuffled = []
        for _ in range(repeats):
            random_scores = values.copy()
            rng.shuffle(random_scores[:n])
            rng.shuffle(random_scores[n:])
            shuffled.append(classify(np.column_stack((base, random_scores)), aspects, n))
    return dict(
        variants=results,
        shuffles=shuffled,
        shuffle_mean=float(np.mean([m["implicitness_macro_f1"] for m in shuffled])),
    )


def study(args, records, gliner_rows):
    gold = {}
    reports = {"gliner": json.loads((args.output / "gliner.json").read_text())["report"]}
    destination = args.output / f"study-{args.seed}.json"
    if destination.exists():
        raise ValueError("Study report already exists")
    for spec in ("lengths", "information"):
        checkpoint = args.output / f"{spec}-{args.seed}"
        settings = json.loads((checkpoint / "settings.json").read_text())
        if (
            settings["seed"] != args.seed
            or settings["features"] != spec
            or Path(settings["dataset"]).resolve() != args.dataset.resolve()
        ):
            raise ValueError("Mismatched study checkpoint")
        args.checkpoint = checkpoint
        args.run_name = f"bert-{spec}-evaluation-{args.seed}"
        args.features = spec
        with track(args) as log:
            model = Bert(args).eval()
            outputs = {"gold": [], "predicted": [], "gliner": []}
            for record, grow in zip(records, gliner_rows, strict=True):
                for name, targets in (
                    ("gold", [record.aspects]),
                    ("predicted", None),
                    ("gliner", [[Span(start=p.start, end=p.end) for p in grow]]),
                ):
                    outputs[name].extend(
                        model.predict([record.text], targets, sentence_ids=[record.sentence_id])
                    )
            for name, rows in outputs.items():
                key = spec + "_" + name
                report = diagnostics(records, rows, "gold" if name == "gold" else "predicted")
                reports[key] = report
                if log:
                    log.metrics({name + "_" + k: v for k, v in report.items()})
                print(key, report["implicitness_macro_f1"], report["end_to_end_f1"], flush=True)
            gold[spec] = outputs["gold"]
            if log:
                log.client.log_dict(
                    log.id,
                    {k: v for k, v in reports.items() if k.startswith(spec + "_")},
                    "validation.json",
                )
            del model
    args.baseline = args.output / f"lengths-{args.seed}"
    args.run_name = f"paired-comparison-{args.seed}"
    args.action = "compare"
    with track(args) as log:
        pair = paired(records, gold["lengths"], gold["information"], args.seed)
        pair["delta"] = (
            reports["information_gold"]["implicitness_macro_f1"]
            - reports["lengths_gold"]["implicitness_macro_f1"]
        )
        data = dict(seed=args.seed, results=reports, paired=pair)
        if args.seed == 42:
            train = AspectDataset(args.dataset, "train").examples
            baseline_args = argparse.Namespace(**vars(args))
            baseline_args.checkpoint = args.baseline
            data["screen"] = screen(
                Bert(baseline_args),
                train,
                records,
                args.seed,
                approved_ablation=getattr(args, "approve_individual_feature_removal", False),
            )
        if log:
            log.metrics(pair)
            if "screen" in data:
                log.metrics(
                    {k: v["implicitness_macro_f1"] for k, v in data["screen"]["variants"].items()}
                )
            log.client.log_dict(log.id, data, "comparison.json")
        write(destination, data)
        print(
            destination, "paired delta", pair["delta"], "95% interval", pair["lower"], pair["upper"]
        )


if __name__ == "__main__":
    main()
