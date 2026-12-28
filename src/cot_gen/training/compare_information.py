"""Compare numeric information features on identical frozen Flan-T5 representations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, T5EncoderModel

from cot_gen.data.dataset import AspectDataset
from cot_gen.data.information import FEATURES, information_batch
from cot_gen.evaluation.metrics import macro
from cot_gen.models.flan_t5 import BACKBONE
from cot_gen.schemas import POLARITIES, Prediction
from cot_gen.tracking import fingerprint, track


def occurrences(records):
    """Same supplied spans and conflict policy as Flan-T5's direct loss."""
    for record in records:
        for aspect in record.aspects:
            if aspect.polarity != "conflict":
                yield record, aspect


@torch.inference_mode()
def encode(records, batch_size):
    """One vector per marked occurrence. Exclude padding from the mean."""
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE, local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(
        BACKBONE, local_files_only=True, use_safetensors=True
    ).eval()
    texts = [
        f"Review: {a.mark(r.text)}\nFocus on the marked target." for r, a in occurrences(records)
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), encoder.config.d_model), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        tokens = tokenizer([texts[i] for i in indices], padding=True, return_tensors="pt")
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        vectors[indices] = ((hidden * mask).sum(1) / mask.sum(1)).numpy()
        if start % (batch_size * 25) == 0:
            print(f"Encoded {start + len(indices)}/{len(order)}", flush=True)
    return vectors


def load_data(path, domain=None):
    records = [
        AspectDataset(path, split, domain=domain).examples for split in ("train", "validation")
    ]
    if domain is None and any(
        r.sentence_id.startswith(("Laptops:", "Restaurants:")) for r in records[0]
    ):
        raise ValueError("For SemEval choose --domain laptops or --domain restaurants")
    return records


def cached_vectors(dataset, cache, batch_size, domain=None):
    train, validation = load_data(dataset, domain)
    digest = fingerprint(dataset)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if (
                str(data["digest"]) != digest
                or str(data["encoder"]) != BACKBONE
                or str(data.get("domain", "")) != (domain or "")
            ):
                raise ValueError("Cache belongs to another dataset, domain or encoder")
            return data["vectors"]
    vectors = encode(train + validation, batch_size)
    with cache.open("xb") as stream:
        np.savez(stream, vectors=vectors, digest=digest, encoder=BACKBONE, domain=domain or "")
    return vectors


def classify(matrix, aspects, train_size):
    """Fit independent linear classifiers. No validation-based tuning or model selection."""
    train = matrix[:train_size]
    valid = matrix[train_size:]
    scaler = StandardScaler().fit(train)
    train, valid = scaler.transform(train), scaler.transform(valid)
    outputs = {}
    for field in ("implicit", "polarity"):
        targets = [getattr(a, field) for a in aspects[:train_size]]
        if None in targets:
            raise ValueError("This comparison requires complete implicitness labels")
        classifier = LogisticRegression(C=0.01, max_iter=1000, random_state=42)
        classifier.fit(train, targets)
        outputs[field] = classifier.predict(valid).tolist()
    pairs = [
        (a, Prediction(start=a.start, end=a.end, implicit=i, polarity=p))
        for a, i, p in zip(
            aspects[train_size:], outputs["implicit"], outputs["polarity"], strict=True
        )
    ]
    return dict(
        split="validation",
        targets="gold",
        train_aspects=train_size,
        validation_aspects=len(pairs),
        implicitness_macro_f1=macro(pairs, "implicit", (False, True)),
        F1_SA=macro(pairs, "polarity", POLARITIES),
        F1_ISA=macro([(a, p) for a, p in pairs if a.implicit], "polarity", POLARITIES),
        F1_ESA=macro([(a, p) for a, p in pairs if not a.implicit], "polarity", POLARITIES),
    )


def compare(args):
    import json

    from threadpoolctl import threadpool_limits

    torch.set_num_threads(4)
    suffix = f"-{args.domain}" if args.domain else ""
    cache = args.dataset.with_name(f"frozen-flan-v1{suffix}.npz")
    vectors = cached_vectors(args.dataset, cache, args.batch_size, args.domain)
    train, validation = load_data(args.dataset, args.domain)
    batch = information_batch(train, validation)
    rows = list(occurrences(batch.examples))
    aspects = [a for _, a in rows]
    n = sum(r.split == "train" for r, a in rows)
    scores = np.array([batch.scores[r.sentence_id, a.start, a.end] for r, a in rows])
    lengths = np.array([[len(r.text.split()), len(a.term.split())] for r, a in rows])
    shuffled = scores.copy()
    rng = np.random.default_rng(42)
    rng.shuffle(shuffled[:n])
    rng.shuffle(shuffled[n:])
    variants = {
        "text": vectors,
        "text-length": np.column_stack((vectors, lengths)),
        "text-length-shuffled": np.column_stack((vectors, lengths, shuffled)),
        "text-length-information": np.column_stack((vectors, lengths, scores)),
    }
    for name, matrix in variants.items():
        args.variant = name
        args.run_name = f"frozen-flan{suffix}-{name}"
        with track(args) as run, threadpool_limits(limits=1):
            report = classify(matrix, aspects, n)
            report["domain"] = args.domain
            if run:
                run.evaluation(report)
            print(name, json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain", choices=("laptops", "restaurants"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.set_defaults(
        action="compare",
        model=BACKBONE,
        domain=None,
        experiment="CoT-GEN information",
        features=",".join(FEATURES),
        seed=42,
        regularization_C=0.01,
    )
    compare(parser.parse_args())
