"""Use only reported probabilities. Missing estimates are never imputed."""

from cot_gen.schemas import POLARITIES


def mean(values):
    return sum(values) / len(values) if values else None


def calibration(pairs):
    binary = []
    multi = []
    bins = [[] for _ in range(10)]
    for gold, pred in pairs:
        p = pred.implicit_probability
        if p is not None and gold.implicit is not None:
            binary.append((p - gold.implicit) ** 2)
            bins[min(9, int(p * 10))].append((p, gold.implicit))
        dist = pred.polarity_probabilities
        if dist is not None:
            multi.append(sum((dist[k] - (gold.polarity == k)) ** 2 for k in POLARITIES))
    return {
        "implicit_brier": mean(binary),
        "polarity_brier": mean(multi),
        "implicit_reliability": [
            {
                "count": len(bucket),
                "mean_probability": mean([p for p, y in bucket]),
                "observed_rate": mean([float(y) for p, y in bucket]),
            }
            for bucket in bins
            if bucket
        ],
    }


def rescale(probabilities, temperature):
    """Temperature scaling directly on normalized class probabilities."""
    if not 0.05 <= temperature <= 20:
        raise ValueError("Temperature outside supported range")
    weights = [max(p, 1e-12) ** (1 / temperature) for p in probabilities]
    return [w / sum(weights) for w in weights]


def fit(examples, outputs):
    """Fit on validation targets only. A coarse log grid keeps this dependency-free."""
    import math

    implicit = []
    polarity = []
    for ex, row in zip(examples, outputs, strict=True):
        if ex.split != "validation":
            raise ValueError("Fit temperatures only on validation data")
        predictions = {p.key: p for p in row}
        for a in ex.aspects:
            p = predictions.get(a.key)
            if p is None or a.polarity == "conflict":
                continue
            if p.polarity_probabilities:
                polarity.append(
                    (
                        [p.polarity_probabilities[k] for k in POLARITIES],
                        POLARITIES.index(a.polarity),
                    )
                )
            if a.implicit is not None and p.implicit_probability is not None:
                implicit.append(
                    ([1 - p.implicit_probability, p.implicit_probability], int(a.implicit))
                )

    def optimize(samples):
        if not samples:
            return 1.0

        def nll(t):
            return -sum(math.log(rescale(ps, t)[label]) for ps, label in samples)

        return min([1.0] + [2 ** (i / 8) for i in range(-24, 25)], key=nll)

    if not implicit and not polarity:
        raise ValueError("No matching validation probabilities")
    return {"implicit": optimize(implicit), "polarity": optimize(polarity)}


def apply(outputs, temperatures):
    def scale(p):
        changes = {}
        if p.implicit_probability is not None:
            prob = p.implicit_probability
            changes["implicit_probability"] = rescale([1 - prob, prob], temperatures["implicit"])[1]
        if p.polarity_probabilities:
            ps = p.polarity_probabilities
            changes["polarity_probabilities"] = dict(
                zip(ps, rescale(ps.values(), temperatures["polarity"]))
            )
        return p.model_copy(update=changes)

    return [[scale(p) for p in row] for row in outputs]
