"""Join only on occurrence identity. Classification metrics condition on exact span matches."""

from cot_gen.schemas import POLARITIES

from .calibration import calibration


def f1(tp, predicted, actual):
    return 2 * tp / (predicted + actual) if predicted + actual else None


def macro(pairs, field, classes):
    if not pairs:
        return None
    labels = [(getattr(g, field), getattr(p, field)) for g, p in pairs]
    scores = []
    for c in classes:
        tp = sum(g == p == c for g, p in labels)
        scores.append(f1(tp, sum(p == c for g, p in labels), sum(g == c for g, p in labels)) or 0)
    return sum(scores) / len(scores)


def evaluate(examples, outputs, targets):
    gold = {}
    predicted = {}
    for ex, row in zip(examples, outputs, strict=True):
        for a in ex.aspects:
            gold[(ex.sentence_id, *a.key)] = a
        for p in row:
            key = (ex.sentence_id, *p.key)
            if key in predicted or not p.start < p.end <= len(ex.text):
                raise ValueError(f"Invalid prediction at {key}")
            predicted[key] = p
    matches = gold.keys() & predicted.keys()
    if targets == "gold" and gold.keys() != predicted.keys():
        raise ValueError("Classifier changed the supplied target set")
    pairs = [
        (g, predicted[k]) for k, g in gold.items() if k in matches and g.polarity != "conflict"
    ]
    labeled = [(g, p) for g, p in pairs if g.implicit is not None]
    known = {k for k, g in gold.items() if g.implicit is not None and g.polarity != "conflict"}
    joint = sum(g.implicit == p.implicit and g.polarity == p.polarity for g, p in labeled)
    return {
        "targets": targets,
        "gold_spans": len(gold),
        "predicted_spans": len(predicted),
        "matched_spans": len(matches),
        "polarity_support": len(pairs),
        "implicitness_support": len(labeled),
        "span_f1": f1(len(matches), len(predicted), len(gold)) if targets == "predicted" else None,
        "implicitness_macro_f1": macro(labeled, "implicit", (False, True)),
        "F1_SA": macro(pairs, "polarity", POLARITIES),
        "F1_ISA": macro([(g, p) for g, p in labeled if g.implicit], "polarity", POLARITIES),
        "F1_ESA": macro([(g, p) for g, p in labeled if not g.implicit], "polarity", POLARITIES),
        "end_to_end_f1": f1(joint, len(labeled) + len(predicted.keys() - gold.keys()), len(known))
        if known and targets == "predicted"
        else None,
        **calibration(pairs),
    }
