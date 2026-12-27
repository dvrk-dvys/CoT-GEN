"""Lazy imports keep remote classification independent of PyTorch and local weights."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

from cot_gen.data.collate import Batch
from cot_gen.data.collate import collate_fn as default_collate
from cot_gen.schemas import Example

from .base import Adapter


@dataclass(frozen=True)
class Spec:
    module: str
    extracts: bool
    classifies_targets: bool
    training: str | None = None
    remote: bool = False
    # Override only for adapters needing a different way to group records.
    collate_fn: Callable[[list[Example]], Batch] = default_collate


MODELS = {
    "bert": Spec("bert", True, True, "full"),
    "gliner2.5-small": Spec("gliner", True, False),
    "flan-t5-base": Spec("flan_t5", False, True, "lora"),
    "jev": Spec("jev", False, True, remote=True),
}


def validate(args):
    if args.batch_size < 1 or args.max_length < 8:
        raise ValueError("Use a positive batch size and at least 8 tokens")
    if args.action == "train":
        spec = MODELS[args.model]
        if not spec.training or args.training_method not in (None, spec.training):
            raise ValueError(f"Unsupported training method for {args.model}")
        if min(args.epochs, args.accumulate) < 1 or args.lr <= 0:
            raise ValueError("Invalid training settings")
        names = [args.model]
    else:
        if args.action == "evaluate":
            if args.fit_calibration and (args.split != "validation" or args.calibration):
                raise ValueError("Fit temperatures on uncalibrated validation predictions")
            paths = [path for path in (args.report, args.fit_calibration) if path]
            if any(path.exists() for path in paths) or len(set(paths)) != len(paths):
                raise ValueError("Choose new, distinct output paths")
        if getattr(args, "limit", None) is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        if args.model and (args.extractor or args.classifier):
            raise ValueError("Use --model or the extractor/classifier pair")
        if args.model:
            spec = MODELS[args.model]
            if args.targets is None:
                args.targets = "predicted" if spec.extracts else "gold"
            if args.targets == "gold" and not spec.classifies_targets:
                raise ValueError("This model predicts its own spans")
            if args.targets == "predicted" and not spec.extracts:
                raise ValueError("Supply gold spans or use --extractor and --classifier")
            names = [args.model]
        else:
            if not (args.extractor and args.classifier) or args.targets == "gold":
                raise ValueError("Supply --model or both --extractor and --classifier")
            if (
                not MODELS[args.extractor].extracts
                or not MODELS[args.classifier].classifies_targets
            ):
                raise ValueError("Unsupported extractor or classifier")
            args.targets = "predicted"
            names = [args.extractor, args.classifier]
        if args.action == "predict" and (bool(args.span) != (args.targets == "gold")):
            raise ValueError("Use --span START END for each supplied target, only in gold mode")
        if "bert" in names and not args.checkpoint:
            raise ValueError("BERT requires --checkpoint pointing to trained weights")
        if args.checkpoint and "bert" not in names and "flan-t5-base" not in names:
            raise ValueError("This backend does not take a training checkpoint")
        if any(MODELS[n].remote for n in names) and not args.allow_remote:
            raise ValueError("Jev sends text to a paid API. Pass --allow-remote to opt in.")
    if (
        args.action != "train"
        and names[-1] == "gliner2.5-small"
        and (args.calibration or getattr(args, "fit_calibration", None))
    ):
        raise ValueError("GLiNER attributes do not return full probability distributions")
    if args.reasoning == "thor" and "flan-t5-base" not in names:
        raise ValueError("THOR reasoning requires Flan-T5")
    return names


def create(name, args) -> Adapter:
    module = import_module(f"cot_gen.models.{MODELS[name].module}")
    return module.Model(args)
