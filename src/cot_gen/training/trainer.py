"""Small explicit PyTorch loop. Accumulate only batches that carry supervision."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cot_gen.data.dataset import AspectDataset
from cot_gen.evaluation.metrics import evaluate
from cot_gen.models.registry import MODELS, create
from cot_gen.tracking import track


def update(optimizer, parameters, count):
    for p in parameters:
        if p.grad is not None:
            p.grad.div_(count)
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def epoch(model, loader, optimizer=None, accumulate=1):
    training = optimizer is not None
    model.train(training)
    parameters = [p for p in model.parameters() if p.requires_grad]
    losses = []
    pending = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader, 1):
            if training and index % 250 == 0:
                print(f"Training batch {index}/{len(loader)}", flush=True)
            parts = []
            for loss in model.loss_parts(batch):
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                if training:
                    loss.backward()
                parts.append(loss.item())
            if not parts:
                continue
            losses.append(sum(parts))
            if training:
                pending += 1
                if pending == accumulate:
                    update(optimizer, parameters, pending)
                    pending = 0
    if pending:
        update(optimizer, parameters, pending)
    if not losses:
        raise ValueError("No supervised examples in this split")
    return sum(losses) / len(losses)


def train(args):
    args.training_method = args.training_method or MODELS[args.model].training
    with track(args) as run_log:
        train_epochs(args, run_log)


def train_epochs(args, run_log):
    torch.manual_seed(args.seed)

    def loader(split):
        data = AspectDataset(args.dataset, split, domain=args.domain)
        return DataLoader(
            data,
            batch_size=args.batch_size,
            shuffle=split == "train",
            collate_fn=MODELS[args.model].collate_fn,
            num_workers=0,
        )

    train_loader, valid_loader = loader("train"), loader("validation")
    output = args.output or Path("artifacts/runs") / args.model
    if output.exists():
        raise ValueError("Run directory exists. Choose a new --output.")
    if run_log:
        run_log.metrics(
            {
                "train_sentences": len(train_loader.dataset),
                "validation_sentences": len(valid_loader.dataset),
            }
        )
    model = create(args.model, args)
    if getattr(model, "features", None):
        model.features.fit(train_loader.dataset.examples)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, foreach=False
    )
    output.mkdir(parents=True)
    (output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    best = float("inf")
    for number in range(1, args.epochs + 1):
        loss = epoch(model, train_loader, optimizer, args.accumulate)
        val = epoch(model, valid_loader)
        record = {"epoch": number, "train_loss": loss, "validation_loss": val}
        if args.model == "bert" and hasattr(model, "bio"):
            predictions = []
            for batch in valid_loader:
                predictions.extend(
                    model.predict(
                        batch.texts,
                        batch.targets,
                        sentence_ids=[r.sentence_id for r in batch.examples],
                    )
                )
            scores = evaluate(valid_loader.dataset.examples, predictions, "gold")
            record.update(
                {k: scores[k] for k in ("implicitness_macro_f1", "F1_SA", "F1_ISA", "F1_ESA")}
            )
        print(json.dumps(record), flush=True)
        with (output / "history.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        if run_log:
            run_log.epoch(record)
        primary = record.get("implicitness_macro_f1")
        criterion = -primary if primary is not None else val
        if criterion < best:
            model.save(output)
            best = criterion
            (output / "best.json").write_text(json.dumps(record))
    if run_log:
        run_log.checkpoint(output)
        if args.register_as:
            run_log.register(args.register_as)
        (output / "mlflow-run-id").write_text(run_log.id + "\n")
