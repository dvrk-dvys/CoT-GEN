"""Small explicit PyTorch loop. Accumulate only batches that carry supervision."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cot_gen.data.dataset import AspectDataset
from cot_gen.models.registry import MODELS, create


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
        for batch in loader:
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
    model = create(args.model, args)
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
        print(json.dumps(record), flush=True)
        with (output / "history.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        if val < best:
            model.save(output)
            best = val
            (output / "best.json").write_text(json.dumps(record))
