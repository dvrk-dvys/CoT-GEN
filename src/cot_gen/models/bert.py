"""One shared encoder. BIO detects mentions, two heads classify each exact occurrence."""

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from cot_gen.data.information import COLUMNS, FusionFeatures
from cot_gen.schemas import POLARITIES, Prediction, Span

from .base import device_for

BACKBONE = "bert-base-uncased"
OUTSIDE, BEGIN, INSIDE = range(3)
IGNORE = -100


def align(offsets, aspects):
    tags = [OUTSIDE if e > s else IGNORE for s, e in offsets]
    groups = []
    for a in aspects:
        positions = [i for i, (s, e) in enumerate(offsets) if e > s and s < a.end and a.start < e]
        if not positions:
            raise ValueError(f"No tokens for span {a.key}")
        # A partial token cannot be an exact BIO training label. Keep the
        # original character span for scoring and pool its overlapping tokens.
        exact = offsets[positions[0]][0] == a.start and offsets[positions[-1]][1] == a.end
        for i in positions:
            tags[i] = INSIDE if exact and tags[i] == OUTSIDE else IGNORE
        if tags[positions[0]] != IGNORE:
            tags[positions[0]] = BEGIN
        groups.append(positions)
    return tags, groups


def decode(offsets, tags):
    spans = []
    active = False
    for (s, e), tag in zip(offsets, tags, strict=True):
        if e <= s or tag == OUTSIDE:
            active = False
        elif tag == BEGIN or not active:
            spans.append(Span(start=s, end=e))
            active = True
        else:
            spans[-1] = Span(start=spans[-1].start, end=e)
    return spans


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = device_for(args.device)
        self.max_length = args.max_length
        local = not args.download
        self.tokenizer = AutoTokenizer.from_pretrained(
            BACKBONE, use_fast=True, local_files_only=local
        )
        self.encoder = AutoModel.from_pretrained(
            BACKBONE, local_files_only=local, use_safetensors=True
        )
        size = self.encoder.config.hidden_size
        self.bio = nn.Linear(size, 3)
        self.features = None
        self.section_id = getattr(args, "section_id", None)
        if args.checkpoint and (args.checkpoint / "fusion.json").exists():
            self.features = FusionFeatures.load(args.checkpoint / "fusion.json")
        elif getattr(args, "features", "none") != "none":
            self.features = FusionFeatures(args.features)
        width = 2 * size
        if self.features:
            self.numeric = nn.Sequential(nn.Linear(len(COLUMNS), 32), nn.GELU())
            self.fusion = nn.Sequential(nn.Linear(width + 32, 128), nn.GELU())
            width = 128
        self.implicit = nn.Linear(width, 2)
        self.polarity = nn.Linear(width, 3)
        if args.checkpoint:
            self.load_state_dict(load_file(str(args.checkpoint / "bert.safetensors")))
        self.to(self.device)

    def encode(self, texts):
        encoded = self.tokenizer(
            texts, padding=True, return_offsets_mapping=True, return_tensors="pt"
        )
        if encoded.input_ids.size(1) > min(
            self.max_length, self.encoder.config.max_position_embeddings
        ):
            raise ValueError("Sentence exceeds --max-length. Split it or increase the limit.")
        offsets = encoded.pop("offset_mapping").tolist()
        hidden = self.encoder(**encoded.to(self.device)).last_hidden_state
        return hidden, self.bio(hidden), offsets

    def classify(self, sequence, positions, text, span, sid, training=False):
        pooled = torch.cat([sequence[0], sequence[positions].mean(0)])
        if self.features:
            values = self.features.vector(text, span, sid, training)
            numeric = self.numeric(pooled.new_tensor(values))
            pooled = self.fusion(torch.cat([pooled, numeric]))
        return self.implicit(pooled), self.polarity(pooled)

    def loss(self, batch):
        hidden, bio, offsets = self.encode(batch.texts)
        tags, imp, pol = [], [], []
        for row, ex in enumerate(batch.examples):
            labels, groups = align(offsets[row], ex.aspects)
            tags.append(labels)
            for a, pos in zip(ex.aspects, groups, strict=True):
                if a.polarity == "conflict":
                    continue
                i, p = self.classify(
                    hidden[row], pos, ex.text, a, ex.sentence_id, ex.split == "train"
                )
                pol.append((p, POLARITIES.index(a.polarity)))
                if a.implicit is not None:
                    imp.append((i, int(a.implicit)))
        gold = torch.tensor(tags, device=self.device)
        total = (
            F.cross_entropy(bio.flatten(0, 1), gold.flatten())
            if gold.ne(IGNORE).any()
            else bio.sum() * 0
        )
        for terms in (imp, pol):
            if terms:
                logits, ids = zip(*terms)
                total = total + F.cross_entropy(
                    torch.stack(logits), torch.tensor(ids, device=self.device)
                )
        return total

    def loss_parts(self, batch):
        yield self.loss(batch)

    @torch.inference_mode()
    def predict(self, texts, targets=None, *, sentence_ids=None):
        self.eval()
        hidden, bio, offsets = self.encode(texts)
        if targets is None:
            targets = [
                decode(mapping, pred)
                for mapping, pred in zip(offsets, bio.argmax(-1).tolist(), strict=True)
            ]
        result = []
        for row, spans in enumerate(targets):
            _, groups = align(offsets[row], spans)
            predictions = []
            for a, pos in zip(spans, groups, strict=True):
                sid = sentence_ids[row] if sentence_ids else (self.section_id or "")
                i, p = self.classify(hidden[row], pos, texts[row], a, sid)
                prob = i.softmax(-1)[1].item()
                predictions.append(
                    Prediction(
                        start=a.start,
                        end=a.end,
                        implicit=prob >= 0.5,
                        implicit_probability=prob,
                        polarity=POLARITIES[p.argmax().item()],
                        polarity_probabilities=dict(zip(POLARITIES, p.softmax(-1).tolist())),
                    )
                )
            result.append(predictions)
        return result

    def save(self, path):
        if self.features:
            self.features.save(path / "fusion.json")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(path / "bert.safetensors"),
        )
