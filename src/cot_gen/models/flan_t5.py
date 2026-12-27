"""Target-conditioned Flan-T5, with optional aspect and opinion reasoning hops."""

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from cot_gen.schemas import POLARITIES, Prediction

from .base import device_for

BACKBONE = "google/flan-t5-base"
EXPRESSION = ("explicit", "implicit")


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = device_for(args.device)
        self.max_length = args.max_length
        self.reasoning = args.reasoning
        self.tokenizer = AutoTokenizer.from_pretrained(BACKBONE, local_files_only=not args.download)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            BACKBONE, local_files_only=not args.download, use_safetensors=True
        )
        if args.action == "train":
            config = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=8,
                lora_alpha=16,
                target_modules=["q", "v"],
                lora_dropout=0.05,
            )
            model = get_peft_model(model, config)
        elif args.checkpoint:
            model = PeftModel.from_pretrained(model, str(args.checkpoint))
        self.model = model.to(self.device)

    def inputs(self, texts):
        tokens = self.tokenizer(texts, return_tensors="pt", padding=True)
        if tokens.input_ids.shape[1] > self.max_length:
            raise ValueError("Prompt exceeds --max-length. Increase limit or split the input.")
        return tokens.to(self.device)

    @torch.no_grad()
    def hop(self, prompt):
        # Keep generation deterministic even during adapter training.
        was_training = self.model.training
        self.model.eval()
        try:
            ids = self.model.generate(**self.inputs([prompt]), max_new_tokens=24, do_sample=False)
            return self.tokenizer.decode(ids[0], skip_special_tokens=True)
        finally:
            self.model.train(was_training)

    def prompts(self, text, a):
        context = f"Review: {a.mark(text)}\nFocus on the marked target."
        expression = (
            context
            + " Is the sentiment expressed explicitly or implicitly? Answer explicit or implicit."
        )
        if self.reasoning == "thor":
            aspect = self.hop(context + " What aspect of the target is discussed?")
            context += f" Aspect: {aspect}."
            opinion = self.hop(context + " What does the writer think of that aspect?")
            context += f" Opinion: {opinion}."
        return (
            expression,
            context
            + " What is the sentiment towards the target? Answer negative, neutral or positive.",
        )

    def labels(self, strings):
        tokens = self.inputs(strings)
        return tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)

    def loss_parts(self, batch):
        pairs = []
        for r in batch.examples:
            for a in r.aspects:
                if a.polarity == "conflict":
                    continue
                expr, pol = self.prompts(r.text, a)
                pairs.append((pol, a.polarity))
                if a.implicit is not None:
                    pairs.append((expr, EXPRESSION[int(a.implicit)]))
        # A sentence with 13 targets expands to 26 prompts. Backpropagate
        # through two prompts at once to bound activation memory on the M2.
        for start in range(0, len(pairs), 2):
            prompts, labels = zip(*pairs[start : start + 2])
            loss = self.model(
                **self.inputs(list(prompts)), labels=self.labels(list(labels)), use_cache=False
            ).loss
            yield loss * (len(prompts) / len(pairs))

    def scores(self, prompt, options):
        # Compare complete candidate strings, including multi-token labels.
        labels = self.labels(list(options))
        output = self.model(**self.inputs([prompt] * len(options)), labels=labels, use_cache=False)
        nll = cross_entropy(output.logits.transpose(1, 2), labels, reduction="none")
        return (-nll.sum(1)).softmax(0).tolist()

    @torch.inference_mode()
    def predict(self, texts, targets):
        self.eval()
        result = []
        for text, spans in zip(texts, targets, strict=True):
            predictions = []
            for a in spans:
                expr, pol = self.prompts(text, a)
                prob = self.scores(expr, EXPRESSION)[1]
                dist = dict(zip(POLARITIES, self.scores(pol, POLARITIES)))
                predictions.append(
                    Prediction(
                        start=a.start,
                        end=a.end,
                        implicit=prob >= 0.5,
                        implicit_probability=prob,
                        polarity=max(dist, key=dist.get),
                        polarity_probabilities=dist,
                    )
                )
            result.append(predictions)
        return result

    def save(self, path):
        self.model.save_pretrained(str(path), safe_serialization=True)
