"""Opt-in remote classifier. No API calls inside the DataLoader."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from cot_gen.schemas import Prediction

MODEL = "jev-1.16.0"
URL = "https://api.typesafe.ai/v1/systemone"
QUESTIONS = {
    "expression": {
        "type": "choice",
        "instructions": "How is sentiment towards the marked target expressed?",
        "criteria": {
            "implicit": "Inferred without an explicit sentiment marker",
            "explicit": "An explicit expression of sentiment is present",
        },
    },
    "polarity": {
        "type": "choice",
        "instructions": "Classify the sentiment towards the marked target.",
        "criteria": {
            "negative": "Unfavorable",
            "neutral": "Neutral or no clear preference",
            "positive": "Favorable",
        },
    },
}


def credential() -> str:
    """Prefer process variables, then .env. Accept the previous name in either."""
    names = ("TYPESAFE_JEV_API_KEY", "TYPESAFE_API_KEY")
    for name in names:
        if key := os.environ.get(name, "").strip():
            return key
    values = dotenv_values(Path(".env"), interpolate=False)
    for name in names:
        if key := (values.get(name) or "").strip():
            return key
    raise ValueError("Missing TYPESAFE_JEV_API_KEY")


class Model:
    def __init__(self, args):
        if not args.allow_remote:
            raise ValueError("Remote access disabled")
        self.key = credential()

    def classify(self, text, span):
        body = {"model": MODEL, "state": span.mark(text), "questions": QUESTIONS}
        request = Request(
            URL,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urlopen(request, timeout=30) as response:
            answers = json.load(response)["answers"]
        expression = answers["expression"]
        if expression["choice"] not in ("implicit", "explicit"):
            raise ValueError("Invalid Jev expression")
        return Prediction(
            start=span.start,
            end=span.end,
            implicit=expression["choice"] == "implicit",
            implicit_probability=expression["probabilities"]["implicit"],
            polarity=answers["polarity"]["choice"],
            polarity_probabilities=answers["polarity"]["probabilities"],
        )

    def predict(self, texts, targets):
        return [
            [self.classify(t, a) for a in spans] for t, spans in zip(texts, targets, strict=True)
        ]
