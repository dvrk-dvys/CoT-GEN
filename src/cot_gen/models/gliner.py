"""Native GLiNER2.5 span attributes. No separate attribute supervision."""

from gliner2 import AttributeGroup, AutoExtractor

from cot_gen.schemas import POLARITIES, Prediction

from .base import device_for

BACKBONE = "fastino/gliner2.5-small-v1"


class Model:
    def __init__(self, args):
        self.model = AutoExtractor.from_pretrained(
            BACKBONE, map_location=device_for(args.device), local_files_only=not args.download
        )
        self.model.eval()
        self.schema = (
            self.model.create_schema()
            .entities(
                {
                    "aspect": (
                        "A word or phrase naming who or what the writer expresses an opinion "
                        "about, directly or indirectly. Targets include people, creators, "
                        "communities, affinity groups, cohorts, movements, beliefs, behaviors, "
                        "events, posts, products, services, and features. Select the target "
                        "itself, not a group merely mentioned as the audience or speaker."
                    )
                }
            )
            .entity_attributes(
                {
                    "sentiment": AttributeGroup(list(POLARITIES), qualify_labels=True),
                    "sentiment expression": AttributeGroup(
                        ["explicit", "implicit"], qualify_labels=True
                    ),
                }
            )
        )

    def predict(self, texts, targets=None):
        if targets is not None:
            raise ValueError("GLiNER requires raw text")
        result = []
        for text in texts:
            entities = self.model.extract(
                text, self.schema, include_spans=True, include_confidence=True
            )["entities"]
            row = []
            for e in entities.get("aspect", []):
                start, end = e["start"], e["end"]
                if text[start:end] != e["text"]:
                    raise ValueError("GLiNER returned mismatched offsets")
                expression = e["sentiment expression"]["label"]
                if expression not in ("implicit", "explicit"):
                    raise ValueError("Unexpected GLiNER attribute")
                row.append(
                    Prediction(
                        start=start,
                        end=end,
                        polarity=e["sentiment"]["label"],
                        implicit=expression == "implicit",
                    )
                )
            result.append(row)
        return result
