from typing import Protocol

from cot_gen.schemas import Prediction, Span


class Adapter(Protocol):
    def predict(self, texts: list[str], targets: list[list[Span]] | None) -> list[list[Prediction]]:
        """One prediction list per text. None requests extraction from raw text."""
        ...


def device_for(request):
    import torch

    available = torch.backends.mps.is_available()
    if request == "mps" and not available:
        raise ValueError("MPS unavailable. Use native macOS or select --device cpu")
    return ("mps" if available else "cpu") if request == "auto" else request
