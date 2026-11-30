"""Helpers for model-backed application inference."""

from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate import load_model  # noqa: E402
from src.preprocessing import encode_texts  # noqa: E402


def predict(text: str, checkpoint_path: str | Path) -> tuple[str, list[float]]:
    """Return the predicted class label and per-class probabilities."""
    if not text.strip():
        raise ValueError("Article text must not be empty")
    model, checkpoint = load_model(checkpoint_path)
    preprocessing = checkpoint["preprocessing"]
    features = encode_texts(
        [text],
        checkpoint["vocabulary"],
        max_length=int(preprocessing["max_sequence_length"]),
        lowercase=bool(preprocessing["lowercase"]),
    )
    with torch.inference_mode():
        probabilities = torch.softmax(
            model(torch.tensor(features, dtype=torch.long)), dim=1
        )[0].tolist()
    prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
    return checkpoint["labels"][prediction], probabilities
