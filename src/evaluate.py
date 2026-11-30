"""Evaluation utilities and official test-split evaluation entry point."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.data_loader import load_ag_news, split_to_frame
from src.models import MeanEmbeddingClassifier
from src.preprocessing import encode_labels, encode_texts


def load_model(checkpoint_path: str | Path) -> tuple[MeanEmbeddingClassifier, dict[str, Any]]:
    """Load model weights and inference metadata from a training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    vocabulary = checkpoint["vocabulary"]
    model = MeanEmbeddingClassifier(vocab_size=len(vocabulary), **model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the saved checkpoint on the official AG News test split."""
    model, checkpoint = load_model(config["paths"]["checkpoint"])
    dataset = load_ag_news(config["dataset"]["name"])
    frame = split_to_frame(
        dataset["test"],
        config["dataset"]["text_column"],
        config["dataset"]["label_column"],
    )
    preprocessing = checkpoint["preprocessing"]
    features = encode_texts(
        frame["text"],
        checkpoint["vocabulary"],
        max_length=int(preprocessing["max_sequence_length"]),
        lowercase=bool(preprocessing["lowercase"]),
    )
    labels = encode_labels(
        frame["label"].tolist(),
        num_classes=len(checkpoint["labels"]),
    )
    loader = DataLoader(
        TensorDataset(torch.tensor(features, dtype=torch.long)),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
    )
    predictions = []
    with torch.inference_mode():
        for (batch,) in loader:
            predictions.extend(model(batch).argmax(dim=1).tolist())

    label_ids = list(range(len(checkpoint["labels"])))
    report = {
        "accuracy": accuracy_score(labels, predictions),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=label_ids,
            target_names=checkpoint["labels"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=label_ids
        ).tolist(),
        "labels": checkpoint["labels"],
        "test_examples": len(labels),
    }
    output_path = Path(config["paths"]["metrics_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Test accuracy: {report['accuracy']:.4f}")
    print(f"Saved metrics: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the AG News classifier")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
