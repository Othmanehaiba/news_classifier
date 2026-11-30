"""Training entry point for the AG News mean-embedding classifier."""

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.data_loader import load_ag_news, split_to_frame
from src.embeddings import embedding_matrix
from src.models import MeanEmbeddingClassifier
from src.preprocessing import build_vocabulary, encode_labels, encode_texts


def set_seed(seed: int) -> None:
    """Set random seeds for repeatable data splits and model initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(
    texts: list[list[int]],
    labels: list[int],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.tensor(texts, dtype=torch.long), torch.tensor(labels)),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def train(config: dict[str, Any]) -> Path:
    """Train with validation-based early stopping and save a loadable checkpoint."""
    settings = config["training"]
    preprocessing = config["preprocessing"]
    set_seed(int(settings["seed"]))
    dataset = load_ag_news(config["dataset"]["name"])
    frame = split_to_frame(
        dataset["train"],
        config["dataset"]["text_column"],
        config["dataset"]["label_column"],
    )
    labels = encode_labels(frame["label"].tolist(), len(config["dataset"]["labels"]))
    train_indices, validation_indices = train_test_split(
        np.arange(len(frame)),
        test_size=float(settings["validation_fraction"]),
        random_state=int(settings["seed"]),
        stratify=labels,
    )
    vocabulary = build_vocabulary(
        frame.iloc[train_indices]["text"],
        max_size=int(preprocessing["max_vocab_size"]),
        min_frequency=int(preprocessing["min_token_frequency"]),
        lowercase=bool(preprocessing["lowercase"]),
    )
    encoded = encode_texts(
        frame["text"],
        vocabulary,
        max_length=int(preprocessing["max_sequence_length"]),
        lowercase=bool(preprocessing["lowercase"]),
    )
    encoded_labels = np.asarray(labels)
    batch_size = int(settings["batch_size"])
    train_loader = _make_loader(
        [encoded[index] for index in train_indices],
        encoded_labels[train_indices].tolist(),
        batch_size,
        shuffle=True,
    )
    validation_loader = _make_loader(
        [encoded[index] for index in validation_indices],
        encoded_labels[validation_indices].tolist(),
        batch_size,
        shuffle=False,
    )

    model_settings = config["model"]
    pretrained_weights = None
    if model_settings["use_pretrained_embeddings"]:
        from gensim.models import Word2Vec

        word2vec_path = Path(config["paths"]["word2vec_model"])
        if not word2vec_path.is_file():
            raise FileNotFoundError(
                f"Word2Vec model not found at {word2vec_path}; "
                "run `python -m src.embeddings` first"
            )
        word2vec = Word2Vec.load(str(word2vec_path))
        matrix = embedding_matrix(
            vocabulary,
            word2vec,
            embedding_dim=int(model_settings["embedding_dim"]),
        )
        pretrained_weights = torch.from_numpy(matrix)
    model = MeanEmbeddingClassifier(
        vocab_size=len(vocabulary),
        embedding_dim=int(model_settings["embedding_dim"]),
        hidden_dim=int(model_settings["hidden_dim"]),
        num_classes=len(config["dataset"]["labels"]),
        dropout=float(model_settings["dropout"]),
        embedding_weights=pretrained_weights,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(int(settings["epochs"])):
        model.train()
        for batch_texts, batch_labels in train_loader:
            batch_texts, batch_labels = batch_texts.to(device), batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_texts), batch_labels)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch_texts, batch_labels in validation_loader:
                batch_texts, batch_labels = batch_texts.to(device), batch_labels.to(device)
                total_loss += criterion(model(batch_texts), batch_labels).item() * len(batch_labels)
        validation_loss = total_loss / len(validation_loader.dataset)
        print(f"epoch {epoch + 1}/{settings['epochs']} - val_loss: {validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(settings["patience"]):
                break

    if best_state is None:
        raise RuntimeError("Training completed without a valid model checkpoint")
    output_path = Path(config["paths"]["checkpoint"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "vocabulary": vocabulary,
            "model_config": {
                "embedding_dim": int(model_settings["embedding_dim"]),
                "hidden_dim": int(model_settings["hidden_dim"]),
                "num_classes": len(config["dataset"]["labels"]),
                "dropout": float(model_settings["dropout"]),
            },
            "labels": config["dataset"]["labels"],
            "preprocessing": preprocessing,
        },
        output_path,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AG News classifier")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(f"Saved checkpoint: {train(load_config(args.config))}")


if __name__ == "__main__":
    main()
