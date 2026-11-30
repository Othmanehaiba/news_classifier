"""Word2Vec training and vocabulary-aligned embedding matrix creation."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from gensim.models import Word2Vec

from src.config import load_config
from src.data_loader import load_ag_news, split_to_frame
from src.preprocessing import build_vocabulary, tokenize


def train_word2vec(
    texts: list[str],
    output_path: str | Path,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    workers: int = 4,
    sg: int = 1,
    epochs: int = 10,
) -> Word2Vec:
    """Train and save Word2Vec vectors from the provided documents."""
    if not texts:
        raise ValueError("Cannot train Word2Vec on an empty corpus")
    sentences = [tokens for text in texts if (tokens := tokenize(text))]
    if not sentences:
        raise ValueError("The corpus contains no tokens")
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
        epochs=epochs,
        seed=42,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination))
    return model


def embedding_matrix(
    vocabulary: dict[str, int],
    word2vec_model: Word2Vec,
    embedding_dim: int | None = None,
) -> np.ndarray:
    """Create an indexed matrix, leaving unknown words as zero vectors."""
    dimension = embedding_dim or word2vec_model.vector_size
    if dimension != word2vec_model.vector_size:
        raise ValueError("embedding_dim must match the Word2Vec vector size")
    matrix = np.zeros((len(vocabulary), dimension), dtype=np.float32)
    for token, index in vocabulary.items():
        if token in word2vec_model.wv:
            matrix[index] = word2vec_model.wv[token]
    return matrix


def _train_from_config(config: dict[str, Any]) -> None:
    dataset = load_ag_news(config["dataset"]["name"])
    frame = split_to_frame(
        dataset["train"],
        config["dataset"]["text_column"],
        config["dataset"]["label_column"],
    )
    settings = config["word2vec"]
    train_word2vec(
        frame["text"].tolist(),
        config["paths"]["word2vec_model"],
        **settings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AG News Word2Vec embeddings")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    _train_from_config(load_config(args.config))


if __name__ == "__main__":
    main()
