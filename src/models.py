"""PyTorch architectures for text classification."""

import torch
from torch import nn


class MeanEmbeddingClassifier(nn.Module):
    """Classify a document by pooling its non-padding token embeddings."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.3,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embedding_weights is not None:
            if tuple(embedding_weights.shape) != (vocab_size, embedding_dim):
                raise ValueError("Embedding weights must match (vocab_size, embedding_dim)")
            with torch.no_grad():
                self.embedding.weight.copy_(embedding_weights)
        self.embedding.weight.requires_grad = not freeze_embeddings
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids.ne(0).unsqueeze(-1)
        embeddings = self.embedding(token_ids)
        summed = (embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return self.classifier(summed / counts)
