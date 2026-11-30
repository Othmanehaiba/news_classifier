"""Text normalization, tokenization, and vocabulary encoding."""

import re
from collections import Counter
from typing import Iterable, Sequence


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[''][a-z0-9]+)?")


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Tokenize text with a deterministic, dependency-free word pattern."""
    normalized = text.lower() if lowercase else text
    return TOKEN_PATTERN.findall(normalized)


def build_vocabulary(
    texts: Iterable[str],
    max_size: int = 50_000,
    min_frequency: int = 1,
    lowercase: bool = True,
) -> dict[str, int]:
    """Build a frequency-ranked vocabulary with reserved padding and unknown IDs."""
    if max_size < 2:
        raise ValueError("max_size must leave room for PAD and UNK tokens")
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text, lowercase=lowercase))
    tokens = [
        token
        for token, count in counts.most_common()
        if count >= min_frequency and token not in {PAD_TOKEN, UNK_TOKEN}
    ][: max_size - 2]
    return {token: index for index, token in enumerate([PAD_TOKEN, UNK_TOKEN, *tokens])}


def encode_texts(
    texts: Iterable[str],
    vocabulary: dict[str, int],
    max_length: int,
    lowercase: bool = True,
) -> list[list[int]]:
    """Encode and right-pad/truncate texts to a fixed sequence length."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    if PAD_TOKEN not in vocabulary or UNK_TOKEN not in vocabulary:
        raise ValueError("Vocabulary must contain reserved PAD and UNK tokens")
    pad_id = vocabulary[PAD_TOKEN]
    unknown_id = vocabulary[UNK_TOKEN]
    encoded = []
    for text in texts:
        ids = [vocabulary.get(token, unknown_id) for token in tokenize(text, lowercase)]
        ids = ids[:max_length]
        encoded.append(ids + [pad_id] * (max_length - len(ids)))
    return encoded


def encode_labels(labels: Sequence[int], num_classes: int = 4) -> list[int]:
    """Validate integer class labels and return a plain Python list."""
    encoded = [int(label) for label in labels]
    invalid = sorted({label for label in encoded if not 0 <= label < num_classes})
    if invalid:
        raise ValueError(f"Labels outside [0, {num_classes - 1}]: {invalid}")
    return encoded
