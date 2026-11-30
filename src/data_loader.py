"""Dataset download, conversion, and optional local persistence."""

from pathlib import Path
from typing import Any

import pandas as pd
from datasets import DatasetDict, load_dataset

from src.config import ROOT_DIR


def load_ag_news(dataset_name: str = "SetFit/ag_news") -> DatasetDict:
    """Download or load the AG News dataset from the Hugging Face cache."""
    dataset = load_dataset(dataset_name)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a DatasetDict from {dataset_name}")
    required_splits = {"train", "test"}
    if not required_splits.issubset(dataset.keys()):
        raise ValueError(f"Dataset {dataset_name} must contain train and test splits")
    return dataset


def split_to_frame(
    split: Any,
    text_column: str = "text",
    label_column: str = "label",
) -> pd.DataFrame:
    """Convert one Hugging Face split to a validated DataFrame."""
    frame = split.to_pandas()
    missing = {text_column, label_column}.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset split is missing required columns: {sorted(missing)}")
    frame = frame[[text_column, label_column]].rename(
        columns={text_column: "text", label_column: "label"}
    )
    if frame["text"].isna().any() or frame["label"].isna().any():
        raise ValueError("Dataset contains missing text or labels")
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(int)
    return frame.reset_index(drop=True)


def save_split(frame: pd.DataFrame, path: str | Path) -> Path:
    """Persist a processed split as CSV, creating its parent directory."""
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return output_path
