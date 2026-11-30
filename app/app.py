"""Streamlit interface for AG News article classification."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config  # noqa: E402
from app.utils import predict  # noqa: E402


st.set_page_config(page_title="AG News Classifier", page_icon="📰")
st.title("AG News Classifier")
st.write("Classify a news article as World, Sports, Business, or Sci/Tech.")

config = load_config()
article = st.text_area("Article text", height=220, placeholder="Paste an article...")
if st.button("Classify", type="primary"):
    if not article.strip():
        st.warning("Enter some article text to classify.")
    elif not Path(config["paths"]["checkpoint"]).is_file():
        st.error("Model checkpoint not found. Train a model before using the app.")
    else:
        label, probabilities = predict(article, config["paths"]["checkpoint"])
        st.subheader(f"Prediction: {label}")
        st.bar_chart(
            {name: score for name, score in zip(config["dataset"]["labels"], probabilities)}
        )
