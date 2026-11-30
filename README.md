# AG News Classifier

A modular four-class news article classification project using
[`SetFit/ag_news`](https://huggingface.co/datasets/SetFit/ag_news). Labels are
mapped as `0: World`, `1: Sports`, `2: Business`, and `3: Sci/Tech`.

The project includes reusable data loading and preprocessing utilities, a
PyTorch mean-embedding classifier, optional Word2Vec embeddings, evaluation,
and a Streamlit inference app. The notebooks provide focused exploration and
experiment entry points.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Hugging Face dataset is downloaded on first use and cached by `datasets`.
Set `HF_HOME` if you want to move that cache.

## Train and evaluate

From the repository root:

```bash
python -m src.train --config config.yaml
python -m src.evaluate --config config.yaml
```

Training saves the model checkpoint and vocabulary under `artifacts/models/`.
Evaluation writes a JSON report to `artifacts/metrics/`. The `train` command
uses the configured training split and holds out a validation subset; the
official test split is reserved for evaluation.

To train Word2Vec vectors separately:

```bash
python -m src.embeddings --config config.yaml
```

## Run the application

```bash
streamlit run app/app.py
```

The app loads the checkpoint configured in `config.yaml`. Train a model first.

## Configuration

`config.yaml` controls dataset, preprocessing, model, training, and artifact
locations. Paths are resolved relative to the repository root, not the current
working directory.

## Project layout

- `src/`: reusable data, preprocessing, embedding, model, training, and
  evaluation code.
- `app/`: Streamlit inference interface.
- `notebooks/`: EDA and experiment/comparison notebooks.
- `data/`: optional local raw and processed data.
- `artifacts/`: generated embeddings, model checkpoints, and metrics.

Generated data and artifacts are intentionally excluded from version control.
