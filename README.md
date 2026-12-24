# JEPA for spacecraft telemetry anomaly detection

Master's research project: self-supervised JEPA (Joint-Embedding Predictive Architecture)
models for anomaly detection on ESA-ADB Mission1 telemetry.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev          # creates .venv from uv.lock
cp .env.example .env         # then set DATASET_ROOT to your ESA-Mission1 folder
uv run python paths.py       # checks that the dataset is found
```

## Layout

- `paths.py` - all filesystem paths, derived from the roots in `.env`
- `data/esa.py` - loaders for channels (read directly from zips), labels and anomaly types
- `data/exploration/` - exploratory analyses (`uv run python -m data.exploration.anomaly_overview`)
- `models/`, `detect/`, `evaluation/` - to come

Generated files (processed data, figures, checkpoints) go to `WORK_ROOT` (default `outputs/`), never into the dataset.
