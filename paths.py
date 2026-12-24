"""Single source of truth for filesystem locations.

Roots come from `.env` (machine-specific); everything else is derived here
from the known ESA-ADB layout. Import from this module instead of hard-coding paths:

    from paths import CHANNELS_DIR, LABELS_CSV

Run `python paths.py` to check that the dataset is where `.env` says it is.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")


def _env_path(name: str, default: Path | None = None) -> Path:
    value = os.environ.get(name, "").strip()
    if value:
        return Path(value).expanduser().resolve()
    if default is not None:
        return default
    raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")


# --- Raw dataset (read-only) -------------------------------------------------
DATASET_ROOT = _env_path("DATASET_ROOT")

CHANNELS_DIR = DATASET_ROOT / "channels"            # channel_<n>.zip
TELECOMMANDS_DIR = DATASET_ROOT / "telecommands"    # telecommand_<n>.zip
CHANNELS_CSV = DATASET_ROOT / "channels.csv"
TELECOMMANDS_CSV = DATASET_ROOT / "telecommands.csv"
LABELS_CSV = DATASET_ROOT / "labels.csv"
ANOMALY_TYPES_CSV = DATASET_ROOT / "anomaly_types.csv"

# --- Generated artifacts (writable) ------------------------------------------
WORK_ROOT = _env_path("WORK_ROOT", default=REPO_ROOT / "outputs")

PROCESSED_DIR = WORK_ROOT / "processed"      # extracted / resampled / normalised data
CHECKPOINTS_DIR = WORK_ROOT / "checkpoints"
RUNS_DIR = WORK_ROOT / "runs"                # logs, metrics, figures per experiment
FIGURES_DIR = WORK_ROOT / "figures"          # exploration / paper figures


def ensure_work_dirs() -> None:
    """Create the writable output directories (never touches the raw dataset)."""
    for d in (PROCESSED_DIR, CHECKPOINTS_DIR, RUNS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    raw = {
        "DATASET_ROOT": DATASET_ROOT,
        "CHANNELS_DIR": CHANNELS_DIR,
        "TELECOMMANDS_DIR": TELECOMMANDS_DIR,
        "CHANNELS_CSV": CHANNELS_CSV,
        "TELECOMMANDS_CSV": TELECOMMANDS_CSV,
        "LABELS_CSV": LABELS_CSV,
        "ANOMALY_TYPES_CSV": ANOMALY_TYPES_CSV,
    }
    for name, p in raw.items():
        print(f"[{'ok' if p.exists() else 'MISSING'}] {name:18} {p}")
    print(f"[work]  WORK_ROOT          {WORK_ROOT}")
