"""Loaders for the ESA-ADB Mission1 dataset.

Channels are read straight from their zip archives (each holds one pickled
pandas DataFrame), so nothing has to be extracted to disk.

All timestamps are returned as tz-naive UTC, matching the channel indices.
"""
import pickle
import warnings
import zipfile
from functools import lru_cache

import pandas as pd

from paths import ANOMALY_TYPES_CSV, CHANNELS_CSV, CHANNELS_DIR, LABELS_CSV

# Target channels used by the official ESA-ADB evaluation for Mission1 (subsystem_5).
SUBSET_CHANNELS = [f"channel_{i}" for i in range(41, 47)]


@lru_cache(maxsize=8)
def load_channel(name: str) -> pd.Series:
    """One channel as a float32 Series on an irregular DatetimeIndex (~185 MB, ~6 s)."""
    with zipfile.ZipFile(CHANNELS_DIR / f"{name}.zip") as z, z.open(name) as f:
        with warnings.catch_warnings():
            # Pickles were written with an older numpy; harmless deprecation noise.
            warnings.simplefilter("ignore", DeprecationWarning)
            df = pickle.load(f)
    return df[name]


def load_channel_info() -> pd.DataFrame:
    return pd.read_csv(CHANNELS_CSV)


def load_anomaly_types() -> pd.DataFrame:
    return pd.read_csv(ANOMALY_TYPES_CSV)


def load_labels(channels: list[str] | None = None) -> pd.DataFrame:
    """One row per (event ID, channel, interval), joined with the event's type info.

    An event can span several channels and have several intervals per channel.
    """
    labels = pd.read_csv(LABELS_CSV, parse_dates=["StartTime", "EndTime"])
    for col in ("StartTime", "EndTime"):
        labels[col] = labels[col].dt.tz_convert(None)
    if channels is not None:
        labels = labels[labels["Channel"].isin(channels)]
    return labels.merge(load_anomaly_types(), on="ID", how="left").reset_index(drop=True)


def events_table(labels: pd.DataFrame) -> pd.DataFrame:
    """Collapse label rows to one row per event: overall span, channels touched, type info."""
    type_cols = ["Category", "Class", "Subclass", "Dimensionality", "Locality", "Length"]
    ev = labels.groupby("ID").agg(
        StartTime=("StartTime", "min"),
        EndTime=("EndTime", "max"),
        n_channels=("Channel", "nunique"),
        n_intervals=("Channel", "size"),
        **{c: (c, "first") for c in type_cols},
    )
    ev["Duration"] = ev["EndTime"] - ev["StartTime"]
    return ev.sort_values("StartTime")
