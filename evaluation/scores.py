"""The score contract: what every model (5-sigma baseline, forecaster, JEPA, with or without
telecommands) hands to the evaluation code. Everything after this point is shared:

    model -> Scores -> threshold -> merge alarms -> 0/1 -> ESA metrics

A Scores object is a (steps, channels) array on the 30 s grid of data/grid.py:
values[i, c] is the anomaly score of channel c at grid step start_step + i, higher = more
anomalous. No NaN or infinite values: a model scoring the start of a split must take its
context from the data before it (e.g. the end of validation for the first test steps).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.grid import N_STEPS, PATCH, split_steps, time_of


@dataclass(frozen=True)
class Scores:
    values: np.ndarray            # (n_steps, n_channels), float
    start_step: int               # grid step of values[0]
    channels: tuple[str, ...]     # column names, e.g. ("channel_41", ...)

    def __post_init__(self):
        v = self.values
        if v.ndim != 2:
            raise ValueError(f"values must be 2-D (steps, channels), got shape {v.shape}")
        if not np.issubdtype(v.dtype, np.floating):
            raise ValueError(f"values must be floats, got {v.dtype}")
        if v.shape[1] != len(self.channels):
            raise ValueError(f"{v.shape[1]} columns but {len(self.channels)} channel names")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("channel names must be unique")
        if not np.isfinite(v).all():
            n = int((~np.isfinite(v)).sum())
            raise ValueError(f"{n} NaN or infinite scores: every step needs a score")
        if self.start_step < 0 or self.end_step > N_STEPS:
            raise ValueError(f"steps [{self.start_step}, {self.end_step}) outside the grid [0, {N_STEPS})")
        object.__setattr__(self, "channels", tuple(self.channels))

    @property
    def end_step(self) -> int:
        """First grid step after the last score (exclusive)."""
        return self.start_step + self.values.shape[0]

    def times(self) -> pd.DatetimeIndex:
        """Timestamp of every row."""
        return time_of(np.arange(self.start_step, self.end_step))

    def check_covers(self, split: str) -> None:
        """Raise unless the scores cover exactly the given split ('val' or 'test')."""
        first, last = split_steps(split)
        if (self.start_step, self.end_step) != (first, last):
            raise ValueError(f"scores cover steps [{self.start_step}, {self.end_step}), "
                             f"{split} is [{first}, {last})")

    @classmethod
    def from_patches(cls, patch_scores: np.ndarray, start_step: int, channels) -> "Scores":
        """Models that score one value per patch: repeat each patch score over its 16 steps."""
        if start_step % PATCH:
            raise ValueError(f"start_step {start_step} is not on a patch boundary (multiple of {PATCH})")
        return cls(np.repeat(np.asarray(patch_scores, dtype=np.float32), PATCH, axis=0),
                   start_step, tuple(channels))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, values=self.values, start_step=self.start_step,
                            channels=np.array(self.channels))

    @classmethod
    def load(cls, path: str | Path) -> "Scores":
        with np.load(path) as f:
            return cls(f["values"], int(f["start_step"]), tuple(str(c) for c in f["channels"]))
