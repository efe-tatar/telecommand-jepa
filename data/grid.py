"""The shared 30-second time grid. Every pipeline stage uses these functions to turn
timestamps into step indices, so signals, labels and telecommands line up exactly.

Conventions (see docs/data_pipeline.md):
- Step i is the instant  T0 + i * 30 s.  Steps run from 0 to N_STEPS - 1.
- A raw sample at time s is first visible at step ceil((s - T0) / 30 s): the first step at
  or after it. Signals are forward-filled from there, a telecommand sent at s belongs to
  that step, and a labelled interval [start, end] covers steps step_of(start) .. step_of(end).
  Using "first step at or after" everywhere means nothing is ever seen before it happened.
- A patch (one token) is PATCH consecutive steps: patch p covers steps [p*PATCH, (p+1)*PATCH).
"""
import numpy as np
import pandas as pd

from data.splits import SPLITS

T0 = pd.Timestamp("2000-01-01 00:00:00")
STEP = pd.Timedelta(seconds=30)
END = SPLITS["test"][1]                      # 2014-01-01, exclusive
N_STEPS = (END - T0) // STEP                 # 14,728,320 steps (5,114 days x 2,880)
PATCH = 16                                   # steps per token: 16 x 30 s = 8 minutes

_STEP_NS = STEP.value
_T0_NS = T0.value


def step_of(times) -> np.ndarray:
    """Index of the first grid step at or after each timestamp (ceil). Works on a single
    timestamp, a DatetimeIndex, a Series or a datetime64 array; returns int64."""
    # pandas 3 may store times in s/ms/us: always convert to nanoseconds before using integers.
    if isinstance(times, (str, pd.Timestamp, np.datetime64)):
        return int(-((_T0_NS - pd.Timestamp(times).as_unit("ns").value) // _STEP_NS))
    ns = pd.DatetimeIndex(times).as_unit("ns").asi8
    return -((_T0_NS - ns) // _STEP_NS)      # ceil division for int64


def time_of(steps) -> pd.DatetimeIndex | pd.Timestamp:
    """Timestamp of grid step(s)."""
    if np.isscalar(steps):
        return T0 + int(steps) * STEP
    return pd.DatetimeIndex(_T0_NS + np.asarray(steps, dtype=np.int64) * _STEP_NS)


def split_steps(name: str) -> tuple[int, int]:
    """[first, last) step indices of a split ('train', 'val' or 'test')."""
    start, end = SPLITS[name]
    return int(step_of(start)), int(step_of(end))
