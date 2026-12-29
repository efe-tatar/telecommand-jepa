import numpy as np
import pandas as pd

from data.grid import N_STEPS, PATCH, STEP, T0, split_steps, step_of, time_of


def test_on_grid_timestamp_maps_to_itself():
    assert step_of(T0) == 0
    assert step_of(T0 + 5 * STEP) == 5


def test_between_steps_rounds_up():
    # A sample at 00:00:16 is first visible at the 00:00:30 step, never before it happened.
    assert step_of(pd.Timestamp("2000-01-01 00:00:16")) == 1
    assert step_of(pd.Timestamp("2000-01-01 00:00:30.001")) == 2


def test_array_input_and_round_trip():
    times = pd.DatetimeIndex(["2000-01-01 00:00:00", "2000-01-01 00:01:00", "2003-11-15 23:11:25"])
    steps = step_of(times)
    assert steps.dtype == np.int64
    assert list(steps[:2]) == [0, 2]
    assert (time_of(steps) >= times).all()
    assert (time_of(steps) - times < STEP).all()


def test_sizes():
    assert N_STEPS == 5114 * 2880
    assert 2880 % PATCH == 0  # a day is a whole number of patches, so patches align to midnight


def test_splits_are_contiguous_and_patch_aligned():
    tr, va, te = split_steps("train"), split_steps("val"), split_steps("test")
    assert tr[0] == 0 and tr[1] == va[0] and va[1] == te[0] and te[1] == N_STEPS
    assert all(s % PATCH == 0 for s in (*tr, *va, *te))
