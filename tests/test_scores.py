import numpy as np
import pytest

from data.grid import PATCH, split_steps, time_of
from evaluation.scores import Scores

CH = ("channel_41", "channel_42")


def test_valid_scores_and_times():
    s = Scores(np.zeros((5, 2), dtype=np.float32), start_step=100, channels=CH)
    assert s.end_step == 105
    assert s.times()[0] == time_of(100) and len(s.times()) == 5


@pytest.mark.parametrize("values, channels, start, msg", [
    (np.zeros(5), CH, 0, "2-D"),
    (np.zeros((5, 2), dtype=int), CH, 0, "floats"),
    (np.zeros((5, 3)), CH, 0, "columns"),
    (np.zeros((5, 2)), ("a", "a"), 0, "unique"),
    (np.full((5, 2), np.nan), CH, 0, "NaN"),
    (np.zeros((5, 2)), CH, -1, "outside"),
])
def test_rejects_bad_input(values, channels, start, msg):
    with pytest.raises(ValueError, match=msg):
        Scores(values, start, channels)


def test_from_patches_repeats_each_patch():
    s = Scores.from_patches(np.array([[1.0, 2.0], [3.0, 4.0]]), start_step=PATCH * 10, channels=CH)
    assert s.values.shape == (2 * PATCH, 2)
    assert (s.values[:PATCH, 0] == 1).all() and (s.values[PATCH:, 1] == 4).all()


def test_from_patches_rejects_misaligned_start():
    with pytest.raises(ValueError, match="patch boundary"):
        Scores.from_patches(np.zeros((2, 2)), start_step=PATCH + 1, channels=CH)


def test_check_covers_split():
    first, last = split_steps("val")
    Scores(np.zeros((last - first, 2), dtype=np.float32), first, CH).check_covers("val")
    with pytest.raises(ValueError, match="val is"):
        Scores(np.zeros((10, 2), dtype=np.float32), first, CH).check_covers("val")


def test_save_load_round_trip(tmp_path):
    s = Scores(np.random.default_rng(0).random((7, 2)).astype(np.float32), 32, CH)
    s.save(tmp_path / "s.npz")
    t = Scores.load(tmp_path / "s.npz")
    assert t.start_step == 32 and t.channels == CH and np.array_equal(t.values, s.values)
