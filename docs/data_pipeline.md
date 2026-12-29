# Data pipeline and score contract

Two people work in parallel and only meet through **fixed formats**:

- **Efe (JEPA side):** the data pipeline (raw files → windows `(B, C, T, P)`), then the encoder and the JEPA.
- **Marius (baseline side):** the evaluation (`evaluate.py`, ESA-ADB metrics), the 5-sigma
  baseline, the threshold code, then the forecaster.

Both sides use the same grid (`data/grid.py`), and every model hands its scores over in the
same format (`evaluation/scores.py`). Those two files are the contract: change them only together.

## 1. The shared grid (done: `data/grid.py`)

Never convert timestamps by hand: call `data.grid`.

- Step `i` is the instant `2000-01-01 00:00:00 + i × 30 s`; `N_STEPS = 14,728,320` steps up to 2014-01-01.
- `step_of(t)` = the first step **at or after** `t`. A sample, a command or a label start
  becomes visible at that step, never before it happened.
- A patch (token) is 16 steps = 8 minutes; patch `p` = steps `[16p, 16p + 16)`.
- Splits in steps (`split_steps`): train `[0, 7,099,200)`, val `[7,099,200, 7,364,160)`,
  test `[7,364,160, 14,728,320)`. All start on a patch boundary.

## 2. The score contract (done: `evaluation/scores.py`)

Every model returns a `Scores` object:

| Field | Meaning |
|---|---|
| `values` | float array `(n_steps, n_channels)`: score of each channel at each grid step, higher = more anomalous |
| `start_step` | grid step of `values[0]` |
| `channels` | channel names, in column order |

- No NaN or infinite values: every step gets a score. To score the first test steps, take
  the context from the data before them (end of validation).
- `Scores.from_patches(...)` repeats one score per patch over its 16 steps.
- `scores.check_covers("test")` fails unless the scores cover exactly the test period.
- `save` / `load` write one `.npz` file, so a model run and an evaluation run can be separate.

After this point everything is shared: `Scores → threshold → merge alarms → 0/1 → ESA metrics`.

## 3. Data pipeline (Efe)

Output files under `PROCESSED_DIR / "mission1"` (`outputs/processed/mission1/`, git-ignored),
covering the whole mission so every split reads the same files:

| File | Shape / type | Content |
|---|---|---|
| `grid/<channel>.npy` | `(N_STEPS,)` float32 | value at each step, forward-filled; NaN before the first sample |
| `grid/<channel>_observed.npy` | `(N_STEPS,)` bool | True if a raw sample arrived since the previous step |
| `labels/<channel>.npy` | `(N_STEPS,)` uint8 bit mask | 1 = anomaly, 2 = rare event, 4 = communication gap (can combine) |
| `telecommands.npz` | `step` int64, `command` int16, `priority` int8, sorted by `step` | one row per command send |
| `norm_stats.json` | `{channel: {"mean", "std"}}` | train steps only, observed and not anomaly / gap |
| `meta.json` | dict | grid constants, channel list, date written |

About 530 MB for channels 41-46; all 76 channels would be about 6.7 GB.

Steps, each with tests on small hand-made data in `tests/`:

1. **`data/prepare.py`**
   - signals: forward-fill each channel onto the grid, write value + observed files.
     Test: a sample between two steps and a gap of several steps give the expected values and flags.
   - labels: an interval `[start, end]` sets its bit on steps `step_of(start) .. step_of(end)`
     inclusive, so a point event marks one step. Test: point event → one step; anomaly
     overlapping a rare event → 3.
   - telecommands: each send goes to `step_of(time)`. Test: total rows = 1,594,722.
   - normalisation stats. Test: no val or test step is used.
2. **`data/windows.py`**: list of valid window starts + PyTorch `Dataset` returning
   `x (C, T·P)` normalised, `observed (C, T·P)`, `start_step`.
   - Starts are multiples of 16; no window crosses a split boundary.
   - Train and val: drop windows with any anomaly or gap step, keep rare events. Test: keep all.
   - Test: on fake arrays, exactly the expected windows are dropped.

## 4. Evaluation (Marius)

1. Copy the metric code from ESA-ADB (https://github.com/kplabs-pl/ESA-ADB, MIT licence)
   into `evaluation/esa_metrics/`, keeping their licence file.
2. `evaluation/evaluate.py`: `Scores` + threshold → alarms → ESA metrics. Points from the
   project notes:
   - filter labels to the evaluated period and channels before scoring;
   - make a new `ESAScores` instance for every evaluation (it caches `full_range`);
   - the global alarm is the max over channels, cast to uint8: threshold first;
   - test it on a small example worked out by hand.
3. 5-sigma baseline (`baselines/std.py`) following ESA-ADB's preprocessing exactly, compared
   with the paper on channels 41-46 (F0.5 = 0.253 all events, 0.211 anomalies only).

Until `prepare.py` exists, labels come straight from `data.esa.load_labels` (timestamps),
and the baseline uses ESA-ADB's own preprocessing, so this side does not wait on section 3.

## Shared rules

- The causal rule in `CLAUDE.md`: predicting patch `p + 1` uses signal and command steps `< 16 (p + 1)` only.
- Nothing is computed on test data except the arrays themselves (no stats, no thresholds).
- Run all tests with `uv run pytest -q` before pushing.

## Still to decide

- **Window length and stride:** 1 day (180 patches), stride 1 patch for training, to start with;
  validation and test stride to decide with the scoring code.
- **Long gaps:** forward-fill has no limit for now (the observed flag shows missing data).
- **Same grid as ESA-ADB?** Check that their preprocessing rounds timestamps onto the 30 s
  grid the same way as `step_of`; if not, the 5-sigma result is not comparable with the paper.
- **Event counts** (step 3 of the order of work: events per split, commanded / uncommanded pairs,
  commands only in test): to assign.
