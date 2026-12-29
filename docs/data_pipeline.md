# Data pipeline: plan and contract

Goal: turn the raw ESA-ADB Mission1 files into windows the Transformer can train on,
shape `(B, C, T, P)` = (windows per batch, channels, patches per window, steps per patch).

The work is split in two halves that only meet through **files with fixed formats**
(the contract below). Each half can be built and tested without the other.

## The shared grid (done: `data/grid.py`)

Everything uses one 30-second grid. Never convert timestamps by hand: call `data.grid`.

- Step `i` is the instant `2000-01-01 00:00:00 + i × 30 s`; there are `N_STEPS = 14,728,320`
  steps up to 2014-01-01.
- `step_of(t)` = the first step **at or after** `t`. A sample, a command or a label start
  becomes visible at that step, never before it happened.
- A patch (token) is 16 steps = 8 minutes; patch `p` = steps `[16p, 16p + 16)`.
- Splits in steps (`split_steps`): train `[0, 7,099,200)`, val `[7,099,200, 7,364,160)`,
  test `[7,364,160, 14,728,320)`. All start on a patch boundary.

## Output files (the contract)

All under `PROCESSED_DIR / "mission1"` (`outputs/processed/mission1/`, git-ignored).
Arrays cover the whole mission, so every split reads the same files.

| File | Shape / type | Content | Written by |
|---|---|---|---|
| `grid/<channel>.npy` | `(N_STEPS,)` float32 | value at each step, forward-filled; NaN before the first sample | Part A |
| `grid/<channel>_observed.npy` | `(N_STEPS,)` bool | True if a raw sample arrived since the previous step | Part A |
| `labels/<channel>.npy` | `(N_STEPS,)` uint8 bit mask | 1 = anomaly, 2 = rare event, 4 = communication gap (can combine) | Part B |
| `telecommands.npz` | arrays `step` int64, `command` int16, `priority` int8, sorted by `step` | one row per command send; `command` is the number in `telecommand_<n>` | Part B |
| `norm_stats.json` | `{channel: {"mean": m, "std": s}}` | computed on **train steps only**, observed and not anomaly / gap | Part A |
| `meta.json` | dict | grid constants, channel list, date written | each part adds its own key |

Size for channels 41-46: about 530 MB in total. All 76 channels would be about 6.7 GB,
so we stay on 41-46 until the pipeline is final.

## Part A: signals and windows

1. **`data/prepare.py`: signals on the grid.** For each channel, read the raw series
   (`data.esa.load_channel`), forward-fill it onto the grid, write the value and observed files.
   - Tests: a hand-made series with known samples (including one between two steps and
     one gap of several steps) gives the expected values and observed flags.
2. **Normalisation stats** in `prepare.py`: mean and std per channel on train steps that are
   observed and not anomaly / gap (reads Part B's label files; until they exist, use all
   observed train steps and switch later).
   - Tests: no step from val or test is used; NaN steps are ignored.
3. **`data/windows.py`: window index + PyTorch `Dataset`.** Builds the list of valid window
   starts for a split; the `Dataset` cuts windows out of memory-mapped arrays and returns
   `x (C, T·P)` normalised, `observed (C, T·P)`, `start_step`.
   - Rules: starts are multiples of 16; a window never crosses a split boundary; for train
     and val, drop windows containing any anomaly or gap step on any chosen channel, keep
     windows with rare events; for test, keep everything.
   - Tests: on small fake arrays, the excluded windows are exactly the ones expected and
     no window crosses a boundary.

## Part B: events and commands

1. **Labels on the grid** (`data/prepare.py`, function `prepare_labels`): each labelled
   interval `[start, end]` sets its bit on steps `step_of(start) .. step_of(end)` inclusive,
   so a zero-length (point) event still marks one step.
   - Tests: a point event marks exactly one step; overlapping anomaly and rare event give 3;
     every event in `labels.csv` for the chosen channels marks at least one step.
2. **Telecommands on the grid** (`prepare_telecommands`): each send goes to `step_of(time)`.
   - Tests: a send exactly on a step stays on it; a send 1 ms after goes to the next step;
     row count equals the number of sends in the raw files (1,594,722).
3. **Counts** (`data/exploration/count_events.py`, step 3 of the order of work): events per
   split and category; how many events have a rare command (priority, frequency) in the
   2 hours before; commands that only appear in test.

## Shared rules

- Windows and commands follow the causal rule in `CLAUDE.md`: a model predicting patch
  `p + 1` may use signal steps and command steps `< 16 (p + 1)` only.
- Nothing is computed on test data except the arrays themselves (no stats, no thresholds).
- Every function that writes a file has a test on small hand-made data in `tests/`.
- Run all tests with `uv run pytest -q`.

## Still to decide

- **Window length and stride:** 1 day (180 patches) with a stride of 1 patch for training
  is the starting point; validation and test stride to decide with the scoring code.
- **Long gaps:** forward-fill has no limit for now (the observed flag shows where data is
  missing). Decide later whether windows with very long unobserved stretches are dropped.
- **Same preprocessing as ESA-ADB for the baseline:** step 5 must match their
  preprocessing exactly; check that their grid rounds the same way as `step_of`.
