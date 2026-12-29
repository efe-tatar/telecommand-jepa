"""Which telecommands were sent just before an event starts?

For each event: every command sent from BEFORE until AFTER its start, with
  - n_in_window: sends of that command in the window,
  - offsets_min: when, in minutes relative to the event start (negative = before),
  - sends_before_test: how often it is sent over all data before the test period,
  - x_usual: n_in_window / the count expected by chance in a window this long.
A rarely sent command with a high x_usual right before the start is the interesting kind.

Run:  uv run python -m data.exploration.commands_before_events id_79 id_89
"""
import sys

import pandas as pd

from data.esa import SUBSET_CHANNELS, events_table, load_labels, load_telecommands
from data.splits import SPLITS, TEST_START
from paths import PROCESSED_DIR, ensure_work_dirs

BEFORE = pd.Timedelta(hours=2)
AFTER = pd.Timedelta(minutes=10)


def commands_around(event_id: str, events: pd.DataFrame, tc: pd.DataFrame,
                    before: pd.Timedelta = BEFORE, after: pd.Timedelta = AFTER) -> pd.DataFrame:
    start = events.loc[event_id, "StartTime"]
    window = tc[(tc["Time"] >= start - before) & (tc["Time"] < start + after)]

    explore = tc[tc["Time"] < TEST_START]  # never look at test data for the "usual" rate
    period = TEST_START - SPLITS["train"][0]
    usual = explore.groupby("Telecommand", observed=True).size()

    rows = []
    for name, grp in window.groupby("Telecommand", observed=True):
        offsets = ((grp["Time"] - start) / pd.Timedelta(minutes=1)).round(1).tolist()
        expected = usual.get(name, 0) * (before + after) / period
        rows.append({
            "telecommand": name,
            "priority": int(grp["Priority"].iloc[0]),
            "n_in_window": len(grp),
            "first_offset_min": offsets[0],
            "offsets_min": offsets if len(offsets) <= 6 else offsets[:3] + ["..."] + offsets[-2:],
            "sends_before_test": int(usual.get(name, 0)),
            "x_usual": round(len(grp) / expected, 1) if expected > 0 else float("inf"),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["x_usual", "first_offset_min"], ascending=[False, True], ignore_index=True)


if __name__ == "__main__":
    ids = sys.argv[1:] or ["id_79", "id_89"]
    ensure_work_dirs()
    labels = load_labels()
    events = events_table(labels)  # span over all channels: commands are compared to the earliest start
    events_subset = events_table(labels[labels["Channel"].isin(SUBSET_CHANNELS)])
    tc = load_telecommands()
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 45)
    for eid in ids:
        ev = events.loc[eid]
        print(f"\n=== {eid}: {ev['Category']}, {ev['Class']} / {ev['Subclass']}, "
              f"starts {ev['StartTime']:%Y-%m-%d %H:%M:%S} ===")
        sub = events_subset.loc[eid] if eid in events_subset.index else None
        print(f"duration: {ev['Duration']} over all {ev['n_channels']} channels it touches"
              + (f", {sub['Duration']} on channels 41-46 (start {sub['StartTime']:%H:%M:%S})"
                 if sub is not None else ", not on channels 41-46"))
        print(f"window: {BEFORE} before to {AFTER} after the start\n")
        table = commands_around(eid, events, tc)
        print(table.to_string(index=False) if len(table) else "no commands in window")
        table.to_csv(PROCESSED_DIR / f"commands_before_{eid}.csv", index=False)
