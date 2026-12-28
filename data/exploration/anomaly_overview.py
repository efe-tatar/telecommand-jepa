"""Exploration: anomaly catalogue and timeline for the training split (2000-2006) of the
Mission1 evaluation subset (channels 41-46). Test data (2007 onwards) is never loaded.

Run from the repo root:   python -m data.exploration.anomaly_overview
or cell by cell (# %%) in VS Code / Jupyter using the project .venv.

Figures go to FIGURES_DIR/anomaly_overview_train/, the per-event table to PROCESSED_DIR.
"""
# %% Setup
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")  # headless when run as a script

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from data.esa import SUBSET_CHANNELS, events_table, load_channel, load_labels
from data.splits import TEST_START
from paths import FIGURES_DIR, PROCESSED_DIR, ensure_work_dirs

ensure_work_dirs()
OUT = FIGURES_DIR / "anomaly_overview_train"
SPLIT = "train 2000-2006"
(OUT / "events").mkdir(parents=True, exist_ok=True)

# Fixed categorical order (validated palette, first three slots pass all-pairs CVD checks).
CATEGORY_COLORS = {
    "Anomaly": "#257de0",
    "Rare Event": "#f47230",
    "Communication Gap": "#00b894",
}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def category_legend(ax, cats=None, **kw):
    cats = cats or list(CATEGORY_COLORS)
    ax.legend(handles=[Patch(color=CATEGORY_COLORS[c], label=c) for c in cats],
              frameon=False, **kw)


# %% Labels -> event table
labels = load_labels(SUBSET_CHANNELS, end=TEST_START)
events = events_table(labels)
events.to_csv(PROCESSED_DIR / "mission1_subset_events_train.csv")

print(f"{len(labels)} label rows, {len(events)} events on {SUBSET_CHANNELS[0]}..{SUBSET_CHANNELS[-1]} ({SPLIT})")
print(events["Category"].value_counts().to_string())
print("\nDuration per category:")
print(events.groupby("Category")["Duration"].describe()[["count", "min", "50%", "max"]].to_string())

# %% Fig 1 - catalogue: events per class, split by category
counts = (events.groupby(["Class", "Category"]).size().unstack(fill_value=0)
          .reindex(columns=[c for c in CATEGORY_COLORS if c in events["Category"].unique()]))
counts = counts.loc[counts.sum(axis=1).sort_values().index]

fig, ax = plt.subplots(figsize=(6, 0.28 * len(counts) + 1))
left = pd.Series(0, index=counts.index)
for cat in counts.columns:
    ax.barh(counts.index, counts[cat], left=left, color=CATEGORY_COLORS[cat],
            edgecolor="white", linewidth=1, height=0.7)
    left += counts[cat]
for y, total in enumerate(counts.sum(axis=1)):
    ax.text(total + 0.3, y, str(total), va="center", color=INK_2, fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Number of events")
ax.set_title(f"Events per anomaly class, channels 41-46, {SPLIT}", loc="left", color=INK)
category_legend(ax, list(counts.columns), loc="lower right")
fig.savefig(OUT / "01_events_per_class.png")

# %% Fig 2 - durations per category (log scale; zero-length = point events)
fig, ax = plt.subplots(figsize=(6, 2.4))
for i, cat in enumerate(CATEGORY_COLORS):
    d = events.loc[events["Category"] == cat, "Duration"].dt.total_seconds()
    if d.empty:
        continue
    d = d.clip(lower=1)  # show point events at 1 s
    jitter = (pd.Series(range(len(d))) % 7 - 3) * 0.05
    ax.scatter(d, i + jitter.values, s=22, color=CATEGORY_COLORS[cat],
               edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xscale("log")
ticks = {"1 s": 1, "1 min": 60, "1 h": 3600, "1 day": 86400, "1 week": 604800}
ax.set_xticks(list(ticks.values()), list(ticks))
ax.set_yticks(range(len(CATEGORY_COLORS)), list(CATEGORY_COLORS))
ax.set_ylim(-0.6, len(CATEGORY_COLORS) - 0.4)
ax.grid(axis="y", visible=False)
ax.set_title(f"Event duration (first to last labelled sample), channels 41-46, {SPLIT}",
             loc="left", color=INK)
ax.text(1, -0.55, "point events drawn at 1 s", fontsize=7, color=INK_2, va="bottom")
fig.savefig(OUT / "02_event_durations.png")

# %% Load the six channels (~6 s each, ~1.1 GB RAM total)
signals = {ch: load_channel(ch, end=TEST_START) for ch in SUBSET_CHANNELS}

# %% Fig 3 - training-period timeline: daily min-max envelope + labelled intervals per channel
MIN_SPAN = pd.Timedelta(days=2)  # widen short intervals so they are visible at mission scale

fig, axes = plt.subplots(len(SUBSET_CHANNELS), 1, figsize=(12, 1.3 * len(SUBSET_CHANNELS)),
                         sharex=True)
for ax, ch in zip(axes, SUBSET_CHANNELS):
    daily = signals[ch].resample("1D").agg(["min", "max", "mean"])
    ax.fill_between(daily.index, daily["min"], daily["max"], color="#c8c8c8", linewidth=0)
    ax.plot(daily.index, daily["mean"], color=INK, linewidth=0.6)
    for _, row in labels[labels["Channel"] == ch].iterrows():
        end = max(row["EndTime"], row["StartTime"] + MIN_SPAN)
        ax.axvspan(row["StartTime"], end, color=CATEGORY_COLORS[row["Category"]],
                   alpha=0.45, linewidth=0)
    ax.set_ylabel(ch.replace("channel_", "ch "), rotation=0, ha="right", va="center")
    ax.grid(axis="x", visible=False)
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0].set_title(f"Channels 41-46, {SPLIT}: daily min-max (grey) and mean (line), with labelled "
                  "events shaded (short events widened to 2 days)", loc="left", color=INK)
fig.legend(handles=[Patch(color=c, alpha=0.6, label=k) for k, c in CATEGORY_COLORS.items()],
           loc="lower left", bbox_to_anchor=(0.07, 0.985), ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "03_timeline.png")


# %% Fig 4 - zoom on single events: raw samples + exact per-channel intervals
def plot_event(event_id: str, pad: pd.Timedelta | None = None):
    ev = events.loc[event_id]
    pad = pad or max(ev["Duration"] * 1.5, pd.Timedelta(hours=2))
    t0, t1 = ev["StartTime"] - pad, ev["EndTime"] + pad
    rows = labels[labels["ID"] == event_id]
    color = CATEGORY_COLORS[ev["Category"]]

    fig, axes = plt.subplots(len(SUBSET_CHANNELS), 1, figsize=(10, 1.1 * len(SUBSET_CHANNELS)),
                             sharex=True)
    for ax, ch in zip(axes, SUBSET_CHANNELS):
        s = signals[ch].loc[t0:t1]
        ax.plot(s.index, s.values, color=INK, linewidth=0.8, marker="." if len(s) < 400 else None,
                markersize=2)
        for _, r in rows[rows["Channel"] == ch].iterrows():
            ax.axvspan(r["StartTime"], r["EndTime"], color=color, alpha=0.3, linewidth=0)
            if r["EndTime"] - r["StartTime"] < (t1 - t0) / 200:  # too thin to see: mark it
                ax.axvline(r["StartTime"], color=color, linewidth=1.5, zorder=0)
        ax.set_ylabel(ch.replace("channel_", "ch "), rotation=0, ha="right", va="center")
        ax.grid(axis="x", visible=False)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
    axes[0].set_title(
        f"{event_id}: " + " / ".join(str(ev[c]) for c in ("Category", "Class", "Dimensionality",
                                                          "Locality", "Length") if pd.notna(ev[c]))
        + f"  (duration {ev['Duration']})",
        loc="left", color=INK)
    fig.savefig(OUT / "events" / f"{event_id}.png")
    return fig


# A few examples per category: shortest, median and longest event.
for cat, grp in events.groupby("Category"):
    g = grp.sort_values("Duration")
    for eid in dict.fromkeys([g.index[0], g.index[len(g) // 2], g.index[-1]]):
        plot_event(eid)
        plt.close("all")


# %% Fig 5 - same class, different category: pairs the model has to tell apart
def plot_pair(rare_id: str, anomaly_id: str):
    """Rare Event vs Anomaly of the same class, aligned on event start, shared y per channel."""
    pair = [rare_id, anomaly_id]
    longest = max(events.loc[e, "Duration"] for e in pair)
    pad = max(longest * 0.5, pd.Timedelta(hours=2))
    hours = lambda t, start: (t - start) / pd.Timedelta(hours=1)  # noqa: E731

    fig, axes = plt.subplots(len(SUBSET_CHANNELS), 2, figsize=(12, 1.15 * len(SUBSET_CHANNELS)),
                             sharex=True, sharey="row")
    for col, eid in enumerate(pair):
        ev = events.loc[eid]
        color = CATEGORY_COLORS[ev["Category"]]
        rows = labels[labels["ID"] == eid]
        for ax, ch in zip(axes[:, col], SUBSET_CHANNELS):
            s = signals[ch].loc[ev["StartTime"] - pad: ev["StartTime"] + longest + pad]
            ax.plot(hours(s.index, ev["StartTime"]), s.values, color=INK, linewidth=0.8)
            for _, r in rows[rows["Channel"] == ch].iterrows():
                ax.axvspan(hours(r["StartTime"], ev["StartTime"]), hours(r["EndTime"], ev["StartTime"]),
                           color=color, alpha=0.3, linewidth=0)
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(ch.replace("channel_", "ch "), rotation=0, ha="right", va="center")
        axes[0, col].set_title(
            f"{eid}: {ev['Category']}, {ev['Subclass']}\n"
            f"{ev['StartTime']:%Y-%m-%d %H:%M}, duration {ev['Duration']}",
            loc="left", color=INK, fontsize=9)
        axes[-1, col].set_xlabel("Hours from event start")
    fig.suptitle(f"{events.loc[rare_id, 'Class']}: Rare Event vs Anomaly, channels 41-46, {SPLIT}",
                 x=0.07, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "pairs" / f"{events.loc[rare_id, 'Class']}_{rare_id}_vs_{anomaly_id}.png")
    return fig


(OUT / "pairs").mkdir(exist_ok=True)
for cls, grp in events.groupby("Class"):
    rares = grp.index[grp["Category"] == "Rare Event"]
    anomalies = grp.index[grp["Category"] == "Anomaly"]
    for r in rares:
        for a in anomalies:
            plot_pair(r, a)
            plt.close("all")

print(f"\nFigures written to {OUT}")
