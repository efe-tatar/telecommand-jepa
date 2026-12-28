"""Build the viewer's Plotly figure from the current selection.

Layout: one row per channel (signal + shaded labelled events + a hover lane on top),
plus an optional bottom row with one tick per telecommand send.

Signals go through plotly-resampler: only ~2000 points per channel are sent to the
browser, and more detail is fetched when you zoom in.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly_resampler import FigureResampler

from data.esa import load_channel
from data.splits import SPLITS

CATEGORY_COLORS = {  # same fixed order as the exploration figures
    "Anomaly": "#257de0",
    "Rare Event": "#f47230",
    "Communication Gap": "#00b894",
}
PRIORITY_COLORS = {0: "#c8c8c8", 1: "#9c9c9c", 2: "#5a5a5a", 3: "#191919"}
INK, INK_2, GRID = "#191919", "#666666", "#ececec"

ROW_PX, TC_ROW_PX = 150, 220
MAX_TC_POINTS = 20_000  # above this many sends in view, ask to zoom in instead of drawing


def load_channels(channels: list[str]) -> dict[str, pd.Series]:
    """Load (or fetch from cache) several channels in parallel."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(channels, pool.map(load_channel, channels)))


def _event_text(row: pd.Series, n_channels: int) -> str:
    kind = " / ".join(str(row[c]) for c in ("Class", "Subclass") if pd.notna(row[c]))
    shape = ", ".join(str(row[c]) for c in ("Dimensionality", "Locality", "Length") if pd.notna(row[c]))
    return (f"<b>{row['ID']}</b> · {row['Category']}<br>{kind}"
            + (f"<br>{shape}" if shape else "")
            + f"<br>{row['StartTime']:%Y-%m-%d %H:%M:%S} → {row['EndTime']:%Y-%m-%d %H:%M:%S}"
            + f"<br>duration {row['EndTime'] - row['StartTime']}"
            + f"<br>{row['Channel']} (event touches {n_channels} channels)")


def commands_in_view(tc: pd.DataFrame, x0, x1) -> tuple[dict, str]:
    """Data for the command row between x0 and x1, or a message if there are too many."""
    t = tc["Time"].to_numpy()
    lo, hi = np.searchsorted(t, np.datetime64(pd.Timestamp(x0)), "left"), \
        np.searchsorted(t, np.datetime64(pd.Timestamp(x1)), "right")
    view = tc.iloc[lo:hi]
    if len(view) > MAX_TC_POINTS:
        empty = {"x": [], "y": [], "text": [], "marker.color": []}
        return empty, f"{len(view):,} command sends in view: zoom in to see them"
    text = [f"<b>{n}</b> · priority {p}<br>{tm:%Y-%m-%d %H:%M:%S}"
            for n, p, tm in zip(view["Telecommand"], view["Priority"], view["Time"])]
    data = {
        "x": view["Time"].to_numpy(),
        "y": view["Telecommand"].str.removeprefix("telecommand_").astype(int).to_numpy(),
        "text": text,
        "marker.color": view["Priority"].map(PRIORITY_COLORS).to_numpy(),
    }
    return data, f"{len(view):,} command sends in view"


def build_figure(signals: dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp,
                 labels: pd.DataFrame, events: pd.DataFrame, categories: list[str],
                 tc: pd.DataFrame | None) -> tuple[FigureResampler, int | None]:
    """Return the figure and the index of the command trace (None if commands are hidden)."""
    channels = list(signals)
    n_rows = len(channels) + (tc is not None)
    heights = [ROW_PX] * len(channels) + ([TC_ROW_PX] if tc is not None else [])
    titles = channels + (["telecommands"] if tc is not None else [])
    base = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.25 / max(n_rows, 1) / 3,
                         row_heights=heights, subplot_titles=titles)
    fig = FigureResampler(base, default_n_shown_samples=2000, show_mean_aggregation_size=False,
                          resampled_trace_prefix_suffix=("", ""))

    in_range = labels[(labels["EndTime"] >= start) & (labels["StartTime"] < end)
                      & labels["Category"].isin(categories)]
    shapes = []
    for i, ch in enumerate(channels, start=1):
        s = signals[ch]
        s = s[(s.index >= start) & (s.index < end)]
        xref, yref = ("x", "y") if i == 1 else (f"x{i}", f"y{i}")
        if s.empty:
            continue
        fig.add_trace(
            go.Scatter(name=ch, mode="lines", line=dict(width=1, color=INK), showlegend=False,
                       hovertemplate=f"{ch}<br>%{{x|%Y-%m-%d %H:%M:%S}}<br>%{{y:.4f}}<extra></extra>"),
            hf_x=s.index, hf_y=s.to_numpy(), row=i, col=1)

        # Shaded intervals (no hover on shapes) + a hover lane just above the signal.
        ymin, ymax = float(np.nanmin(s.to_numpy())), float(np.nanmax(s.to_numpy()))
        lane_y = ymax + 0.08 * max(ymax - ymin, 1e-6)
        rows = in_range[in_range["Channel"] == ch]
        for cat, grp in rows.groupby("Category"):
            color = CATEGORY_COLORS[cat]
            xs, ys, texts = [], [], []
            for _, r in grp.iterrows():
                shapes.append(dict(type="rect", xref=xref, yref=f"{yref} domain", x0=r["StartTime"],
                                   x1=r["EndTime"], y0=0, y1=1, fillcolor=color, opacity=0.25,
                                   line=dict(color=color, width=1), layer="below"))
                txt = _event_text(r, int(events.loc[r["ID"], "n_channels"]))
                mid = r["StartTime"] + (r["EndTime"] - r["StartTime"]) / 2
                xs += [r["StartTime"], mid, r["EndTime"], None]
                ys += [lane_y] * 3 + [None]
                texts += [txt] * 3 + [None]
            fig.add_trace(go.Scatter(x=xs, y=ys, text=texts, mode="lines+markers", name=cat,
                                     line=dict(color=color, width=4), marker=dict(size=7, color=color),
                                     hovertemplate="%{text}<extra></extra>", showlegend=False),
                          row=i, col=1, max_n_samples=10**9)

    # Split boundaries as dashed lines across the whole figure.
    for name, (s0, _) in SPLITS.items():
        if start < s0 < end:
            shapes.append(dict(type="line", xref="x", yref="paper", x0=s0, x1=s0, y0=0, y1=1,
                               line=dict(color=INK_2, width=1, dash="dash")))
            fig.add_annotation(x=s0, y=1, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                               text=f"{name} starts", font=dict(size=10, color=INK_2))

    tc_idx = None
    if tc is not None:
        data, msg = commands_in_view(tc, start, end)
        fig.add_trace(go.Scattergl(x=data["x"], y=data["y"], text=data["text"], mode="markers",
                                   marker=dict(symbol="line-ns-open", size=9, color=data["marker.color"],
                                               line=dict(width=1.5)),
                                   name="telecommands", showlegend=False,
                                   hovertemplate="%{text}<extra></extra>"),
                      row=n_rows, col=1, max_n_samples=10**9)
        tc_idx = len(fig.data) - 1
        fig.add_annotation(text=msg, name="tc_msg", xref=f"x{n_rows} domain" if n_rows > 1 else "x domain",
                           yref=f"y{n_rows} domain" if n_rows > 1 else "y domain", x=1, y=1,
                           xanchor="right", yanchor="bottom", showarrow=False,
                           font=dict(size=11, color=INK_2))
        fig.update_yaxes(title_text="command #", row=n_rows, col=1)

    fig.update_layout(
        shapes=shapes, height=sum(heights) + 80, margin=dict(l=60, r=20, t=40, b=40),
        plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
        font=dict(size=11, color=INK), uirevision="keep",
    )
    fig.update_xaxes(range=[start, end], showgrid=False, linecolor=INK_2, ticks="outside")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=INK_2)
    for ann in fig.layout.annotations:  # subplot titles: small, left-aligned
        if ann.text in titles:
            ann.update(x=0, xanchor="left", font=dict(size=11, color=INK_2))
    return fig, tc_idx
