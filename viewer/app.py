"""Dash app: sidebar with selections + an Apply button, the figure on the right.

Nothing is reloaded or redrawn until Apply is pressed. Zooming and panning only
re-sample the signals already in memory (plotly-resampler) and refresh the command row.
"""
import time

import pandas as pd
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update

from data.esa import (MAX_CACHED_CHANNELS, SUBSET_CHANNELS, events_table, load_channel_info,
                      load_labels, load_telecommands)
from data.splits import SPLITS, TEST_START
from viewer.figure import CATEGORY_COLORS, build_figure, commands_in_view, load_channels

# ---- Data that is small enough to load once at start-up -------------------------------------
CHANNEL_INFO = load_channel_info()
LABELS = load_labels()
EVENTS = events_table(LABELS)
TELECOMMANDS = load_telecommands()
PRIORITY_COUNTS = TELECOMMANDS["Priority"].value_counts().sort_index()

ALL_CHANNELS = CHANNEL_INFO["Channel"].tolist()
PERIODS = {
    "train": SPLITS["train"],
    "val": SPLITS["val"],
    "before_test": (SPLITS["train"][0], TEST_START),
    "test": SPLITS["test"],
    "full": (SPLITS["train"][0], SPLITS["test"][1]),
}
PERIOD_LABELS = {
    "train": "Train (2000 – Sep 2006)",
    "val": "Validation (Oct – Dec 2006)",
    "before_test": "Train + validation",
    "test": "Test (2007+)  ⚠",
    "full": "Full mission  ⚠",
}
SHOW_OPTIONS = list(CATEGORY_COLORS) + ["Commands"]

# State of the figure currently on screen (single local user, so a module global is fine).
CURRENT = {"fig": None, "tc_idx": None, "tc_ann": None, "tc": None}

# ---- Layout ---------------------------------------------------------------------------------
SECTION = {"marginBottom": "18px"}
H = {"fontSize": "12px", "fontWeight": 600, "textTransform": "uppercase", "color": "#666",
     "margin": "0 0 6px"}
SMALL_BTN = {"fontSize": "12px", "padding": "2px 8px", "marginRight": "4px"}


def _channel_label(row) -> str:
    target = "target" if row["Target"] == "YES" else "non-target"
    return f"{row['Channel']}  ·  {row['Subsystem']}  ·  {target}"


sidebar = html.Div([
    html.Div([
        html.P("Channels", style=H),
        html.Button("All", id="ch-all", style=SMALL_BTN),
        html.Button("None", id="ch-none", style=SMALL_BTN),
        html.Button("41–46", id="ch-subset", style=SMALL_BTN),
        dcc.Checklist(
            id="channels", value=SUBSET_CHANNELS,
            options=[{"label": _channel_label(r), "value": r["Channel"]}
                     for _, r in CHANNEL_INFO.iterrows()],
            style={"height": "260px", "overflowY": "auto", "border": "1px solid #ddd",
                   "padding": "4px", "marginTop": "6px", "fontSize": "12px"},
            labelStyle={"display": "block"},
        ),
    ], style=SECTION),
    html.Div([
        html.P("Period", style=H),
        dcc.RadioItems(id="period", value="train",
                       options=[{"label": v, "value": k} for k, v in PERIOD_LABELS.items()],
                       labelStyle={"display": "block"}, style={"fontSize": "13px"}),
        dcc.DatePickerRange(id="dates", start_date=PERIODS["train"][0].date(),
                            end_date=PERIODS["train"][1].date(), display_format="YYYY-MM-DD",
                            min_date_allowed=PERIODS["full"][0].date(),
                            max_date_allowed=PERIODS["full"][1].date(),
                            style={"marginTop": "6px"}),
        html.Div("Pick a preset, or edit the dates directly (end date excluded).",
                 style={"fontSize": "11px", "color": "#666", "marginTop": "4px"}),
    ], style=SECTION),
    html.Div([
        html.P("Show", style=H),
        dcc.Checklist(id="show", value=SHOW_OPTIONS, labelStyle={"display": "block"},
                      options=[{"label": o, "value": o} for o in SHOW_OPTIONS],
                      style={"fontSize": "13px"}),
        html.P("Command priorities", style={**H, "marginTop": "10px"}),
        dcc.Checklist(id="priorities", value=[2, 3], inline=True, style={"fontSize": "13px"},
                      options=[{"label": f" {p} ({n:,})  ", "value": p}
                               for p, n in PRIORITY_COUNTS.items()]),
    ], style=SECTION),
    html.Button("Apply", id="apply", n_clicks=0,
                style={"width": "100%", "padding": "8px", "fontWeight": 600, "fontSize": "14px"}),
    html.Div(id="status", style={"fontSize": "12px", "marginTop": "10px", "whiteSpace": "pre-line"}),
], style={"width": "330px", "flex": "0 0 330px", "padding": "16px", "borderRight": "1px solid #ddd",
          "height": "100vh", "overflowY": "auto", "boxSizing": "border-box"})

main = html.Div(
    dcc.Loading(dcc.Graph(id="graph", config={"scrollZoom": True, "displaylogo": False}),
                type="circle"),
    style={"flex": "1", "height": "100vh", "overflowY": "auto", "padding": "8px"})

app = Dash(__name__, title="Telemetry viewer")
app.layout = html.Div([sidebar, main], style={"display": "flex", "fontFamily": "system-ui, sans-serif"})


# ---- Callbacks ------------------------------------------------------------------------------
@app.callback(Output("channels", "value"), Input("ch-all", "n_clicks"), Input("ch-none", "n_clicks"),
              Input("ch-subset", "n_clicks"), prevent_initial_call=True)
def quick_select(*_):
    return {"ch-all": ALL_CHANNELS, "ch-none": [], "ch-subset": SUBSET_CHANNELS}[ctx.triggered_id]


@app.callback(Output("dates", "start_date"), Output("dates", "end_date"), Input("period", "value"),
              prevent_initial_call=True)
def preset_dates(period):
    s, e = PERIODS[period]
    return s.date(), e.date()


@app.callback(Output("graph", "figure"), Output("status", "children"), Input("apply", "n_clicks"),
              State("channels", "value"), State("dates", "start_date"), State("dates", "end_date"),
              State("show", "value"), State("priorities", "value"))
def apply(_, channels, start_date, end_date, show, priorities):
    channels = [c for c in ALL_CHANNELS if c in (channels or [])]  # keep dataset order
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    show_tc = "Commands" in show
    if end <= start:
        return no_update, "End date must be after start date."
    if not channels and not show_tc:
        return no_update, "Select at least one channel (or show commands)."
    if len(channels) > MAX_CACHED_CHANNELS:
        return no_update, (f"{len(channels)} channels selected: at most {MAX_CACHED_CHANNELS} at once "
                           f"(each takes ~185 MB of memory).")

    t0 = time.time()
    signals = load_channels(channels)
    t_load = time.time() - t0
    tc = TELECOMMANDS[TELECOMMANDS["Priority"].isin(priorities or [])] if show_tc else None
    categories = [c for c in CATEGORY_COLORS if c in show]
    fig, tc_idx = build_figure(signals, start, end, LABELS, EVENTS, categories, tc)

    CURRENT.update(fig=fig, tc_idx=tc_idx, tc=tc, tc_ann=next(
        (i for i, a in enumerate(fig.layout.annotations) if a.name == "tc_msg"), None))

    lines = [f"{len(channels)} channels, {start:%Y-%m-%d} → {end:%Y-%m-%d}",
             f"loaded in {t_load:.1f} s, drawn in {time.time() - t0 - t_load:.1f} s"]
    if end > TEST_START:
        lines.insert(0, "⚠ This view includes TEST data (2007+). Look, but never use it to choose "
                        "thresholds, windows or normalisation.")
    return fig, "\n".join(lines)


@app.callback(Output("graph", "figure", allow_duplicate=True), Input("graph", "relayoutData"),
              prevent_initial_call=True)
def on_zoom(relayout):
    fig = CURRENT["fig"]
    if fig is None or not relayout:
        return no_update
    patch = fig.construct_update_data_patch(relayout)
    if CURRENT["tc_idx"] is None:
        return patch

    # Refresh the command row for the new visible range.
    x0 = next((v for k, v in relayout.items() if k.endswith("range[0]") and k.startswith("xaxis")), None)
    x1 = next((v for k, v in relayout.items() if k.endswith("range[1]") and k.startswith("xaxis")), None)
    if any(k.endswith("autorange") for k in relayout):
        x0, x1 = fig.layout.xaxis.range
    if x0 is None or x1 is None:
        return patch
    if patch is no_update:
        patch = Patch()
    data, msg = commands_in_view(CURRENT["tc"], x0, x1)
    idx = CURRENT["tc_idx"]
    patch["data"][idx]["x"] = data["x"]
    patch["data"][idx]["y"] = data["y"]
    patch["data"][idx]["text"] = data["text"]
    patch["data"][idx]["marker"]["color"] = data["marker.color"]
    if CURRENT["tc_ann"] is not None:
        patch["layout"]["annotations"][CURRENT["tc_ann"]]["text"] = msg
    return patch
