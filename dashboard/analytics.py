"""Analytics: camera-wise and type-wise trends."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as C
from safetyvision.rules.policy import SEVERITIES

ROW_HEIGHT = 300      # both charts in a row share one height


def _bar(series: pd.Series, title: str, height: int = ROW_HEIGHT):
    """Horizontal single-series bar chart, largest at the top."""
    series = series.sort_values()
    fig = go.Figure(go.Bar(
        x=series.values, y=series.index, orientation="h",
        marker=dict(color=C.accent(), cornerradius=4,
                    line=dict(color=C.SURFACE, width=2)),
        text=series.values, textposition="outside",
        textfont=dict(color=C.INK_2),
        hovertemplate="%{y}: %{x}<extra></extra>"))
    C.plot_layout(fig, height, title)
    # Head-room so the value labels outside the bars are never clipped.
    fig.update_xaxes(showgrid=False, showticklabels=False,
                     range=[0, max(series.max(), 1) * 1.22])
    fig.update_yaxes(automargin=True)
    return fig


def _pair(left_fig, right_fig, name: str) -> None:
    """Two charts side by side in equal panels (stacked on mobile)."""
    left, right = st.columns(2, gap="medium")
    with left:
        with C.panel(f"{name}_l"):
            C.chart(left_fig)
    with right:
        with C.panel(f"{name}_r"):
            C.chart(right_fig)


def render() -> None:
    """Page body."""
    C.header("Safety Analytics",
             "Where, when and what kind of violations happen.", "analytics")
    svc = C.services()
    with C.panel("period"):
        days = st.segmented_control("Period", [1, 7, 30, 90], default=7,
                                    format_func=lambda d: f"{d} day"
                                    + ("s" if d > 1 else ""))
    since = datetime.now(timezone.utc) - timedelta(days=days or 7)
    df = C.violations_frame(svc.db.query_violations(since=since,
                                                    limit=100_000))
    if df.empty:
        st.info("No violations in this period yet.")
        return

    per_day = len(df) / max(days or 7, 1)
    top_type = df["violation"].value_counts().idxmax()
    top_cam = df["camera"].value_counts().idxmax()
    reviewed = df["acknowledged"].mean() * 100
    C.tiles([("Total", len(df), f"{per_day:.1f} per day"),
             ("Most common", top_type,
              f"{(df['violation'] == top_type).sum()} events"),
             ("Hot-spot camera", top_cam,
              f"{(df['camera'] == top_cam).sum()} events"),
             ("Reviewed", f"{reviewed:.0f}%", "acknowledged by supervisors")])

    _pair(_bar(df["violation"].value_counts(), "By violation"),
          _bar(df["camera"].value_counts(), "By camera"), "row1")

    # Severity: status colours, each bar labelled with icon + text.
    sev = df["severity"].value_counts().reindex(SEVERITIES).fillna(0)
    labels = [f"{C.SEVERITY_ICON[lv]} {lv}" for lv in SEVERITIES]
    fig_sev = go.Figure(go.Bar(
        x=sev.values.astype(int), y=labels, orientation="h",
        marker=dict(color=[C.SEVERITY_COLOR[lv] for lv in SEVERITIES],
                    cornerradius=4, line=dict(color=C.SURFACE, width=2)),
        text=sev.values.astype(int), textposition="outside",
        textfont=dict(color=C.INK_2),
        hovertemplate="%{y}: %{x}<extra></extra>"))
    C.plot_layout(fig_sev, ROW_HEIGHT, "Severity mix")
    fig_sev.update_xaxes(showgrid=False, showticklabels=False,
                         range=[0, max(sev.max(), 1) * 1.22])

    hours = df["time"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    fig_hour = go.Figure(go.Bar(
        x=[f"{h:02d}" for h in hours.index], y=hours.values,
        marker=dict(color=C.accent2(), cornerradius=3),
        hovertemplate="%{x}:00 · %{y}<extra></extra>"))
    C.plot_layout(fig_hour, ROW_HEIGHT, "Hour of day")
    fig_hour.update_xaxes(dtick=3)
    _pair(fig_sev, fig_hour, "row2")

    # Timeline: bucket size follows the span of the data, drawn as bars
    # so sparse data is not read as a smooth trend.
    span = df["time"].max() - df["time"].min()
    if span <= pd.Timedelta(hours=3):
        freq, label = "5min", "5-minute"
    elif span <= pd.Timedelta(days=2):
        freq, label = "h", "hourly"
    else:
        freq, label = "D", "daily"
    timeline = (df.set_index("time").resample(freq).size()
                .rename("violations"))
    fig = go.Figure(go.Bar(
        x=timeline.index, y=timeline.values,
        marker=dict(color=C.accent(), cornerradius=4),
        hovertemplate="%{x}<br>%{y} violations<extra></extra>"))
    C.plot_layout(fig, ROW_HEIGHT, f"Violations over time ({label})")
    with C.panel("timeline"):
        C.chart(fig)

    # Camera x type matrix (sequential single hue of the page accent).
    matrix = pd.crosstab(df["camera"], df["violation"])
    ramp = C.seq_ramp(C.accent())
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=matrix.columns, y=matrix.index,
        colorscale=[[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)],
        xgap=3, ygap=3,
        hovertemplate="%{y} · %{x}: %{z}<extra></extra>",
        colorbar=dict(tickfont=dict(color=C.INK_2), outlinewidth=0,
                      thickness=10)))
    # Cell values: dark ink on the light end of the ramp, light elsewhere.
    top = max(int(matrix.values.max()), 1)
    for (cam, kind), value in matrix.stack().items():
        ink = "#0b0b0b" if value / top > 0.45 else C.INK
        fig.add_annotation(x=kind, y=cam, text=str(value), showarrow=False,
                           font=dict(color=ink, size=13))
    C.plot_layout(fig, 140 + 46 * len(matrix), "Camera × violation")
    with C.panel("heatmap"):
        C.chart(fig)

    with st.expander("Table view"):
        st.dataframe(pd.crosstab(df["camera"], df["violation"],
                                 margins=True, margins_name="Total"),
                     width="stretch")
