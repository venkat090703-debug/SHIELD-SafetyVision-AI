"""Analytics: camera-wise and type-wise trends."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as C
from safetyvision.rules.policy import SEVERITIES


def _bar(series: pd.Series, title: str, height: int = 300):
    """Horizontal single-series bar chart, largest at the top."""
    series = series.sort_values()
    fig = go.Figure(go.Bar(
        x=series.values, y=series.index, orientation="h",
        marker=dict(color=C.SERIES_1, cornerradius=4,
                    line=dict(color=C.SURFACE, width=2)),
        text=series.values, textposition="outside",
        textfont=dict(color=C.INK_2),
        hovertemplate="%{y}: %{x}<extra></extra>"))
    C.plot_layout(fig, max(height, 60 + 34 * len(series)), title)
    fig.update_xaxes(showgrid=False, showticklabels=False)
    return fig


def render() -> None:
    """Page body."""
    C.header("Safety Analytics",
             "Where, when and what kind of violations happen.")
    svc = C.services()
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
    st.write("")

    left, right = st.columns(2)
    left.plotly_chart(_bar(df["violation"].value_counts(), "By violation"),
                      width="stretch")
    right.plotly_chart(_bar(df["camera"].value_counts(), "By camera"),
                       width="stretch")

    # Severity: status colours + text labels in the legend and hover.
    sev = df["severity"].value_counts().reindex(SEVERITIES).fillna(0)
    fig = go.Figure()
    for level in SEVERITIES:
        fig.add_bar(x=[int(sev[level])], y=["Severity"], orientation="h",
                    name=f"{C.SEVERITY_ICON[level]} {level}",
                    marker=dict(color=C.SEVERITY_COLOR[level],
                                line=dict(color=C.SURFACE, width=2)),
                    hovertemplate=f"{level}: %{{x}}<extra></extra>")
    fig.update_layout(barmode="stack")
    C.plot_layout(fig, 190, "Severity mix")
    fig.update_layout(legend=dict(y=-0.45))
    fig.update_yaxes(showticklabels=False)
    st.plotly_chart(fig, width="stretch")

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
        marker=dict(color=C.SERIES_1, cornerradius=4),
        hovertemplate="%{x}<br>%{y} violations<extra></extra>"))
    C.plot_layout(fig, 280, f"Violations over time ({label})")
    st.plotly_chart(fig, width="stretch")

    # Camera x type matrix (sequential single hue).
    matrix = pd.crosstab(df["camera"], df["violation"])
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=matrix.columns, y=matrix.index,
        colorscale=[[i / (len(C.SEQ_BLUE) - 1), c]
                    for i, c in enumerate(C.SEQ_BLUE)],
        xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}: %{z}<extra></extra>",
        colorbar=dict(tickfont=dict(color=C.INK_2), outlinewidth=0)))
    # Cell values: dark ink on the light end of the ramp, light elsewhere.
    top = max(int(matrix.values.max()), 1)
    for (cam, kind), value in matrix.stack().items():
        ink = "#191919" if value / top > 0.65 else C.INK
        fig.add_annotation(x=kind, y=cam, text=str(value), showarrow=False,
                           font=dict(color=ink, size=13))
    C.plot_layout(fig, 120 + 40 * len(matrix), "Camera × violation")
    st.plotly_chart(fig, width="stretch")

    # Busiest hours of the day
    hours = df["time"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    fig = go.Figure(go.Bar(
        x=[f"{h:02d}:00" for h in hours.index], y=hours.values,
        marker=dict(color=C.SERIES_1, cornerradius=4),
        hovertemplate="%{x}: %{y}<extra></extra>"))
    C.plot_layout(fig, 260, "Hour of day")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Table view"):
        st.dataframe(pd.crosstab(df["camera"], df["violation"],
                                 margins=True, margins_name="Total"),
                     width="stretch")
