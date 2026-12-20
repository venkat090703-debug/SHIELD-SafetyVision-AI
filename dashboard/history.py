"""Violations: searchable history, snapshots, acknowledge, export."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

import streamlit as st

from dashboard import common as C
from safetyvision.rules.policy import SEVERITIES, TITLES, VIOLATION_TYPES


def _filters(svc) -> dict:
    """One row of filters above the table."""
    cams = [c["id"] for c in svc.db.list_cameras()]
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])
    period = c1.selectbox("Period", ["Last 24 hours", "Last 7 days",
                                     "Last 30 days", "All time", "Custom"],
                          index=1)
    camera = c2.selectbox("Camera", ["All"] + cams + ["image-check",
                                                     "upload", "rtsp",
                                                     "webcam"])
    vtype = c3.selectbox("Violation", ["All", *VIOLATION_TYPES],
                         format_func=lambda t: TITLES.get(t, t))
    severity = c4.selectbox("Severity", ["All", *SEVERITIES])
    now = datetime.now(timezone.utc)
    since = until = None
    if period == "Custom":
        d1, d2 = st.columns(2)
        start = d1.date_input("From", now.date() - timedelta(days=7))
        end = d2.date_input("To", now.date())
        since = datetime.combine(start, time.min).astimezone(timezone.utc)
        until = datetime.combine(end, time.max).astimezone(timezone.utc)
    elif period != "All time":
        hours = {"Last 24 hours": 24, "Last 7 days": 168,
                 "Last 30 days": 720}[period]
        since = now - timedelta(hours=hours)
    return {"camera_id": None if camera == "All" else camera,
            "vtype": None if vtype == "All" else vtype,
            "severity": None if severity == "All" else severity,
            "since": since, "until": until}


def render() -> None:
    """Page body."""
    C.header("Violation History",
             "Audit trail of every confirmed violation, with snapshots.")
    svc = C.services()
    rows = svc.db.query_violations(**_filters(svc), limit=5000)
    df = C.violations_frame(rows)
    open_count = int((~df["acknowledged"]).sum()) if len(df) else 0
    C.tiles([("Violations", len(df), "matching filters"),
             ("Open", open_count, "not yet reviewed"),
             ("Critical", int((df["severity"] == "critical").sum())
              if len(df) else 0, "restricted entry / person down"),
             ("Cameras", df["camera"].nunique() if len(df) else 0,
              "with violations")])
    st.write("")
    if df.empty:
        st.info("No violations match these filters yet. Run the Live "
                "Monitor or Camera Wall to generate events.")
        return

    table = df.drop(columns=["type", "snapshot"])
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=380,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "time": st.column_config.DatetimeColumn(
                "Time", format="YYYY-MM-DD HH:mm:ss"),
            "confidence": st.column_config.ProgressColumn(
                "Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "acknowledged": st.column_config.CheckboxColumn("Reviewed")})
    c1, c2 = st.columns([1, 3])
    c1.download_button("⬇ Export CSV",
                       table.to_csv(index=False).encode("utf-8"),
                       "violations.csv", "text/csv", width="stretch")

    selected = event.selection.rows if event and event.selection else []
    if not selected:
        c2.caption("Select a row to see its snapshot and mark it reviewed.")
        return
    row = df.iloc[selected[0]]
    st.divider()
    left, right = st.columns([1.6, 1])
    path = svc.snapshots.resolve(row["snapshot"]) if row["snapshot"] \
        else None
    if path is not None:
        left.image(str(path), width="stretch",
                   caption=f"Snapshot #{row['id']}")
    else:
        left.info(f"Snapshot: {row['snapshot'] or 'none stored'}")
    with right:
        st.html(C.alert_card({**row.to_dict(), "title": row["violation"],
                              "camera_id": row["camera"],
                              "created_at": str(row["time"])}))
        st.write(f"**Zone:** {row['zone'] or '-'}  \n"
                 f"**Confidence:** {row['confidence']:.2f}")
        if row["acknowledged"]:
            st.success("Reviewed")
        elif st.button("✓ Mark as reviewed", type="primary"):
            svc.db.acknowledge(int(row["id"]))
            st.rerun()
