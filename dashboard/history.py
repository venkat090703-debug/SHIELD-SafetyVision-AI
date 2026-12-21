"""Violations: searchable history, snapshots, acknowledge, export."""

from __future__ import annotations

import html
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


def _review_table(df) -> str:
    """HTML table; hovering / tapping the status shows what to review."""
    head = ("<tr><th>ID</th><th>Time</th><th>Camera</th><th>Violation</th>"
            "<th>Severity</th><th>Conf.</th><th>Status</th></tr>")
    rows = []
    for _, r in df.iterrows():
        guide = C.REVIEW_GUIDE.get(r["type"], "Check the snapshot.")
        if r["acknowledged"]:
            status = ("<span class='sv-tip sv-done' tabindex='0'>✓ REVIEWED"
                      "<span class='tip'><b>Reviewed.</b> A supervisor "
                      "checked this event. No action needed.</span></span>")
        else:
            status = ("<span class='sv-tip sv-open' tabindex='0'>● REVIEW ⓘ"
                      f"<span class='tip'><b>What to review:</b> "
                      f"{html.escape(guide)}</span></span>")
        rows.append(
            f"<tr><td data-label='ID'>#{int(r['id'])}</td>"
            f"<td data-label='Time' class='sv-mono'>"
            f"{r['time']:%Y-%m-%d %H:%M:%S}</td>"
            f"<td data-label='Camera' class='sv-mono'>"
            f"{html.escape(str(r['camera']))}</td>"
            f"<td data-label='Violation'>{html.escape(r['violation'])}</td>"
            f"<td data-label='Severity'>{C.severity_badge(r['severity'])}"
            f"</td><td data-label='Conf.' class='sv-mono'>"
            f"{r['confidence']:.2f}</td>"
            f"<td data-label='Status'>{status}</td></tr>")
    return (f"<table class='sv-table'><thead>{head}</thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def _inspector(svc, df) -> None:
    """Snapshot + review checklist for one violation."""
    options = list(df.index)
    pick = st.selectbox(
        "Inspect violation", options,
        format_func=lambda i: (f"#{df.at[i, 'id']} · "
                               f"{df.at[i, 'violation']} · "
                               f"{df.at[i, 'camera']} · "
                               f"{df.at[i, 'time']:%m-%d %H:%M:%S}"
                               + ("  ✓" if df.at[i, 'acknowledged']
                                  else "")))
    row = df.loc[pick]
    left, right = st.columns([1.5, 1], gap="medium")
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
        st.html("<div class='sv-note'><b>What to review</b><br>"
                + html.escape(C.REVIEW_GUIDE.get(row["type"],
                                                 "Check the snapshot."))
                + f"<br><br>Zone: {html.escape(str(row['zone'] or '-'))}"
                f" · Confidence: {row['confidence']:.2f}</div>")
        if row["acknowledged"]:
            st.success("Reviewed")
        elif st.button("✓ Mark as reviewed", type="primary",
                       width="stretch"):
            svc.db.acknowledge(int(row["id"]))
            st.rerun()


def render() -> None:
    """Page body."""
    C.header("Violation History",
             "Audit trail of every confirmed violation, with snapshots.",
             "violations")
    svc = C.services()
    with C.panel("filters"):
        C.panel_title("Filters")
        filters = _filters(svc)
    rows = svc.db.query_violations(**filters, limit=5000)
    df = C.violations_frame(rows)
    open_count = int((~df["acknowledged"]).sum()) if len(df) else 0
    C.tiles([("Violations", len(df), "matching filters"),
             ("Open", open_count, "not yet reviewed"),
             ("Critical", int((df["severity"] == "critical").sum())
              if len(df) else 0, "restricted entry / person down"),
             ("Cameras", df["camera"].nunique() if len(df) else 0,
              "with violations")])
    if df.empty:
        st.info("No violations match these filters yet. Run the Live "
                "Monitor or Camera Wall to generate events.")
        return

    table = df.drop(columns=["type", "snapshot"])
    with C.panel("queue"):
        C.panel_title("Review queue")
        tab_queue, tab_grid = st.tabs(["Queue", "Data grid"])
        with tab_queue:
            st.caption("Hover over or tap a status to see what to check. "
                       f"Newest {min(len(df), 50)} of {len(df)} shown.")
            st.html(_review_table(df.head(50)))
        with tab_grid:
            st.dataframe(
                table, hide_index=True, width="stretch", height=380,
                column_config={
                    "time": st.column_config.DatetimeColumn(
                        "Time", format="YYYY-MM-DD HH:mm:ss"),
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0,
                        format="%.2f"),
                    "acknowledged": st.column_config.CheckboxColumn(
                        "Reviewed",
                        help="Unticked = still to review. Open it in the "
                             "inspector below to see what to check.")})
        st.download_button("⬇ Export CSV",
                           table.to_csv(index=False).encode("utf-8"),
                           "violations.csv", "text/csv", width="stretch")
    with C.panel("inspector"):
        C.panel_title("Inspector")
        _inspector(svc, df)
