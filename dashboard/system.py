"""Model & System: evaluation results, training curves, configuration."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import common as C
from safetyvision.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
SOURCE_NAMES = {"css": "Construction Site Safety (all 10 classes)",
                "ppe": "PPE Kit (helmet / vest / person)",
                "helmet": "Safety Helmet (helmet / no-helmet)"}


def _evaluation() -> None:
    path = REPORTS / "evaluation.json"
    if not path.exists():
        st.info("Run `python -m training.evaluate` to create the report.")
        return
    report = json.loads(path.read_text())
    rows = []
    for model, sources in report.items():
        for source, res in sources.items():
            rows.append({"model": model, "test set": SOURCE_NAMES.get(
                source, source), **res["mean"],
                "ms / image": res["speed_ms"].get("inference")})
    st.markdown("**Test-set results (human labels only)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    model = st.selectbox("Per-class detail", list(report))
    for source, res in report[model].items():
        with st.expander(SOURCE_NAMES.get(source, source)):
            st.dataframe(pd.DataFrame(res["per_class"]).T, width="stretch")


def render() -> None:
    """Page body."""
    C.header("Model & System", "How well the detector works and how the "
             "system is configured.", "system")
    svc = C.services()
    s = svc.settings
    C.tiles([("PPE model", s.ppe_model_path.name,
              "found" if s.ppe_model_path.exists() else "MISSING"),
             ("Phone model", "YOLOv8n COCO" if s.use_coco_model else "off",
              "cell phone + person"),
             ("Database", svc.db.url.split("://")[0].split("+")[0],
              "PostgreSQL in production"),
             ("Alert channels", len(svc.alerts.channel_names),
              ", ".join(svc.alerts.channel_names))])
    tab_eval, tab_train, tab_data, tab_policy = st.tabs(
        ["Evaluation", "Training", "Dataset", "Policy"])
    with tab_eval:
        _evaluation()
    with tab_train:
        train = REPORTS / "training"
        # Newer Ultralytics writes SVG plots, older ones PNG.
        names = ("curves.png", "confusion_matrix_normalized.svg",
                 "confusion_matrix_normalized.png", "BoxPR_curve.svg",
                 "BoxPR_curve.png", "BoxF1_curve.svg", "BoxF1_curve.png",
                 "val_batch0_pred.jpg")
        imgs = [train / n for n in names if (train / n).exists()]
        if not imgs:
            st.info("Training plots appear here after `python -m "
                    "training.train`.")
        for start in range(0, len(imgs), 2):
            cols = st.columns(2, gap="medium")
            for col, img in zip(cols, imgs[start:start + 2]):
                with col, C.panel(f"plot_{img.stem}"):
                    C.panel_title(img.stem.replace("_", " "))
                    st.image(str(img), width="stretch")
    with tab_data:
        manifest = PROJECT_ROOT / "data" / "merged" / "manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            st.markdown("**Images per split / source**")
            st.dataframe(pd.Series(data["images"], name="images"),
                         width="stretch")
            st.markdown("**Boxes per class**")
            st.dataframe(pd.DataFrame(data["class_counts"]).fillna(0)
                         .astype(int), width="stretch")
            if data.get("pseudo_labels_added"):
                st.markdown("**Pseudo-labels added by teacher models "
                            "(train only)**")
                st.dataframe(pd.Series(data["pseudo_labels_added"],
                                       name="boxes"), width="stretch")
        for img in sorted(REPORTS.glob("ppe_classes_*.jpg")):
            st.image(str(img), caption="PPE-Kit class identification "
                     "(crops per class id)", width="stretch")
    with tab_policy:
        st.markdown("**Active safety policy** (`config/policies.yaml`)")
        st.json(svc.policy, expanded=False)
        st.markdown("**Settings** (from environment / `.env`)")
        safe = {k: str(v) for k, v in vars(s).items()
                if "password" not in k and "token" not in k
                and k != "api_key"}
        st.json(safe, expanded=False)
        if st.button("🧹 Clear violation history (demo reset)"):
            svc.db.clear()
            st.success("History cleared.")
