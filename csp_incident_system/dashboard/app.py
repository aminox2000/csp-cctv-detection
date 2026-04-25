"""Streamlit dashboard for the CSP incident intelligence system."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

# Ensure the workspace root is on sys.path so `from project...` imports work
# when this file is executed directly (e.g., `python project/dashboard/app.py`).
# project/dashboard/app.py -> parents[0]=dashboard, parents[1]=project, parents[2]=workspace root
_workspace_root = Path(__file__).resolve().parents[2]
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

import pandas as pd
import streamlit as st
from project.config.logging_config import setup_logging
from project.config.settings import get_settings
from project.pipeline import IncidentResponsePipeline

settings = get_settings()
setup_logging(settings.log_level)
pipeline = IncidentResponsePipeline(settings)

st.set_page_config(page_title="CSP Incident Dashboard", layout="wide")
st.title("Multimodal Intelligent Incident Detection and Response System for CSP Plants")
st.caption("Fire, smoke, and HTF vapor leak monitoring for a NOOR-inspired CSP environment.")

with st.sidebar:
    st.header("Configuration")
    camera_id = st.text_input("Camera ID", value=settings.default_camera_id)
    max_frames = st.number_input("Max sampled frames (0 = full video)", min_value=0, value=0, step=10)
    video_source = st.file_uploader("Upload CCTV video", type=["mp4", "avi", "mov", "mkv"])
    analyze = st.button("Analyze Incident", type="primary", use_container_width=True)


def save_uploaded_file(uploaded_file) -> Path:
    """Persist the uploaded file to a temporary path for OpenCV."""
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.read())
        return Path(temp_file.name)


if analyze:
    if video_source is None:
        st.error("Please upload a CCTV video clip first.")
        st.stop()

    temp_path = save_uploaded_file(video_source)
    try:
        with st.spinner("Running video detection, retrieval, explanation, and report generation..."):
            output = pipeline.run_full_workflow(
                video_path=temp_path,
                camera_id=camera_id,
                source_name=video_source.name,
                max_frames=max_frames or None,
            )

        st.subheader("1. Live CCTV Feed")
        left, right = st.columns(2)
        with left:
            st.markdown("**Original video**")
            st.video(str(temp_path))
        with right:
            st.markdown("**Annotated video**")
            if output and output.annotated_video_path:
                st.video(output.annotated_video_path)
            else:
                st.info("Annotated video will appear after a positive detection.")

        st.subheader("2. Incident Detection")
        if output is None:
            st.success("No incident was confirmed in the uploaded clip.")
            st.stop()

        incident_data = output.incident.to_dict()
        st.json(incident_data)
        st.metric("Confidence", f"{output.incident.confidence:.2f}")
        st.metric("Severity", output.explanation.severity_level.upper())

        st.subheader("3. Historical Similar Incidents")
        documents_df = pd.DataFrame([doc.to_dict() for doc in output.retrieved_documents])
        if documents_df.empty:
            st.info("No similar incidents or procedures were retrieved.")
        else:
            st.dataframe(documents_df[["title", "source_type", "similarity_score"]], use_container_width=True)
            for document in output.retrieved_documents:
                with st.expander(f"{document.title} ({document.source_type})"):
                    st.write(document.chunk_text)

        st.subheader("4. Generated Report")
        st.markdown("**Generated explanation**")
        st.write(output.explanation.technical_explanation)
        st.markdown("**Probable cause**")
        st.write(output.explanation.probable_cause)
        st.markdown("**Recommended actions**")
        for action in output.explanation.recommended_actions:
            st.write(f"- {action}")

        st.markdown("**Email preview**")
        st.code(output.artifacts.email_body, language="text")

        st.subheader("5. Export Button")
        pdf_bytes = Path(output.artifacts.pdf_report_path).read_bytes()
        report_json = Path(output.artifacts.report_json_path).read_text(encoding="utf-8")
        ticket_json = Path(output.artifacts.maintenance_ticket_path).read_text(encoding="utf-8")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                "Export PDF Report",
                data=pdf_bytes,
                file_name=Path(output.artifacts.pdf_report_path).name,
                mime="application/pdf",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "Export JSON Report",
                data=report_json,
                file_name=Path(output.artifacts.report_json_path).name,
                mime="application/json",
                use_container_width=True,
            )
        with col3:
            st.download_button(
                "Export Ticket",
                data=ticket_json,
                file_name=Path(output.artifacts.maintenance_ticket_path).name,
                mime="application/json",
                use_container_width=True,
            )
    finally:
        temp_path.unlink(missing_ok=True)
else:
    st.info("Upload a CCTV video and click Analyze Incident to run the full pipeline.")

