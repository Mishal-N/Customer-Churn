"""
Page – PDF Report Generation
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ASSETS_DIR, EVAL_REPORT_PDF
from src.train_models import models_exist
from src.evaluate_models import load_metrics
from src.report_generator import generate_pdf_report

css_path = os.path.join(ASSETS_DIR, "styles.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("<h2 style='color:#8E1523;'>📄 PDF Evaluation Report</h2>", unsafe_allow_html=True)

if not models_exist():
    st.warning("⚠️ Please train the models before generating the report.")
    st.stop()

metrics = load_metrics()
if not metrics:
    st.warning("⚠️ No evaluation metrics found. Please run model evaluation first.")
    st.stop()

st.markdown(
    """
    Generate a professional **PDF model evaluation report** that includes:
    - Project introduction and methodology
    - Model performance comparison table
    - Limitations and future work
    """
)

if st.button("📄 Generate PDF Report", type="primary"):
    with st.spinner("Generating PDF …"):
        try:
            path = generate_pdf_report(metrics=metrics)
            st.success(f"✅ Report generated: `{path}`")
            with open(path, "rb") as f:
                pdf_bytes = f.read()
            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name="model_evaluation_report.pdf",
                mime="application/pdf",
            )
        except ImportError:
            st.error(
                "❌ **fpdf2** is not installed. Run `pip install fpdf2` and restart."
            )
        except Exception as e:
            st.error(f"Report generation failed: {e}")
