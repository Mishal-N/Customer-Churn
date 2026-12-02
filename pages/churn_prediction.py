"""
Page 8 – Customer Churn Prediction
Structured 4-section prediction form with two-column desktop layout and polished result card.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODEL_COLORS
from src.database import initialise_database, insert_prediction
from src.prediction import predict_single, validate_input
from src.preprocessing import load_preprocessor
from src.recommendations import get_recommendations
from src.train_models import load_model, models_exist
from src.ui_helpers import (
    load_brand_css,
    render_html,
    render_page_header,
    render_section_header,
)

load_brand_css()
render_page_header(
    "Churn Prediction",
    "Score an individual customer profile and generate tailored retention actions.",
)

if not models_exist():
    st.warning("Please train the models first on the **Model Training** page.")
    st.stop()

# ── Model Selection ───────────────────────────────────────────────────────────
with st.container(border=True):
    col_id, col_mod = st.columns(2)
    customer_id = col_id.text_input("Customer Identifier (optional)", placeholder="e.g. CUST-1042")
    selected_model = col_mod.selectbox(
        "Prediction Model",
        ["Random Forest", "Decision Tree", "Linear Regression"],
        help="Linear Regression outputs a regression-based score, not a calibrated probability.",
    )

# ── Structured Prediction Form ────────────────────────────────────────────────
with st.form("churn_prediction_form"):
    render_section_header("A. Customer Information", "Demographic profile")
    a1, a2 = st.columns(2)
    with a1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        partner = st.selectbox("Partner", ["Yes", "No"])
    with a2:
        senior = st.selectbox(
            "Senior Citizen",
            ["0", "1"],
            format_func=lambda x: "Yes" if x == "1" else "No",
        )
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    render_section_header("B. Subscription Information", "Tenure, contract terms, and payment preferences")
    b1, b2 = st.columns(2)
    with b1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    with b2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    render_section_header("C. Service Information", "Active phone, internet, and add-on subscriptions")
    c1, c2 = st.columns(2)
    with c1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    with c2:
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    render_section_header("D. Billing Information", "Recurring and cumulative charges")
    d1, d2 = st.columns(2)
    with d1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.01
        )
    with d2:
        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, max_value=10000.0, value=780.0, step=0.01
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

# ── Prediction Execution & Result Card ────────────────────────────────────────
if submitted:
    input_dict = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": float(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    is_valid, errors = validate_input(input_dict)
    if not is_valid:
        for err in errors:
            st.error(err)
        st.stop()

    with st.spinner(f"Running {selected_model} prediction …"):
        try:
            preprocessor = load_preprocessor()
            pipeline = load_model(selected_model)
            result = predict_single(pipeline, selected_model, input_dict, preprocessor)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

    risk = result["risk_category"]
    churn_status = result["churn_status"]
    score_pct = result["churn_score_pct"]
    risk_color = MODEL_COLORS.get(risk, "#8E1523")
    box_class = "prediction-churn" if churn_status == "Churn" else "prediction-retained"
    badge_class = "high" if risk == "High Risk" else ("medium" if risk == "Medium Risk" else "low")

    render_section_header("Prediction Result")

    render_html(
        f"""
        <div class='prediction-box {box_class}'>
            <div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;'>
                <div>
                    <div style='font-size:0.78rem; text-transform:uppercase; color:#795D5D; font-weight:600;'>
                        Predicted Churn Status
                    </div>
                    <div style='font-size:1.65rem; font-weight:700; color:{risk_color}; margin-top:2px;'>
                        {churn_status}
                    </div>
                </div>
                <div>
                    <div style='font-size:0.78rem; text-transform:uppercase; color:#795D5D; font-weight:600;'>
                        {result["score_label"]}
                    </div>
                    <div style='font-size:1.65rem; font-weight:700; color:#351417; margin-top:2px;'>
                        {score_pct:.1f}%
                    </div>
                </div>
                <div>
                    <div style='font-size:0.78rem; text-transform:uppercase; color:#795D5D; font-weight:600; margin-bottom:6px;'>
                        Risk Category
                    </div>
                    <span class='risk-{badge_class}'>{risk}</span>
                </div>
                <div>
                    <div style='font-size:0.78rem; text-transform:uppercase; color:#795D5D; font-weight:600;'>
                        Selected Model
                    </div>
                    <div style='font-size:1rem; font-weight:600; color:#351417; margin-top:4px;'>
                        {selected_model}
                    </div>
                </div>
            </div>
        </div>
        """
    )

    if selected_model == "Linear Regression":
        st.markdown(
            """
            <div class='info-box'>
                <strong>Calibration Notice:</strong> Linear Regression produces a regression-based
                churn score, not a calibrated probability. Use Decision Tree or Random Forest for
                probabilistic estimates.
            </div>
            """,
            unsafe_allow_html=True,
        )

    recs = get_recommendations(result["churn_score"], input_dict, selected_model)
    with st.container(border=True):
        st.markdown(
            "<div class='chart-card-title'>Recommended Retention Actions</div>"
            f"<div class='chart-card-sub'>Tailored for {risk} profile</div>",
            unsafe_allow_html=True,
        )
        for rec in recs["primary_recommendations"]:
            st.markdown(f"- {rec}")
        if recs["conditional_recommendations"]:
            st.markdown("**Attribute-Specific Actions:**")
            for rec in recs["conditional_recommendations"]:
                st.markdown(f"- {rec}")
        st.caption(recs["disclaimer"])

    try:
        initialise_database()
        cid = customer_id.strip() if customer_id.strip() else "Anonymous"
        insert_prediction(
            customer_id=cid,
            model_name=selected_model,
            churn_status=churn_status,
            churn_score=result["churn_score"],
            risk_category=risk,
        )
        st.success(f"Prediction saved to history (Customer ID: {cid}).")
    except Exception as e:
        st.warning(f"Could not save to history: {e}")
