"""
Page 8 – Customer Churn Prediction
Four floating glass sections, interactive toggles, optimized classification threshold,
circular probability indicator, contributing features, and personalized retention actions.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    EmptyState,
    FormInput,
    FormSelect,
    GlassCard,
    LoadingSkeleton,
    PredictionResult,
    StatusBadge,
    ToastNotification,
    ToggleSwitch,
    render_html,
)
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from services import get_system_timestamps, run_customer_prediction
from src.data_loader import dataset_exists
from src.database import initialise_database, insert_prediction
from src.ml_engine import get_model_threshold, list_selectable_models, load_model_config
from src.prediction import validate_input
from src.train_models import models_exist
from utilities import esc

theme = render_dashboard_layout(
    title="Churn Prediction",
    subtitle="Score an individual customer profile using the auto-selected best model or any trained classifier.",
    breadcrumb="Scoring Studio",
)

selectable_models = list_selectable_models()
if not selectable_models and not models_exist():
    EmptyState(
        title="Models Required for Prediction",
        description="Train the classification suite first to enable customer churn scoring.",
        icon="🎯",
        action_label="Go to Model Training",
        action_page="Model Training",
        key="pred_empty_models",
    )
    st.stop()

timestamps = get_system_timestamps()
ds_ready = dataset_exists()
df_ds = get_cached_dataset() if ds_ready else None
cfg = load_model_config()

# ── Status Header Strip ───────────────────────────────────────────────────────
with GlassCard(variant="frosted"):
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        badge = StatusBadge(
            f"Dataset Ready ({len(df_ds):,} rows)" if df_ds is not None else "Dataset Missing",
            variant="success" if ds_ready else "warning",
        )
        render_html(f"<div class='cl-stat-label'>Data Source</div><div style='margin-top:6px;'>{badge}</div>")
    with s2:
        render_html(
            f"<div class='cl-stat-label'>Dataset Last Updated</div>"
            f"<div style='font-weight:600; margin-top:6px;'>{esc(timestamps['dataset_updated'])}</div>"
        )
    with s3:
        render_html(
            f"<div class='cl-stat-label'>Models Last Trained</div>"
            f"<div style='font-weight:600; margin-top:6px;'>{esc(timestamps['models_trained'])}</div>"
        )
    with s4:
        best_lbl = cfg.get("best_model", "Ready")
        render_html(
            "<div class='cl-stat-label'>Auto-Selected Model</div>"
            f"<div style='margin-top:6px;'>{StatusBadge(best_lbl, variant='primary')}</div>"
        )

# ── Model Selection & Threshold Preview ───────────────────────────────────────
with GlassCard(
    title="Scoring Configuration",
    subtitle="Use the auto-selected best model or choose any trained classifier manually.",
    variant="gradient",
):
    col_id, col_mod, col_th = st.columns([1.3, 1.4, 0.9])
    with col_id:
        customer_id = FormInput(
            "Customer Identifier (optional)",
            placeholder="e.g. CUST-1042",
            help_text="Stored in Prediction History for retention follow-up.",
            key="pred_customer_id",
        )
    with col_mod:
        selected_model = FormSelect(
            "Prediction Model",
            selectable_models,
            help_text="Models ranked by Stratified 5-Fold CV positive-class F1-score.",
            key="pred_model_select",
        )
    active_threshold = get_model_threshold(selected_model)
    with col_th:
        render_html(
            f"<div class='cl-stat-label'>Optimized Threshold</div>"
            f"<div style='font-size:1.35rem; font-weight:700; color:var(--cl-primary); margin-top:8px;'>"
            f"{active_threshold * 100:.1f}%</div>"
        )

# ── Structured Four Floating Glass Sections Form ──────────────────────────────
with st.form("churn_prediction_form"):
    with GlassCard(variant="frosted"):
        render_html(
            """
            <div class='cl-form-step'>
                <span class='cl-step-num'>A</span>
                <div>
                    <div class='section-title-text'>Customer Information</div>
                    <div class='section-subtitle'>Core demographic and household attributes</div>
                </div>
            </div>
            """
        )
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            gender = FormSelect("Gender", ["Male", "Female"], help_text="Customer gender recorded on account")
        with a2:
            senior_bool = ToggleSwitch("Senior Citizen", value=False, help_text="Whether the customer is 65 or older")
        with a3:
            partner_bool = ToggleSwitch("Partner", value=False, help_text="Whether the customer has a partner")
        with a4:
            dependents_bool = ToggleSwitch("Dependents", value=False, help_text="Whether the account includes dependents")

    with GlassCard(variant="frosted"):
        render_html(
            """
            <div class='cl-form-step'>
                <span class='cl-step-num'>B</span>
                <div>
                    <div class='section-title-text'>Subscription Information</div>
                    <div class='section-subtitle'>Account tenure, contract term, billing paperless preference, and payment method</div>
                </div>
            </div>
            """
        )
        b1, b2, b3, b4 = st.columns([1.15, 1.2, 1.35, 0.9])
        with b1:
            tenure = FormInput(
                "Tenure (months)",
                kind="number",
                min_value=0,
                max_value=120,
                value=12,
                step=1,
                help_text="Total months subscribed",
            )
        with b2:
            contract = FormSelect(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
                help_text="Subscription commitment period",
            )
        with b3:
            payment = FormSelect(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                help_text="Customer's primary payment method",
            )
        with b4:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            paperless_bool = ToggleSwitch("Paperless Billing", value=True, help_text="Digital invoicing enabled")

    with GlassCard(variant="frosted"):
        render_html(
            """
            <div class='cl-form-step'>
                <span class='cl-step-num'>C</span>
                <div>
                    <div class='section-title-text'>Service Information</div>
                    <div class='section-subtitle'>Phone, internet tier, security, backup, support, and streaming add-ons</div>
                </div>
            </div>
            """
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            phone_bool = ToggleSwitch("Phone Service", value=True, help_text="Active voice line subscription")
            multiple_lines = FormSelect("Multiple Lines", ["Yes", "No", "No phone service"], help_text="Multiple voice lines status")
            internet = FormSelect("Internet Service", ["DSL", "Fiber optic", "No"], help_text="Primary broadband technology")
        with c2:
            online_security = FormSelect("Online Security", ["Yes", "No", "No internet service"], help_text="Security protection add-on")
            online_backup = FormSelect("Online Backup", ["Yes", "No", "No internet service"], help_text="Cloud backup add-on")
            device_protection = FormSelect("Device Protection", ["Yes", "No", "No internet service"], help_text="Device protection coverage")
        with c3:
            tech_support = FormSelect("Tech Support", ["Yes", "No", "No internet service"], help_text="Dedicated technical support")
            streaming_tv = FormSelect("Streaming TV", ["Yes", "No", "No internet service"], help_text="TV streaming add-on")
            streaming_movies = FormSelect("Streaming Movies", ["Yes", "No", "No internet service"], help_text="Movie streaming add-on")

    with GlassCard(variant="frosted"):
        render_html(
            """
            <div class='cl-form-step'>
                <span class='cl-step-num'>D</span>
                <div>
                    <div class='section-title-text'>Billing Information</div>
                    <div class='section-subtitle'>Recurring monthly rate and cumulative billed charges</div>
                </div>
            </div>
            """
        )
        d1, d2 = st.columns(2)
        with d1:
            monthly_charges = FormInput(
                "Monthly Charges ($)",
                kind="number",
                min_value=0.0,
                max_value=200.0,
                value=65.0,
                step=0.5,
                help_text="Monthly recurring charge in USD",
            )
        with d2:
            total_charges = FormInput(
                "Total Charges ($)",
                kind="number",
                min_value=0.0,
                max_value=15000.0,
                value=780.0,
                step=1.0,
                help_text="Cumulative charges over customer tenure",
            )

    submitted = st.form_submit_button("Predict Churn", type="primary", width="stretch")

# ── Execute Prediction & Display Glass Result ─────────────────────────────────
if submitted:
    input_dict = {
        "gender": gender,
        "SeniorCitizen": "1" if senior_bool else "0",
        "Partner": "Yes" if partner_bool else "No",
        "Dependents": "Yes" if dependents_bool else "No",
        "tenure": float(tenure),
        "PhoneService": "Yes" if phone_bool else "No",
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": "Yes" if paperless_bool else "No",
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    is_valid, errors = validate_input(input_dict)
    if not is_valid:
        for err in errors:
            st.error(err)
        st.stop()

    placeholder = st.empty()
    with placeholder.container():
        LoadingSkeleton(rows=2, height_px=88)

    try:
        output = run_customer_prediction(selected_model, input_dict)
        placeholder.empty()
    except Exception as e:
        placeholder.empty()
        st.error(f"Prediction error: {e}")
        st.stop()

    pred = output["prediction"]
    cid = customer_id.strip() if customer_id.strip() else "Anonymous"

    st.session_state["last_prediction_output"] = {
        "prediction": pred,
        "factors": output["factors"],
        "recommendations": output["recommendations"],
        "customer_id": cid,
    }

    try:
        initialise_database()
        insert_prediction(
            customer_id=cid,
            model_name=pred["model_name"],
            churn_status=pred["churn_status"],
            churn_score=pred["churn_score"],
            risk_category=pred["risk_category"],
        )
        ToastNotification(
            f"Prediction saved for {cid} ({pred['risk_category']})",
            icon="✅",
            immediate=True,
        )
    except Exception as e:
        st.warning(f"Could not save to history: {e}")

if "last_prediction_output" in st.session_state:
    last = st.session_state["last_prediction_output"]
    PredictionResult(
        prediction=last["prediction"],
        factors_df=last["factors"],
        recommendations=last["recommendations"],
        customer_id=last["customer_id"],
        theme=theme,
    )
