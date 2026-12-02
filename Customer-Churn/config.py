"""
Configuration settings for the Customer Churn Prediction application.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# ─── Dataset ──────────────────────────────────────────────────────────────────
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "telco_churn.csv")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "processed_churn.csv")
DATABASE_PATH = os.path.join(DATABASE_DIR, "churn_history.db")

# ─── Model files ──────────────────────────────────────────────────────────────
LR_MODEL_PATH = os.path.join(MODELS_DIR, "linear_regression.pkl")
DT_MODEL_PATH = os.path.join(MODELS_DIR, "decision_tree.pkl")
RF_MODEL_PATH = os.path.join(MODELS_DIR, "random_forest.pkl")
PIPELINE_PATH = os.path.join(MODELS_DIR, "preprocessing_pipeline.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

# ─── Feature report ───────────────────────────────────────────────────────────
FEATURE_IMPORTANCE_CSV = os.path.join(REPORTS_DIR, "feature_importance.csv")
EVAL_REPORT_PDF = os.path.join(REPORTS_DIR, "model_evaluation_report.pdf")

# ─── Model parameters ─────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Decision Tree hyperparameter grid
DT_PARAM_GRID = {
    "classifier__max_depth": [3, 5, 7, 10, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__criterion": ["gini", "entropy"],
}

# Random Forest hyperparameter grid
RF_PARAM_GRID = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2],
}

# ─── Target column ────────────────────────────────────────────────────────────
TARGET_COLUMN = "Churn"
CUSTOMER_ID_COLUMN = "customerID"

# ─── Numerical features ───────────────────────────────────────────────────────
NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# ─── Categorical features ─────────────────────────────────────────────────────
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# ─── Brand colours ────────────────────────────────────────────────────────────
COLORS = {
    "primary_burgundy": "#861629",
    "dark_wine": "#651020",
    "secondary_terracotta": "#D97706",
    "warm_peach": "#059669",
    "soft_pink": "#F7EDEF",
    "background": "#FCF8F6",
    "card_background": "#FFFFFF",
    "primary_text": "#29212A",
    "secondary_text": "#81747A",
    "borders": "#EDE0E3",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#E11D48",
    "info": "#2563EB",
}

MODEL_COLORS = {
    "Linear Regression": "#2563EB",
    "Decision Tree": "#D97706",
    "Random Forest": "#861629",
    "Churned": "#861629",
    "Retained": "#059669",
    "High Risk": "#E11D48",
    "Medium Risk": "#D97706",
    "Low Risk": "#059669",
}

# ─── Risk thresholds ──────────────────────────────────────────────────────────
RISK_LOW_THRESHOLD = 0.30
RISK_HIGH_THRESHOLD = 0.60

# ─── File upload ──────────────────────────────────────────────────────────────
MAX_UPLOAD_SIZE_MB = 50
ALLOWED_EXTENSIONS = [".csv"]
