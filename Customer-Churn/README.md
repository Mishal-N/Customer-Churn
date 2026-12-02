# Customer Churn Prediction for Subscription Retention

**Predicting Customer Churn Using Comparative Machine Learning Classification**

A complete, end-to-end ML web application built with **Python**, **Scikit-learn**, and **Streamlit**.

---

## 📋 Project Overview

This system predicts whether a subscription customer is likely to churn (cancel) using three machine learning models:

| Model | Purpose |
|---|---|
| **Linear Regression** | Regression-based baseline score |
| **Decision Tree Classifier** | Interpretable rule-based classifier |
| **Random Forest Classifier** | Ensemble model for higher accuracy |

---

## 🗂️ Project Structure

```
customer-churn-prediction/
├── app.py                      ← Streamlit entry point
├── config.py                   ← All settings and constants
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/                    ← Place telco_churn.csv here
│   └── processed/
│
├── src/
│   ├── data_loader.py          ← Dataset loading & validation
│   ├── preprocessing.py        ← Pipeline: impute, encode, scale
│   ├── eda.py                  ← Plotly EDA charts
│   ├── train_models.py         ← Train LR, DT, RF with tuning
│   ├── evaluate_models.py      ← Accuracy, F1, ROC-AUC, curves
│   ├── prediction.py           ← Individual customer prediction
│   ├── feature_importance.py   ← Coefficients & importances
│   ├── recommendations.py      ← Rule-based retention engine
│   ├── database.py             ← SQLite prediction history
│   └── report_generator.py     ← PDF evaluation report (fpdf2)
│
├── pages/
│   ├── dashboard.py            ← Home Dashboard (KPIs)
│   ├── dataset_explorer.py     ← Dataset upload & preview
│   ├── preprocessing.py        ← Pipeline overview
│   ├── eda.py                  ← EDA visualisations
│   ├── model_training.py       ← Train / retrain models
│   ├── model_comparison.py     ← Metrics, ROC, confusion matrices
│   ├── feature_importance.py   ← Feature importance charts
│   ├── churn_prediction.py     ← Individual prediction form
│   ├── retention.py            ← Risk portfolio & recommendations
│   ├── prediction_history.py   ← History table, search, export
│   ├── report.py               ← PDF report generation
│   └── about.py                ← Project documentation
│
├── models/                     ← Saved model .pkl files
├── reports/                    ← CSV feature importance, PDF report
├── database/                   ← churn_history.db (SQLite)
├── assets/styles.css           ← Brand CSS theme
└── tests/                      ← Pytest automated tests
```

---

## ⚙️ Installation

### 1. Clone or download the project

```bash
cd d:\projects\Customer-Churn
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dataset Setup

### Download the IBM Telco Customer Churn dataset

1. Visit: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Rename it to `telco_churn.csv`
4. Place it in `data/raw/telco_churn.csv`

**OR** upload it directly through the **Dataset Explorer** page in the application.

---

## 🚀 Run the Application

```bash
streamlit run app.py
```

The application will open at **http://localhost:8501**

---

## 📊 Workflow

1. **Dataset Explorer** – Upload and preview the Telco dataset
2. **Data Preprocessing** – Review the preprocessing pipeline
3. **EDA** – Explore interactive visualisations
4. **Model Training** – Train all three models (with optional GridSearchCV tuning)
5. **Model Comparison** – View metrics, ROC curves, confusion matrices
6. **Feature Importance** – Identify key churn drivers
7. **Customer Churn Prediction** – Predict individual customers
8. **Retention Recommendations** – View risk portfolios and actions
9. **Prediction History** – Search, filter, and export predictions
10. **PDF Report** – Generate evaluation report

---

## 🧪 Run Tests

```bash
python -m pytest tests/ -v
```

Expected: All tests pass. Tests cover data loading, preprocessing, model training, predictions, risk classification, recommendations, and database operations.

---

## 🎯 Performance Targets

| Metric | Target |
|---|---|
| F1-Score | > 0.75 |
| ROC-AUC | > 0.82 |

> These are project targets. The application displays **actual experimental results**. No results have been manipulated.

---

## ⚠️ Known Limitations

- **Linear Regression** is not a native binary classifier. Its output is a regression-based churn score, not a calibrated probability.
- The IBM Telco dataset contains historical churn labels, not guaranteed next-month churn outcomes.
- Class imbalance (~26% churn rate) affects precision-recall trade-offs.
- Results reflect patterns in historical data only.

---

## 🔮 Future Enhancements

- Add XGBoost and LightGBM gradient boosting
- Calibrated probability scores (Platt Scaling)
- Real-time prediction REST API
- Docker containerisation
- Live CRM data integration

---

## 🏷️ Brand Colours

| Colour | Hex | Usage |
|---|---|---|
| Primary Burgundy | `#8E1523` | Sidebar, headings, primary buttons |
| Secondary Terracotta | `#CE4F2F` | Metrics, secondary buttons |
| Warm Peach | `#E29B6A` | Charts, indicators |
| Soft Pink | `#F3B6B6` | Backgrounds, notifications |
| Background | `#FFF9F7` | Main background |

---

## 📄 License

MIT License – for academic and portfolio use.
