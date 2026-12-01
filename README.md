**CUSTOMER CHURN PREDICTION & RETENTION ANALYTICS PLATFORM**

**Comparative Machine Learning Approach for Customer Churn Analysis and Retention Strategy**

An end-to-end machine learning web application developed using Python, Scikit-learn, and Streamlit to identify customers who are likely to discontinue their subscriptions. The platform integrates predictive analytics, interactive visualizations, model evaluation, and data-driven retention recommendations to support proactive customer relationship management.

**1. PROJECT OVERVIEW**

Customer churn is a major challenge for subscription-based businesses, directly impacting recurring revenue, customer lifetime value, and business growth.

This project focuses on analyzing historical customer data, identifying patterns associated with customer attrition, and predicting potential churn using machine learning algorithms.

The application implements three machine learning approaches:

| Algorithm | Implementation | Objective |
|---|---|---|
| Linear Regression | Regression-based baseline | Generate continuous churn scores |
| Decision Tree | Classification | Identify interpretable decision rules |
| Random Forest | Ensemble Classification | Improve predictive performance using multiple decision trees |

The platform provides an interactive interface for exploring customer data, training machine learning models, comparing performance, generating individual predictions, and recommending customer retention strategies.

**2. TECHNOLOGY STACK**

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Web Framework | Streamlit |
| Database | SQLite |
| Model Persistence | Pickle |
| Report Generation | FPDF2 |
| Automated Testing | Pytest |

**3. PROJECT ARCHITECTURE**

The project follows a modular architecture to ensure maintainability, scalability, and code reusability.

```text
customer-churn-prediction/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── prediction.py
│   ├── feature_importance.py
│   ├── recommendations.py
│   ├── database.py
│   └── report_generator.py
│
├── pages/
│   ├── dashboard.py
│   ├── dataset_explorer.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── model_comparison.py
│   ├── feature_importance.py
│   ├── churn_prediction.py
│   ├── retention.py
│   ├── prediction_history.py
│   ├── report.py
│   └── about.py
│
├── models/
├── reports/
├── database/
├── assets/
│   └── styles.css
│
└── tests/
```

**Core Modules**

• Data Loader: Loads, validates, and checks the input dataset.

• Preprocessing Engine: Handles missing values, categorical encoding, and feature scaling.

• Exploratory Data Analysis: Generates interactive visualizations to identify customer behavior patterns.

• Model Training: Trains and optimizes machine learning algorithms using Scikit-learn.

• Model Evaluation: Calculates classification metrics and generates performance visualizations.

• Prediction Engine: Predicts churn risk for individual customers.

• Feature Importance: Identifies influential variables associated with customer churn.

• Retention Engine: Generates rule-based customer retention recommendations.

• Database Management: Stores prediction records using SQLite.

• Report Generator: Creates downloadable PDF evaluation reports.

**4. DATASET DESCRIPTION**

The project uses the IBM Telco Customer Churn Dataset, which contains historical information about telecommunications customers.

Dataset Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset includes the following categories:

• Customer Demographics: Gender, senior citizen status, partner, and dependents.

• Account Information: Tenure, contract type, billing method, and payment method.

• Subscription Services: Internet service, online security, technical support, and streaming services.

• Financial Information: Monthly charges and total charges.

• Target Variable: Customer churn status (Yes/No).

**Dataset Setup**

1. Download the dataset from Kaggle.
2. Locate the file named `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
3. Rename the file to `telco_churn.csv`.
4. Place it inside the `data/raw/` directory.

Alternatively, upload the dataset directly through the application's Dataset Explorer page.

**5. APPLICATION WORKFLOW**

The application follows a structured machine learning pipeline:

1. Dashboard: Displays key performance indicators and an overview of customer churn statistics.

2. Dataset Explorer: Supports dataset uploads, data previews, and validation.

3. Data Preprocessing: Handles missing values, categorical variables, and feature transformation.

4. Exploratory Data Analysis: Provides interactive charts to understand customer demographics, subscription patterns, and churn distribution.

5. Model Training: Trains Linear Regression, Decision Tree, and Random Forest models with optional hyperparameter tuning using GridSearchCV.

6. Model Comparison: Evaluates models using accuracy, precision, recall, F1-score, and ROC-AUC.

7. Feature Importance: Visualizes influential customer attributes associated with churn.

8. Customer Prediction: Accepts individual customer information and generates churn predictions.

9. Retention Recommendations: Categorizes customer risk and provides actionable retention suggestions.

10. Prediction History: Maintains searchable prediction records with filtering and export functionality.

11. PDF Reports: Generates downloadable reports containing model evaluation results.

**6. MODEL EVALUATION AND PERFORMANCE METRICS**

The application evaluates machine learning performance using standard classification metrics.

| Metric | Description |
|---|---|
| Accuracy | Measures the overall proportion of correct predictions. |
| Precision | Measures how many predicted churn cases are actual churn cases. |
| Recall | Measures how many actual churn cases are correctly identified. |
| F1-Score | Balances precision and recall using their harmonic mean. |
| ROC-AUC | Measures the model's ability to distinguish between churn and non-churn customers. |

**Performance Objectives**

| Evaluation Metric | Target |
|---|---|
| F1-Score | Greater than 0.75 |
| ROC-AUC | Greater than 0.82 |

These values represent development objectives rather than guaranteed results. The application displays actual experimental performance without manipulating evaluation metrics.

**7. KEY FEATURES**

• Interactive machine learning dashboard.

• Dataset upload and validation.

• Automated data preprocessing pipeline.

• Exploratory data analysis and interactive visualizations.

• Comparative evaluation of three machine learning approaches.

• Optional hyperparameter optimization.

• Individual customer churn prediction.

• Customer risk categorization.

• Feature importance analysis.

• Automated retention recommendations.

• SQLite-based prediction history.

• CSV export functionality.

• Downloadable PDF evaluation reports.

• Automated testing using Pytest.

**8. INSTALLATION AND EXECUTION**

**Prerequisites**

• Python 3.9 or later.

• pip package manager.

• Git (optional).

**Step 1: Navigate to the Project Directory**

```bash
cd D:\projects\Customer-Churn
```

**Step 2: Create a Virtual Environment**

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

**Step 3: Install Dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Launch the Application**

```bash
streamlit run app.py
```

The application will be accessible at:

http://localhost:8501

**9. AUTOMATED TESTING**

The project incorporates automated testing using Pytest to validate the reliability and functionality of its core components.

Execute the test suite:

```bash
python -m pytest tests/ -v
```

The test suite covers:

• Dataset loading and validation.

• Data preprocessing.

• Model training.

• Prediction functionality.

• Customer risk classification.

• Retention recommendation logic.

• Database operations.

**10. KNOWN LIMITATIONS**

• Linear Regression is not a native classification algorithm. Its output represents a continuous regression score rather than a calibrated churn probability.

• The dataset contains historical churn labels and does not directly guarantee future churn outcomes.

• Class imbalance can influence precision and recall, requiring appropriate evaluation and threshold selection.

• Predictions are based on historical customer patterns and may not capture changing customer behavior.

• Retention recommendations are rule-based and should be validated against actual business outcomes.

**11. FUTURE ENHANCEMENTS**

Potential improvements to extend the application's capabilities include:

• Integration of advanced algorithms such as XGBoost and LightGBM.

• Probability calibration using Platt Scaling.

• Real-time churn prediction through REST APIs.

• Docker-based deployment and containerization.

• Integration with live CRM platforms.

• Automated customer segmentation.

• Personalized retention campaigns.

• Continuous model monitoring and retraining.

**12. APPLICATION DESIGN SYSTEM**

The application follows a burgundy and warm-neutral visual identity to deliver a consistent, modern, and professional user experience.

| Colour | Hex Code | Application |
|---|---|---|
| Primary Burgundy | `#8E1523` | Navigation, headings, primary actions |
| Secondary Terracotta | `#CE4F2F` | Metrics and secondary actions |
| Warm Peach | `#E29B6A` | Charts and visual indicators |
| Soft Pink | `#F3B6B6` | Notifications and supporting backgrounds |
| Background | `#FFF9F7` | Main application background |

**13. LICENSE**

This project is distributed under the MIT License, permitting use, modification, and distribution in accordance with the license terms.

**PROJECT CLASSIFICATION**

Domain: Machine Learning, Predictive Analytics, and Data Science.

Framework: Python and Streamlit.

Primary Objective: Identify potential customer churn and support data-driven subscription retention strategies.
