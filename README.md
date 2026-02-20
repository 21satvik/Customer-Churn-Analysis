# Customer Churn Prediction & Revenue Impact Analysis

Predicting which telecom customers are likely to churn — and translating that into a concrete retention strategy with quantified revenue impact.

## What This Does

Most churn models stop at the model. This one ends at a decision.

The project runs three models (Logistic Regression, Random Forest, XGBoost), identifies the best performer, segments customers by risk level, and calculates the actual business impact — revenue at risk, campaign cost, expected savings, and ROI.

## Key Results

| Metric | Value |
|--------|-------|
| Best Model | XGBoost |
| AUC Score | 84.6% |
| Revenue at Risk (High-Risk Customers) | €556K |
| Expected Revenue Saved | €389K annually |
| Projected ROI | 1,280% |

**Key finding:** Month-to-month customers churn at 42% vs 2.8% for long-term contract customers. That single insight drove the entire retention strategy.

## Project Structure

```
customer-churn/
├── notebooks/
│   ├── 01_data_analysis_and_modeling.ipynb      # EDA and initial analysis
│   └── 02_data_preprocessing_and_modeling.ipynb # Feature engineering, modelling, business impact
├── data/
│   ├── raw/telco_customer_churn.csv             # Source data (IBM Telco dataset)
│   └── processed/
│       ├── churn_data_cleaned.csv               # Cleaned dataset
│       └── churn_predictions.csv                # Model predictions
├── models/
│   ├── logistic_regression_model.pkl            # Saved model
│   ├── scaler.pkl                               # Feature scaler
│   └── feature_info.pkl                         # Feature metadata
└── requirements.txt
```

## Notebooks

**01 — EDA & Initial Analysis**
- Data quality assessment
- Distribution analysis
- Churn rate breakdown by segment

**02 — Modelling & Business Impact**
- Feature engineering (tenure categories, customer value segments)
- Model training and comparison (Logistic Regression, Random Forest, XGBoost)
- ROC curve analysis
- Feature importance
- Business impact calculation (revenue at risk, ROI)
- Executive summary

## Setup

```bash
git clone https://github.com/21satvik/customer-churn
cd customer-churn
pip install -r requirements.txt
jupyter notebook
```

## Stack

- Python (Pandas, NumPy, Scikit-learn, XGBoost)
- Jupyter Notebooks
- Joblib (model persistence)

## Data

IBM Telco Customer Churn dataset — 7,043 customers, 21 features including contract type, tenure, monthly charges, and service usage.