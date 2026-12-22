# Customer Churn Prediction System

An end-to-end machine learning project that estimates how likely a customer is to leave, for telecom and video-streaming subscriptions. It covers data exploration, feature engineering, model comparison and an interactive Streamlit dashboard.

**Live demo:** <https://churnpredictor53.streamlit.app>

Developed by Shaariff Mujtaba Bhatti during a data science internship at Tech Net Group (TNG).

## Problem

Keeping a subscriber usually costs less than winning a new one, so it helps to know who is likely to leave and why. This project turns account and usage data into a churn probability that a retention team could act on.

## Results

### Telecom

Held-out test set of 1,409 customers (20%, stratified). Only 26.5% of customers churn, so F1 and ROC-AUC are more informative than accuracy.

| Model | F1 (churn) | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| **Random Forest (deployed)** | **0.617** | **0.842** | **76.2%** |
| XGBoost | 0.616 | 0.828 | 75.3% |
| Logistic Regression | 0.609 | 0.841 | 73.2% |

The deployed model finds 72% of customers who churn, with 54% precision. The three models perform similarly. Contract length and internet service type were the strongest signals in both the exploratory analysis and the XGBoost feature importances.

### Streaming

Held-out test set of 1,000 customers from a 5,000-row Kaggle dataset.

| Model | F1 | ROC-AUC |
|---|---:|---:|
| **XGBoost (deployed)** | **0.993** | **1.000** |
| Random Forest | 0.979 | 0.997 |
| Logistic Regression | 0.890 | 0.966 |

> **Read these scores with caution.** Near-perfect results suggest synthetic data with an easily learned rule. They should not be expected on real customers.

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[Clean and explore]
    B --> C[Encode categories and add features]
    C --> D[Stratified split, then scale]
    D --> E[Compare 3 models]
    E --> F[Save model, scaler and columns]
    F --> G[Streamlit dashboard]
```

- **Feature engineering:** `avg_monthly_spend` and tenure groups for the telecom data
- **Class imbalance:** class weights, or `scale_pos_weight` for XGBoost, in the telecom models
- **Leakage control:** the target and identifiers are removed, and the scaler is fitted on training data only
- **Consistent inference:** the app aligns user input to the saved training columns before scaling and predicting

## Run locally

Use **Python 3.10 to 3.13**. The saved models need scikit-learn 1.6.1, which is pinned in `requirements.txt`.

```bash
git clone https://github.com/Shaariff53/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>, choose an industry, adjust the customer profile and select **Predict Churn Risk**.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests recompute the telecom metrics above from `telco.csv` and run a prediction through the dashboard for each industry.

## Project structure

```text
├── app.py                                         # Streamlit dashboard
├── Customer Churn Rate Prediction System.ipynb    # Exploration, training and evaluation
├── telco.csv                                      # Telecom dataset (7,043 customers)
├── netflix_customer_churn.csv                     # Sample streaming data (see limitations)
├── telecom_*.pkl, streaming_*.pkl                 # Saved models, scalers and column lists
├── tests/test_app.py
├── requirements.txt                               # App dependencies
└── requirements-dev.txt                           # Notebook and test dependencies
```

## Data

- **Telecom:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Streaming:** a Netflix-style customer churn dataset from Kaggle

## Limitations

- **The streaming CSV here is not the training data.** The notebook used a 5,000-row file, while this repository contains a different 1,000-row file with other values and churn rate. The streaming scores come from the saved notebook output and cannot be reproduced from the included file.
- The notebook was written in Google Colab, so its Google Drive paths must be changed to run it locally.
- The 50% decision threshold was not tuned to the cost of missed churners or unnecessary offers.
- This is a learning project, not a production system.

## Next steps

- Restore the original streaming dataset and make training reproducible as a script
- Use cross-validation and tune the decision threshold
- Explain individual predictions with SHAP
- Add the banking module shown as "Coming Soon" in the app
