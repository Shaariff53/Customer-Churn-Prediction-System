"""Checks that the saved models load, score as documented and work in the dashboard."""

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
BINARY_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL_COLUMNS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod", "tenure_group",
]


def telecom_test_split():
    """Rebuild the notebook's features and held-out split from telco.csv."""
    df = pd.read_csv(ROOT / "telco.csv")
    total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["avg_monthly_spend"] = total_charges / df["tenure"].replace(0, 1)
    df["tenure_group"] = pd.cut(
        df["tenure"], [-1, 12, 24, 48, 1000], labels=["0-12", "13-24", "25-48", "49+"]
    )
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    for column in BINARY_COLUMNS + ["Churn"]:
        df[column] = df[column].map({"Yes": 1, "No": 0})
    df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)

    X = df.drop(columns=["customerID", "TotalCharges", "Churn"])
    _, X_test, _, y_test = train_test_split(
        X, df["Churn"], test_size=0.2, stratify=df["Churn"], random_state=42
    )
    return X_test.copy(), y_test


def test_telecom_model_matches_documented_metrics():
    X_test, y_test = telecom_test_split()
    model = joblib.load(ROOT / "telecom_churn_model.pkl")
    scaler = joblib.load(ROOT / "telecom_scaler.pkl")
    columns = list(joblib.load(ROOT / "telecom_model_columns.pkl"))

    numeric = list(scaler.feature_names_in_)
    X_test[numeric] = X_test[numeric].astype(float)
    X_test[numeric] = scaler.transform(X_test[numeric])
    X_test = X_test[columns]
    predictions = model.predict(X_test)

    assert accuracy_score(y_test, predictions) == pytest.approx(0.762, abs=0.002)
    assert f1_score(y_test, predictions) == pytest.approx(0.617, abs=0.002)
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) == pytest.approx(0.842, abs=0.002)


@pytest.mark.parametrize("domain", ["Telecom", "Streaming (Netflix)"])
def test_dashboard_returns_a_probability(domain):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.selectbox[0].select(domain).run()
    app.button[0].click().run()

    assert not app.exception
    assert 0 <= float(app.metric[0].value.rstrip("%")) <= 100
