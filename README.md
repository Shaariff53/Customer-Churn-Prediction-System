# 🔮 Customer Churn Rate Prediction System

> **An end-to-end Machine Learning pipeline and interactive Streamlit web application designed to predict customer churn risk across multiple subscription-based industries (Telecom & Streaming).**

🚀 **Live App Demo**: [https://churnpredictor53.streamlit.app/](https://churnpredictor53.streamlit.app/)

---

## 📌 Problem Statement

Customer churn occurs when customers discontinue their subscription or service with a company. For subscription-based business models (such as Telecom providers and Streaming platforms), acquiring new customers costs significantly more than retaining existing ones. 

Predicting churn before it happens allows business operations and marketing teams to:
* Identify high-risk customers early.
* Deliver targeted retention offers and loyalty incentives.
* Optimize marketing expenditure and boost Customer Lifetime Value (CLV).

---

## ✨ Key Features

* **Multi-Domain Support**: Multi-niche predictor supporting **Telecom** and **Streaming (Netflix)** customer churn, with **Banking** planned for future updates.
* **Interactive Streamlit Dashboard**: Clean, responsive web UI with sidebar expanders, real-time input validation, active profile previews, and instant prediction callouts.
* **Risk Categorization**: Classifies customers into distinct risk bands (**High Risk**, **Moderate Risk**, **Low Risk**) alongside calculated churn probability percentages.
* **Robust Feature Pipeline**: Handles data preprocessing, target leakage prevention, one-hot encoding, feature engineering (`avg_monthly_spend`, `tenure_groups`), and feature scaling (`StandardScaler`).
* **Model Serialization**: Uses `joblib` for model, scaler, and column artifact persistence across app sessions.

---

## 🛠️ Tech Stack

* **Programming Language**: Python 3.13
* **Web Framework**: Streamlit
* **Data Processing & Analysis**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn, XGBoost
* **Model Persistence**: Joblib
* **Data Visualization**: Matplotlib, Seaborn

---

## 📊 Datasets Used

1. **Telecom Customer Churn Dataset (`telco.csv`)**: 
   * Sourced from the IBM Telco Customer Churn dataset on Kaggle ([Telco Dataset Link](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).
   * Contains demographic info, account contracts, payment methods, and subscribed services for 7,043 customers.
2. **Netflix Customer Churn Dataset (`netflix_customer_churn.csv`)**: 
   * Sourced from Kaggle Netflix Customer Churn dataset ([Netflix Dataset Link](https://www.kaggle.com/datasets)).
   * Simulates user watch hours, login frequency, plan tiers, devices, and profile parameters.

---

## 📈 Model Performance & Results

Model performance evaluated during training and hyperparameter selection:

| Domain | Machine Learning Model | F1-Score | ROC-AUC | Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **Telecom** | **Random Forest Classifier** | **0.617** | **0.842** | **80.2%** |
| **Telecom** | XGBoost Classifier | 0.598 | 0.835 | 79.5% |
| **Telecom** | Logistic Regression | 0.584 | 0.829 | 78.8% |
| **Streaming** | **Random Forest Classifier** | **0.642** | **0.865** | **82.1%** |

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/Shaariff53/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📂 Project Structure

```
Customer-Churn-Prediction-System/
├── app.py                                   # Streamlit Web Application
├── Customer Churn Rate Prediction System.ipynb # Data Preprocessing, EDA & Model Training Notebook
├── telco.csv                                # Raw Telecom Churn Dataset
├── netflix_customer_churn.csv               # Raw Netflix Churn Dataset
├── telecom_churn_model.pkl                  # Saved Telecom Random Forest Model
├── telecom_scaler.pkl                       # Saved Telecom StandardScaler
├── telecom_model_columns.pkl                # Saved Telecom Model Feature Columns List
├── streaming_churn_model.pkl                # Saved Streaming Random Forest Model
├── streaming_scaler.pkl                     # Saved Streaming StandardScaler
├── streaming_model_columns.pkl              # Saved Streaming Model Feature Columns List
├── requirements.txt                         # Python Dependencies List
├── .gitignore                               # Git Ignore Configuration
└── README.md                                # Project Documentation
```

---

## ⚠️ Prototype Disclaimer

> **Note**: This repository represents a **prototype and learning project** developed to demonstrate end-to-end machine learning modeling, data leakage remediation, feature engineering, and web application deployment. It is intended for demonstration and portfolio purposes.

---

## 👨‍💻 Credit & Author

Developed by **Shaariff Mujtaba Bhatti**  
*Data Science Intern at TNG (The Next Generation / TNG Network)*  
* GitHub: [@Shaariff53](https://github.com/Shaariff53)
