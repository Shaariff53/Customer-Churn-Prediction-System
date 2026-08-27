import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="Multi-Domain Customer Churn Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Contrast, Premium Styling
st.markdown("""
<style>
    /* Global Container Padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        min-width: 360px !important;
        max-width: 420px !important;
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #0F172A !important;
    }

    /* Modern Main Header */
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    
    .header-subtitle {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
        line-height: 1.5;
    }

    /* Expander Cards */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        margin-bottom: 0.8rem !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05) !important;
    }

    [data-testid="stExpander"] summary {
        font-weight: 600 !important;
        font-size: 0.98rem !important;
        color: #0F172A !important;
    }

    /* High-Contrast Inputs & Labels */
    .stSelectbox label, .stNumberInput label, .stSlider label {
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: #1E293B !important;
    }

    /* Primary Action Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF !important;
        font-size: 1.1rem;
        font-weight: 700;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: none;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.3);
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
        box-shadow: 0 6px 12px -2px rgba(37, 99, 235, 0.4);
        transform: translateY(-1px);
    }

    /* Custom Result Cards */
    .risk-card-high {
        background-color: #FFF1F2;
        border: 2px solid #F43F5E;
        border-radius: 12px;
        padding: 1.25rem;
        color: #9F1239;
    }
    .risk-card-moderate {
        background-color: #FEF3C7;
        border: 2px solid #F59E0B;
        border-radius: 12px;
        padding: 1.25rem;
        color: #92400E;
    }
    .risk-card-low {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 12px;
        padding: 1.25rem;
        color: #065F46;
    }
</style>
""", unsafe_allow_html=True)

# Load Telecom Models
@st.cache_resource
def load_telecom_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "telecom_churn_model.pkl")
    columns_path = os.path.join(base_dir, "telecom_model_columns.pkl")
    scaler_path = os.path.join(base_dir, "telecom_scaler.pkl")
    
    model = joblib.load(model_path)
    columns = list(joblib.load(columns_path))
    scaler = joblib.load(scaler_path)
        
    return model, columns, scaler

# Load Streaming (Netflix) Models
@st.cache_resource
def load_streaming_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "streaming_churn_model.pkl")
    columns_path = os.path.join(base_dir, "streaming_model_columns.pkl")
    scaler_path = os.path.join(base_dir, "streaming_scaler.pkl")
    
    model = joblib.load(model_path)
    columns = list(joblib.load(columns_path))
    scaler = joblib.load(scaler_path)
        
    return model, columns, scaler

# --- DOMAIN SELECTION ---
st.sidebar.title("🎯 Select Industry Domain")
domain = st.sidebar.selectbox(
    "Choose Predictor Domain", 
    ["Telecom", "Streaming (Netflix)", "Banking (Coming Soon)"]
)

# Handle Banking Coming Soon
if domain == "Banking (Coming Soon)":
    st.markdown("<h1 class='header-title'>🏦 Banking Churn Predictor</h1>", unsafe_allow_html=True)
    st.info("⚠️ **Banking Churn Predictor module is coming soon!** Please select Telecom or Streaming (Netflix) from the sidebar.")
    st.stop()

# ==============================================================================
# DOMAIN 1: TELECOM CHURN PREDICTOR
# ==============================================================================
if domain == "Telecom":
    try:
        model, columns, scaler = load_telecom_models()
    except Exception as e:
        st.error(f"Error loading Telecom model files: {e}")
        st.stop()

    st.sidebar.markdown("---")
    st.sidebar.title("⚙️ Key Churn Drivers")
    st.sidebar.caption("Adjust key Telecom parameters to evaluate churn risk:")

    # Expander 1: Account & Contract Terms
    with st.sidebar.expander("💳 Account & Contract Terms", expanded=True):
        col1, col2 = st.columns(2)
        contract = col1.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = col2.selectbox(
            "Payment Method", 
            ["Electronic check", "Bank transfer (automatic)", "Credit card (automatic)", "Mailed check"]
        )
        tenure = col1.number_input("Tenure (Months)", min_value=0, max_value=100, value=12, step=1)
        monthly_charges = col2.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
        total_charges = col1.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges), step=1.0)
        paperless_billing = col2.selectbox("Paperless Billing", ["Yes", "No"])

    # Expander 2: Services & Customer Demographics
    with st.sidebar.expander("🌐 Services & Customer Info", expanded=True):
        col3, col4 = st.columns(2)
        internet_service = col3.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        tech_support = col4.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        online_security = col3.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = col4.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        senior_citizen = col3.selectbox("Senior Citizen", ["No", "Yes"])
        partner = col4.selectbox("Partner", ["No", "Yes"])

    # Defaults for minor fields
    gender = "Female"
    dependents = "No"
    phone_service = "Yes"
    multiple_lines = "No"
    device_protection = "No"
    streaming_tv = "No"
    streaming_movies = "No"

    # Main Header
    st.markdown("<h1 class='header-title'>📱 Telecom Customer Churn Predictor</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='header-subtitle'>Analyze Telecom customer churn probability using key commercial, contract, and service indicators. "
        "Adjust parameters in the sidebar and click <b>Predict Churn Risk</b> below.</p>", 
        unsafe_allow_html=True
    )

    st.markdown(
        f"**Selected Telecom Profile:** "
        f"`Contract: {contract}` | `Internet: {internet_service}` | `Tenure: {tenure} months` | "
        f"`Monthly: ${monthly_charges:.2f}` | `Payment: {payment_method}`"
    )

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Churn Risk")

    if predict_btn:
        input_data = {col: 0 for col in columns}
        
        input_data["gender"] = 1 if gender == "Male" else 0
        input_data["SeniorCitizen"] = 1 if senior_citizen == "Yes" else 0
        input_data["Partner"] = 1 if partner == "Yes" else 0
        input_data["Dependents"] = 1 if dependents == "Yes" else 0
        input_data["PhoneService"] = 1 if phone_service == "Yes" else 0
        input_data["PaperlessBilling"] = 1 if paperless_billing == "Yes" else 0

        if f"MultipleLines_{multiple_lines}" in input_data:
            input_data[f"MultipleLines_{multiple_lines}"] = 1
        if f"InternetService_{internet_service}" in input_data:
            input_data[f"InternetService_{internet_service}"] = 1
        if f"OnlineSecurity_{online_security}" in input_data:
            input_data[f"OnlineSecurity_{online_security}"] = 1
        if f"OnlineBackup_{online_backup}" in input_data:
            input_data[f"OnlineBackup_{online_backup}"] = 1
        if f"DeviceProtection_{device_protection}" in input_data:
            input_data[f"DeviceProtection_{device_protection}"] = 1
        if f"TechSupport_{tech_support}" in input_data:
            input_data[f"TechSupport_{tech_support}"] = 1
        if f"StreamingTV_{streaming_tv}" in input_data:
            input_data[f"StreamingTV_{streaming_tv}"] = 1
        if f"StreamingMovies_{streaming_movies}" in input_data:
            input_data[f"StreamingMovies_{streaming_movies}"] = 1
        if f"Contract_{contract}" in input_data:
            input_data[f"Contract_{contract}"] = 1
        if f"PaymentMethod_{payment_method}" in input_data:
            input_data[f"PaymentMethod_{payment_method}"] = 1

        avg_monthly_spend = total_charges / tenure if tenure > 0 else monthly_charges
        input_data["avg_monthly_spend"] = avg_monthly_spend

        if 13 <= tenure <= 24:
            input_data["tenure_group_13-24"] = 1
        elif 25 <= tenure <= 48:
            input_data["tenure_group_25-48"] = 1
        elif tenure >= 49:
            input_data["tenure_group_49+"] = 1

        input_df = pd.DataFrame([input_data])
        scaler_df = pd.DataFrame([[tenure, monthly_charges, avg_monthly_spend]], columns=['tenure', 'MonthlyCharges', 'avg_monthly_spend'])
        scaled_num = scaler.transform(scaler_df)

        input_df['tenure'] = scaled_num[0][0]
        input_df['MonthlyCharges'] = scaled_num[0][1]
        input_df['avg_monthly_spend'] = scaled_num[0][2]

        input_final = input_df.reindex(columns=columns, fill_value=0)

        with st.expander("Debug: model input"):
            st.write(input_final.T)

        churn_prob = model.predict_proba(input_final)[0][1]
        churn_pred = model.predict(input_final)[0]

        st.markdown("### 📊 Prediction Analysis & Results")
        res_col1, res_col2 = st.columns([1.2, 1])
        
        with res_col1:
            if churn_pred == 1:
                st.markdown(
                    f"""
                    <div class='risk-card-high'>
                        <h3 style='margin-top:0; color:#9F1239;'>⚠️ High Churn Risk Detected</h3>
                        <p style='margin-bottom:0; font-size:1.02rem;'>
                            This customer exhibits a <b>{churn_prob*100:.1f}%</b> probability of canceling their service.
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class='risk-card-low'>
                        <h3 style='margin-top:0; color:#065F46;'>✅ Low Churn Risk</h3>
                        <p style='margin-bottom:0; font-size:1.02rem;'>
                            This customer exhibits a <b>{churn_prob*100:.1f}%</b> probability of churn.
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
        with res_col2:
            st.metric(label="Calculated Churn Risk Probability", value=f"{churn_prob * 100:.2f}%")
            st.progress(float(churn_prob))

# ==============================================================================
# DOMAIN 2: STREAMING (NETFLIX) CHURN PREDICTOR
# ==============================================================================
elif domain == "Streaming (Netflix)":
    try:
        s_model, s_columns, s_scaler = load_streaming_models()
    except Exception as e:
        st.error(f"Error loading Streaming model files: {e}")
        st.stop()

    st.sidebar.markdown("---")
    st.sidebar.title("⚙️ Streaming Attributes")
    st.sidebar.caption("Adjust subscriber features to predict cancellation risk:")

    # Expander 1: Subscriber Profile
    with st.sidebar.expander("👤 Subscriber Profile", expanded=True):
        sc1, sc2 = st.columns(2)
        age = sc1.slider("Age", 18, 70, 30)
        gender = sc2.selectbox("Gender", ["Female", "Male", "Other"])
        region = sc1.selectbox("Region", ["North America", "Europe", "Asia", "South America", "Oceania", "Africa"])
        number_of_profiles = sc2.slider("Number of Profiles", 1, 6, 2)

    # Expander 2: Subscription & Payment
    with st.sidebar.expander("💳 Subscription & Billing", expanded=True):
        sc3, sc4 = st.columns(2)
        subscription_type = sc3.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
        monthly_fee = sc4.number_input("Monthly Fee ($)", min_value=0.0, max_value=50.0, value=14.99, step=0.5)
        payment_method = sc3.selectbox("Payment Method", ["Credit Card", "PayPal", "Debit Card", "Gift Card", "Crypto"])
        favorite_genre = sc4.selectbox("Favorite Genre", ["Action", "Comedy", "Drama", "Sci-Fi", "Horror", "Documentary", "Romance"])

    # Expander 3: Viewing & Engagement Activity
    with st.sidebar.expander("📺 Viewing Activity", expanded=True):
        sc5, sc6 = st.columns(2)
        watch_hours = sc5.number_input("Total Watch Hours", min_value=0.0, max_value=2000.0, value=50.0, step=1.0)
        avg_watch_time_per_day = sc6.number_input("Avg Watch Time/Day (Hours)", min_value=0.0, max_value=24.0, value=2.5, step=0.25)
        last_login_days = sc5.number_input("Days Since Last Login", min_value=0, max_value=365, value=3, step=1)
        device = sc6.selectbox("Primary Device", ["TV", "Laptop", "Mobile", "Desktop", "Tablet"])

    # Main Header
    st.markdown("<h1 class='header-title'>🎬 Netflix Streaming Churn Predictor</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='header-subtitle'>Evaluate subscriber churn risk based on viewing activity, subscription tiers, and engagement patterns. "
        "Adjust inputs in the sidebar and click <b>Predict Churn Risk</b> below.</p>", 
        unsafe_allow_html=True
    )

    st.markdown(
        f"**Selected Streaming Profile:** "
        f"`Tier: {subscription_type}` | `Monthly Fee: ${monthly_fee:.2f}` | `Watch Hours: {watch_hours:.0f} hrs` | "
        f"`Last Login: {last_login_days} days ago` | `Device: {device}`"
    )

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Churn Risk")

    if predict_btn:
        # Build dictionary from input fields
        input_dict = {
            'age': age,
            'gender': gender,
            'subscription_type': subscription_type,
            'watch_hours': watch_hours,
            'last_login_days': last_login_days,
            'region': region,
            'device': device,
            'monthly_fee': monthly_fee,
            'payment_method': payment_method,
            'number_of_profiles': number_of_profiles,
            'avg_watch_time_per_day': avg_watch_time_per_day,
            'favorite_genre': favorite_genre
        }

        # One-hot encode with pd.get_dummies and reindex against s_columns
        df_raw = pd.DataFrame([input_dict])
        df_encoded = pd.get_dummies(df_raw)
        input_final = df_encoded.reindex(columns=s_columns, fill_value=0)

        # Scale numeric features
        num_cols = list(s_scaler.feature_names_in_)
        input_final[num_cols] = s_scaler.transform(input_final[num_cols])

        # Debug expander
        with st.expander("Debug: model input"):
            st.write(input_final.T)

        # Predict
        churn_prob = s_model.predict_proba(input_final)[0][1]
        churn_pred = s_model.predict(input_final)[0]

        st.markdown("### 📊 Prediction Analysis & Results")
        res_col1, res_col2 = st.columns([1.2, 1])
        
        with res_col1:
            if churn_prob >= 0.50:
                st.markdown(
                    f"""
                    <div class='risk-card-high'>
                        <h3 style='margin-top:0; color:#9F1239;'>⚠️ High Churn Risk Detected</h3>
                        <p style='margin-bottom:0; font-size:1.02rem;'>
                            This subscriber exhibits a <b>{churn_prob*100:.1f}%</b> probability of canceling their Netflix subscription. 
                            Inactivity or low watch hours relative to cost are primary indicators.
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            elif churn_prob >= 0.25:
                st.markdown(
                    f"""
                    <div class='risk-card-moderate'>
                        <h3 style='margin-top:0; color:#92400E;'>⚡ Moderate Churn Risk</h3>
                        <p style='margin-bottom:0; font-size:1.02rem;'>
                            This subscriber exhibits a <b>{churn_prob*100:.1f}%</b> probability of churn. 
                            Consider targeted content recommendations or promotional retention offers.
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class='risk-card-low'>
                        <h3 style='margin-top:0; color:#065F46;'>✅ Low Churn Risk</h3>
                        <p style='margin-bottom:0; font-size:1.02rem;'>
                            This subscriber exhibits a <b>{churn_prob*100:.1f}%</b> probability of churn. 
                            The account indicates high engagement and stability.
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
        with res_col2:
            st.metric(label="Calculated Streaming Churn Probability", value=f"{churn_prob * 100:.2f}%")
            st.progress(float(churn_prob))
