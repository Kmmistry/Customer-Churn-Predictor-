import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load("models/churn_pipeline.pkl")


model = load_model()

st.title("📊 Telco Customer Churn Predictor")
st.write(
    "Adjust a subscriber's profile below to estimate their probability of canceling "
    "their service."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Account Info")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox(
        "Contract Type", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=9000.0,
        value=float(tenure * monthly_charges),
        step=10.0,
    )

with col2:
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines", ["No", "Yes", "No phone service"]
    )

with col3:
    st.subheader("Internet & Add-ons")
    internet_service = st.selectbox(
        "Internet Service", ["Fiber optic", "DSL", "No"]
    )
    online_security = st.selectbox(
        "Online Security", ["No", "Yes", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["No", "Yes", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["No", "Yes", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support", ["No", "Yes", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["No", "Yes", "No internet service"]
    )

input_data = pd.DataFrame(
    [
        {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
    ]
)

st.divider()

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    churn_prob = model.predict_proba(input_data)[0][1]
    churn_pct = churn_prob * 100

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("Churn Probability", f"{churn_pct:.1f}%")
    with res_col2:
        st.progress(float(churn_prob))
        if churn_prob >= 0.6:
            st.error("High Churn Risk — Recommend proactive retention offer.")
        elif churn_prob >= 0.35:
            st.warning("Moderate Churn Risk — Monitor engagement and contract renewal.")
        else:
            st.success("Low Churn Risk — Customer is likely to stay.")