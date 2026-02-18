import streamlit as st
import numpy as np
import pickle

# Load model and other artifacts
with open("lightgbm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("num_imputer.pkl", "rb") as f:
    imputer = pickle.load(f)

with open("features.pkl", "rb") as f:
    feature_list = pickle.load(f)

st.title("Claim Approval Predictor")
st.markdown("Enter claim data to predict if the claim will be **Approved (Yes)** or **Denied (No)**.")

# Create Streamlit inputs
lag_days = st.slider("Lag Days", 0, 100, 10)
start_day = st.slider("Start Day", 1, 31, 15)
weekday = st.slider("Weekday (0=Mon)", 0, 6, 2)
processed_in_jan = st.selectbox("Processed in January?", ["No", "Yes"])
settlement_month = st.selectbox("Settlement Month", list(range(1, 13)))
transaction_month = st.selectbox("Transaction Month", list(range(1, 13)))
quantity = st.number_input("Quantity", 0.0, 10.0, step=0.1)
net = st.number_input("Net Amount", 0.0, 5000.0, step=10.0)
gross = st.number_input("Gross Amount", 0.0, 5000.0, step=10.0)
list_price = st.number_input("List Price", 0.0, 5000.0, step=10.0)
payment = st.number_input("Payment Amount", 0.0, 5000.0, step=10.0)
patient_share = st.number_input("Patient Share", 0.0, 1000.0, step=10.0)

# Dummy encoded A_Type columns — example with three types
type_3 = st.checkbox("A_Type_3.0")
type_5 = st.checkbox("A_Type_5.0")
type_6 = st.checkbox("A_Type_6.0")

# Encoded clinician IDs (for demo purpose, use numeric ID inputs)
ordering_clinician = st.number_input("Ordering Clinician ID (encoded)", 0, 10000, step=1)
service_clinician = st.number_input("Service Clinician ID (encoded)", 0, 10000, step=1)

# Convert checkbox values to binary
type_3 = int(type_3)
type_5 = int(type_5)
type_6 = int(type_6)

processed_in_jan = 1 if processed_in_jan == "Yes" else 0

# Create input in correct order
input_data = np.array([[start_day, weekday, lag_days,
                        processed_in_jan, settlement_month, transaction_month,
                        quantity, net, gross, list_price, payment, patient_share,
                        ordering_clinician, service_clinician,
                        type_3, type_5, type_6]])

# Apply imputation (or scaling if you had one)
input_data = imputer.transform(input_data)

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.success("✅ Claim will be **APPROVED**." if prediction == 1 else "❌ Claim will be **DENIED**.")
