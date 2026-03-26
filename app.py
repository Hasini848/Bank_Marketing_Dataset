import streamlit as st
import pandas as pd
import pickle

# Load model, scaler, and encoders using pickle
with open("svm_bank_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

st.title("Bank Subscription Prediction")

# 5 Input Fields
age = st.number_input("Age", min_value=18, max_value=100, value=30)
job = st.selectbox("Job", ["admin.", "blue-collar","entrepreneur","housemaid","management",
                           "retired","self-employed","services","student","technician","unemployed","unknown"])
balance = st.number_input("Balance", value=1000)
contact = st.selectbox("Contact Type", ["cellular","telephone"])
duration = st.number_input("Last Contact Duration (seconds)", value=100)

# Convert input into DataFrame
input_df = pd.DataFrame({
    "age":[age],
    "job":[job],
    "balance":[balance],
    "contact":[contact],
    "duration":[duration]
})

# Button to run prediction
if st.button("Predict"):
    # Encode categorical features using saved encoders
    for col in input_df.select_dtypes(include='object').columns:
        input_df[col] = encoders[col].transform(input_df[col])

    # Scale features
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    st.subheader("Prediction")
    st.write("Subscribed" if prediction[0]==1 else "Not Subscribed")