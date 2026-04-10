import streamlit as st
from model import predict_heart_disease

st.title("Heart Disease Prediction App")

st.write("Enter patient details below:")

age = st.number_input("Age")
sex = st.number_input("Sex (1 = male, 0 = female)")
cp = st.number_input("Chest Pain Type")
trestbps = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.number_input("Fasting Blood Sugar")
restecg = st.number_input("Resting ECG")
thalach = st.number_input("Max Heart Rate")
exang = st.number_input("Exercise Induced Angina")
oldpeak = st.number_input("Oldpeak")
slope = st.number_input("Slope")
ca = st.number_input("CA")
thal = st.number_input("Thal")

if st.button("Predict"):
    input_data = (
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak,
        slope, ca, thal
    )

    result = predict_heart_disease(input_data)

    if result == 0:
        st.success("The person does NOT have heart disease")
    else:
        st.error("The person HAS heart disease")