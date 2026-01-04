import streamlit as st
import joblib
import numpy as np

model = joblib.load("dt_model.pkl")

st.title("Decision Tree Classifier")

features = st.text_input("Enter features (comma separated)")

if st.button("Predict"):
    data = np.array(features.split(",")).astype(float).reshape(1, -1)
    result = model.predict(data)
    st.success(f"Prediction: {result[0]}")
