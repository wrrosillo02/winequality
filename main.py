import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the saved model and scaler
model = joblib.load("wine_quality_model.joblib")
scaler = joblib.load("scaler.joblib")

# Streamlit App
st.title("🍷 Wine Quality Prediction App")
st.write("Enter the wine characteristics to predict if it is **Good Quality (≥7)** or **Not Good (<7)**.")

# Define wine feature inputs
feature_names = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

# Collect user input
user_input = {}
for feature in feature_names:
    user_input[feature] = st.number_input(f"{feature}", min_value=0.0, step=0.01)

# Predict button
if st.button("Predict Wine Quality"):
    # Convert input into DataFrame
    input_df = pd.DataFrame([user_input])
    
    # Scale the input
    input_scaled = scaler.transform(input_df)
    
    # Prediction
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    confidence = np.max(probabilities) * 100  # highest probability in %
    
    if prediction == 1:
        st.success(f"✅ This wine is predicted to be **Good Quality (≥7)** "
                   f"with **{confidence:.2f}% confidence**.")
    else:
        st.error(f"❌ This wine is predicted to be **Not Good (<7)** "
                 f"with **{confidence:.2f}% confidence**.")
    
    # Show both class probabilities
    st.subheader("Prediction Probabilities:")
    st.write({
        "Not Good (<7)": f"{probabilities[0]*100:.2f}%",
        "Good (≥7)": f"{probabilities[1]*100:.2f}%"
    })
