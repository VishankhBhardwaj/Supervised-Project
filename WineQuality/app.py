import joblib
import streamlit as st
import numpy as np
import pandas as pd
model,X_test,y_test,feature_names=joblib.load("rf_wine_model.pkl")
st.title("🍷 Random Forest Wine Quality Classifier")


st.subheader("Wine features")
fixed_acidity = st.number_input("Fixed Acidity", min_value=0.0, max_value=20.0, value=7.0)
volatile_acidity = st.number_input("Volatile Acidity", min_value=0.0, max_value=2.0, value=0.5)
citric_acid = st.number_input("Citric Acid", min_value=0.0, max_value=1.0, value=0.3)
residual_sugar = st.number_input("Residual Sugar", min_value=0.0, max_value=20.0, value=2.5)
chlorides = st.number_input("Chlorides", min_value=0.0, max_value=1.0, value=0.08)
free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", min_value=0.0, max_value=100.0, value=15.0)
total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", min_value=0.0, max_value=300.0, value=50.0)
density = st.number_input("Density", min_value=0.9, max_value=1.1, value=0.996)
pH = st.number_input("pH", min_value=0.0, max_value=14.0, value=3.2)
sulphates = st.number_input("Sulphates", min_value=0.0, max_value=2.0, value=0.6)
alcohol = st.number_input("Alcohol", min_value=0.0, max_value=20.0, value=10.0)

features = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                      free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]])
prediction = model.predict(features)[0]
st.success(f"Predicted Wine Quality: {prediction}")
