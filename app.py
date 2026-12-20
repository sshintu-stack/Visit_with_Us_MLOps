"""Streamlit app: predict whether a customer will buy the Wellness Tourism Package.

Loads the model that the GitHub Actions pipeline committed to the
repository (models/best_model.pkl), collects the customer details,
saves them into a dataframe and shows the prediction.
"""

import os

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "best_model.pkl")

st.set_page_config(page_title="Visit with Us - Wellness Package Predictor",
                   page_icon="🧳", layout="centered")


@st.cache_resource
def load_model():
    """Load the trained pipeline (preprocessing + classifier) from the repo."""
    return joblib.load(MODEL_PATH)


def category_options(model, column, fallback):
    """Read the categories the model was trained on, so the form always matches."""
    try:
        cat_columns, cat_pipeline = None, None
        for name, transformer, columns in model.named_steps["preprocessor"].transformers_:
            if name == "cat":
                cat_pipeline, cat_columns = transformer, list(columns)
        index = cat_columns.index(column)
        return list(cat_pipeline.named_steps["encoder"].categories_[index])
    except Exception:
        return fallback


st.title("🧳 Wellness Tourism Package Predictor")
st.write("Enter the customer details to predict whether the customer is "
         "likely to purchase the **Wellness Tourism Package** before "
         "contacting them.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run the GitHub Actions pipeline so that "
             "models/best_model.pkl is committed to the repository.")
    st.stop()

model = load_model()

occupations = category_options(
    model, "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
genders = category_options(model, "Gender", ["Male", "Female"])
marital_statuses = category_options(
    model, "MaritalStatus", ["Single", "Married", "Divorced", "Unmarried"])
designations = category_options(
    model, "Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

with st.form("customer_form"):
    st.subheader("Customer details")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        gender = st.selectbox("Gender", genders)
        marital_status = st.selectbox("Marital status", marital_statuses)
        occupation = st.selectbox("Occupation", occupations)
        designation = st.selectbox("Designation", designations)
        monthly_income = st.number_input("Monthly income", min_value=0,
                                         max_value=1000000, value=22000, step=500)
        city_tier = st.selectbox("City tier", [1, 2, 3])

    with col2:
        persons = st.number_input("Number of persons visiting",
                                  min_value=1, max_value=10, value=3)
        children = st.number_input("Number of children visiting (below age 5)",
                                   min_value=0, max_value=5, value=1)
        trips = st.number_input("Number of trips per year",
                                min_value=0, max_value=30, value=3)
        property_star = st.selectbox("Preferred property star", [3, 4, 5])
        passport = st.selectbox("Holds a valid passport", ["No", "Yes"])
        own_car = st.selectbox("Owns a car", ["No", "Yes"])

    submitted = st.form_submit_button("Predict")

if submitted:
    # Save the inputs into a dataframe with the same columns used in training
    input_df = pd.DataFrame([{
        "Age": age,
        "CityTier": city_tier,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": persons,
        "PreferredPropertyStar": property_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children,
        "Designation": designation,
        "MonthlyIncome": monthly_income,
    }])

    st.subheader("Input data")
    st.dataframe(input_df, hide_index=True)

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    st.subheader("Prediction")
    if prediction == 1:
        st.success(f"Likely to purchase the package "
                   f"(probability {probability:.1%}).")
    else:
        st.warning(f"Unlikely to purchase the package "
                   f"(probability {probability:.1%}).")
