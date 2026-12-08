
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
package = joblib.load("models/house_price_model.pkl")

model = package["model"]
features = package["features"]

# Load California Housing data for input ranges
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
df = housing.frame

st.title("California House Price Prediction")

st.write(
    "Enter neighbourhood housing information "
    "to estimate its median house value."
)

st.info(
    "This model estimates median neighbourhood house values "
    "in California. It does not predict an exact individual "
    "house selling price."
)

# Friendly feature descriptions
feature_labels = {
    "MedInc": "Median Income",
    "HouseAge": "Median House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
}

input_data = {}

for feature in features:
    minimum = float(df[feature].min())
    maximum = float(df[feature].max())
    default = float(df[feature].median())

    input_data[feature] = st.number_input(
        feature_labels.get(feature, feature),
        min_value=minimum,
        max_value=maximum,
        value=default
    )

if st.button("Predict House Value"):

    input_df = pd.DataFrame(
        [input_data],
        columns=features
    )

    prediction = model.predict(input_df)[0]

    predicted_dollars = prediction * 100000

    st.success(
        f"Estimated Median House Value: "
        f"${predicted_dollars:,.2f}"
    )
