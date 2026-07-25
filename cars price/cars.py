from sklearn.preprocessing import StandardScaler
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="🚗 Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("random_forest_regressor_model.joblib")
scaler = joblib.load("standard_scaler.joblib")

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

h1{
    color:#1565C0;
    text-align:center;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    background:#1565C0;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#0D47A1;
}

div[data-testid="metric-container"]{
    border-radius:15px;
    padding:20px;
    background:white;
    box-shadow:0px 3px 10px rgba(0,0,0,0.15);
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("🚗 Car Price Prediction")
st.write(
    "Predict the estimated market price of a car using a trained Random Forest Regression model."
)

st.divider()

# ---------------------------------------------------
# INPUTS
# ---------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    make = st.selectbox(
        "Car Make",
        ["Audi", "BMW", "Ford", "Honda", "Toyota"]
    )

    model_name = st.selectbox(
        "Car Model",
        ["Model A", "Model B", "Model C", "Model D", "Model E"]
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Diesel", "Electric", "Petrol"]
    )

    transmission = st.selectbox(
        "Transmission",
        ["Automatic", "Manual"]
    )

with col2:

    engine = st.number_input(
        "Engine Size (Litres)",
        min_value=0.5,
        max_value=8.0,
        value=2.0,
        step=0.1
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=datetime.now().year,
        value=2020
    )

    mileage = st.number_input(
        "Mileage (km)",
        min_value=0,
        value=50000
    )

# ---------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------

current_year = datetime.now().year

car_age = current_year - year

if car_age == 0:
    mileage_per_year = mileage
else:
    mileage_per_year = mileage / car_age

# ---------------------------------------------------
# PREDICT
# ---------------------------------------------------

if st.button("🚀 Predict Car Price"):

    input_df = pd.DataFrame({

        "Engine Size":[engine],

        "Make_Audi":[1 if make=="Audi" else 0],
        "Make_BMW":[1 if make=="BMW" else 0],
        "Make_Ford":[1 if make=="Ford" else 0],
        "Make_Honda":[1 if make=="Honda" else 0],
        "Make_Toyota":[1 if make=="Toyota" else 0],

        "Model_Model A":[1 if model_name=="Model A" else 0],
        "Model_Model B":[1 if model_name=="Model B" else 0],
        "Model_Model C":[1 if model_name=="Model C" else 0],
        "Model_Model D":[1 if model_name=="Model D" else 0],
        "Model_Model E":[1 if model_name=="Model E" else 0],

        "Fuel Type_Diesel":[1 if fuel=="Diesel" else 0],
        "Fuel Type_Electric":[1 if fuel=="Electric" else 0],
        "Fuel Type_Petrol":[1 if fuel=="Petrol" else 0],

        "Transmission_Automatic":[1 if transmission=="Automatic" else 0],
        "Transmission_Manual":[1 if transmission=="Manual" else 0],

        "Car_Age":[car_age],
        "Mileage_Per_Year":[mileage_per_year]

    })

    # Scale numerical features
    numeric_cols = [
        "Engine Size",
        "Car_Age",
        "Mileage_Per_Year"
    ]

    scaler = StandardScaler()

    numeric_cols = ['mileage', 'engine_size', 'year'] # Example numeric fields


    prediction = model.predict(input_df)[0]

    st.success("Prediction Completed Successfully!")

    st.metric(
        "Estimated Car Price",
        f"${prediction:,.2f}"
    )

    st.balloons()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("About")

st.sidebar.info(
    """
    **Machine Learning Model**

    • Algorithm: Random Forest Regressor

    • Features: 18

    • Numerical Scaling:
        - Engine Size
        - Car Age
        - Mileage Per Year

    • One-Hot Encoded Features:
        - Make
        - Model
        - Fuel Type
        - Transmission
    """
)

st.sidebar.success("Developed using Streamlit + Scikit-Learn")