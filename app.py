import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ===================================
# PAGE CONFIG
# ===================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ===================================
# CUSTOM CSS
# ===================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f4f6f9;
    }

    h1 {
        color: #2c3e50;
        text-align: center;
    }

    .stButton>button {
        background-color: #3498db;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ===================================
# LOAD MODEL
# ===================================

model = joblib.load("dt_model.pkl")

# ===================================
# LOAD DATASET
# ===================================

df = pd.read_csv("Housing.csv")

# ===================================
# TITLE
# ===================================

st.title("🏠 House Price Prediction using Decision Tree")

st.write(
    "Predict house price using Decision Tree Regressor"
)

# ===================================
# SIDEBAR INPUTS
# ===================================

st.sidebar.header("Enter House Details")

area = st.sidebar.slider(
    "Area",
    500,
    15000,
    3000
)

bedrooms = st.sidebar.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms = st.sidebar.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories = st.sidebar.slider(
    "Stories",
    1,
    5,
    2
)

parking = st.sidebar.slider(
    "Parking",
    0,
    5,
    1
)

# ===================================
# INPUT ARRAY
# ===================================

input_data = np.array([
    [
        area,
        bedrooms,
        bathrooms,
        stories,
        parking
    ]
])

# ===================================
# PREDICTION
# ===================================

if st.button("Predict House Price"):

    prediction = model.predict(input_data)

    st.success(
        f"Predicted House Price: ₹ {prediction[0]:,.2f}"
    )

# ===================================
# VISUALIZATIONS
# ===================================

st.subheader("📊 Dataset Visualizations")

# Price Distribution

fig1 = px.histogram(
    df,
    x='price',
    nbins=30,
    title='House Price Distribution'
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# Area vs Price

fig2 = px.scatter(
    df,
    x='area',
    y='price',
    title='Area vs Price'
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# Bedrooms vs Price

fig3 = px.box(
    df,
    x='bedrooms',
    y='price',
    title='Bedrooms vs Price'
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# Correlation Heatmap

corr = df.corr(numeric_only=True)

fig4 = px.imshow(
    corr,
    text_auto=False,
    title='Correlation Heatmap'
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# Dataset Preview

st.subheader("Dataset Preview")

st.dataframe(df.head())