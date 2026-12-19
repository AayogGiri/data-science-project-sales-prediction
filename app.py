
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Retail Sales Prediction",
    page_icon="🛒",
    layout="centered"
)

# Load saved model
artifacts = joblib.load("retail_sales_model.pkl")

model = artifacts["model"]
feature_columns = artifacts["features"]

# Extract categorical options from trained OneHotEncoder
preprocessor = model.named_steps["preprocessor"]

cat_columns = next(
    columns for name, transformer, columns
    in preprocessor.transformers_
    if name == "cat"
)

cat_pipeline = preprocessor.named_transformers_["cat"]
encoder = cat_pipeline.named_steps["encoder"]

category_options = dict(zip(cat_columns, encoder.categories_))

# Application title
st.title("🛒 Retail Sales Prediction")
st.write(
    "Predict retail sales amount using an XGBoost "
    "Machine Learning Model."
)

st.divider()

# Input form
with st.form("retail_sales_form"):

    st.header("📋 Enter Customer & Product Details")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Customer Age",
            min_value=1,
            max_value=100,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            category_options["gender"]
        )

        region = st.selectbox(
            "Region",
            category_options["region"]
        )

        city = st.selectbox(
            "City",
            category_options["city"]
        )

        product_category = st.selectbox(
            "Product Category",
            category_options["product_category"]
        )

    with col2:

        product_name = st.selectbox(
            "Product Name",
            category_options["product_name"]
        )

        quantity = st.number_input(
            "Quantity",
            min_value=1,
            value=1
        )

        unit_price = st.number_input(
            "Unit Price",
            min_value=0.0,
            value=100.0
        )

        discount_pct = st.number_input(
            "Discount Percentage",
            min_value=0.0,
            value=0.0
        )

        payment_method = st.selectbox(
            "Payment Method",
            category_options["payment_method"]
        )

    st.divider()

    submit = st.form_submit_button(
        "🚀 Predict Sales Amount",
        use_container_width=True
    )

# Prediction
if submit:

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "region": region,
        "city": city,
        "product_category": product_category,
        "product_name": product_name,
        "quantity": quantity,
        "unit_price": unit_price,
        "discount_pct": discount_pct,
        "payment_method": payment_method
    }])

    # Maintain original training feature order
    input_data = input_data[feature_columns]

    # Predict
    prediction = model.predict(input_data)[0]

    # Display result
    st.success("Prediction completed successfully!")

    st.subheader("💰 Predicted Sales Amount")

    st.metric(
        label="Estimated Sales",
        value=f"{prediction:,.2f}"
    )

    st.info(
        "This prediction is generated using your trained "
        "XGBoost regression model."
    )
