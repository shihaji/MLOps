
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
from PIL import Image


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "linear_regression.joblib"

ASSETS_DIR = BASE_DIR / "_assets"


# --------------------------------------------------
# FEATURE CONFIGURATION
# --------------------------------------------------

FEATURE_COLUMNS = [
    "payment_sequential",
    "payment_installments",
    "payment_value",
    "price",
    "freight_value",
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# STREAMLIT APPLICATION
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="Olist Customer Satisfaction Prediction",
        page_icon="📊",
        layout="wide",
    )

    st.title(
        "End-to-End Customer Satisfaction Prediction"
    )

    st.write(
        "Predict customer satisfaction using the trained "
        "machine learning model."
    )

    # ----------------------------------------------
    # DISPLAY PIPELINE IMAGES
    # ----------------------------------------------

    high_level_image = ASSETS_DIR / "high_level_overview.png"

    if high_level_image.exists():

        st.image(
            Image.open(high_level_image),
            caption="High-Level ML Pipeline",
            use_container_width=True,
        )

    pipeline_image = (
        ASSETS_DIR / "training_and_deployment_pipeline_updated.png"
    )

    if pipeline_image.exists():

        st.image(
            Image.open(pipeline_image),
            caption="Training and Prediction Pipeline",
            use_container_width=True,
        )

    # ----------------------------------------------
    # PROBLEM STATEMENT
    # ----------------------------------------------

    st.markdown("### Problem Statement")

    st.markdown(
        """
        The objective of this application is to predict customer
        satisfaction based on order and product features.

        The machine learning workflow uses:

        - ZenML for pipeline orchestration.
        - MLflow for experiment tracking.
        - Scikit-learn for model training.
        - Joblib for model persistence.
        - Streamlit for the user interface.
        """
    )

    # ----------------------------------------------
    # FEATURE INPUTS
    # ----------------------------------------------

    st.sidebar.header("Enter Product and Payment Details")

    payment_sequential = st.sidebar.number_input(
        "Payment Sequential",
        min_value=0.0,
        value=1.0,
    )

    payment_installments = st.sidebar.number_input(
        "Payment Installments",
        min_value=0.0,
        value=1.0,
    )

    payment_value = st.sidebar.number_input(
        "Payment Value",
        min_value=0.0,
        value=100.0,
    )

    price = st.sidebar.number_input(
        "Price",
        min_value=0.0,
        value=85.0,
    )

    freight_value = st.sidebar.number_input(
        "Freight Value",
        min_value=0.0,
        value=15.0,
    )

    product_name_length = st.sidebar.number_input(
        "Product Name Length",
        min_value=0.0,
        value=40.0,
    )

    product_description_length = st.sidebar.number_input(
        "Product Description Length",
        min_value=0.0,
        value=200.0,
    )

    product_photos_qty = st.sidebar.number_input(
        "Product Photos Quantity",
        min_value=0.0,
        value=3.0,
    )

    product_weight_g = st.sidebar.number_input(
        "Product Weight (grams)",
        min_value=0.0,
        value=500.0,
    )

    product_length_cm = st.sidebar.number_input(
        "Product Length (cm)",
        min_value=0.0,
        value=20.0,
    )

    product_height_cm = st.sidebar.number_input(
        "Product Height (cm)",
        min_value=0.0,
        value=10.0,
    )

    product_width_cm = st.sidebar.number_input(
        "Product Width (cm)",
        min_value=0.0,
        value=15.0,
    )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if st.button("Predict Customer Satisfaction"):

        model = load_model()

        if model is None:

            st.error(
                "Trained model not found. "
                "Please run the ZenML training pipeline first."
            )

            st.info(
                "Run: python run_deployment.py --config deploy"
            )

            st.stop()

        input_data = pd.DataFrame(
            [
                {
                    "payment_sequential": payment_sequential,
                    "payment_installments": payment_installments,
                    "payment_value": payment_value,
                    "price": price,
                    "freight_value": freight_value,
                    "product_name_lenght": product_name_length,
                    "product_description_lenght": product_description_length,
                    "product_photos_qty": product_photos_qty,
                    "product_weight_g": product_weight_g,
                    "product_length_cm": product_length_cm,
                    "product_height_cm": product_height_cm,
                    "product_width_cm": product_width_cm,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        try:

            prediction = model.predict(input_data)

            predicted_score = float(prediction[0])

            st.success(
                "Customer satisfaction prediction completed!"
            )

            st.metric(
                label="Predicted Customer Satisfaction Score",
                value=f"{predicted_score:.2f}",
            )

            st.caption(
                "Expected target scale: 0–5, assuming your training "
                "target uses this scale."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {str(e)}"
            )

    # ----------------------------------------------
    # MODEL RESULTS
    # ----------------------------------------------

    if st.button("Show Model Results"):

        st.subheader("Model Evaluation Results")

        st.write(
            "The following are the model comparison results "
            "provided in your original application."
        )

        results_df = pd.DataFrame(
            {
                "Models": ["LightGBM", "XGBoost"],
                "MSE": [1.804, 1.781],
                "RMSE": [1.343, 1.335],
            }
        )

        st.dataframe(
            results_df,
            use_container_width=True,
        )

        feature_importance_image = (
            ASSETS_DIR / "feature_importance_gain.png"
        )

        if feature_importance_image.exists():

            st.subheader("Feature Importance")

            st.image(
                Image.open(feature_importance_image),
                caption="Feature Importance Gain",
                use_container_width=True,
            )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
