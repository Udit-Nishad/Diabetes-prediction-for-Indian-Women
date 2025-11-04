import pandas as pd
import numpy as np
import joblib
import streamlit as st
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')


@st.cache_resource
def load_model_assets():
    """
    Loads the pre-trained model, scaler, and accuracy from disk.
    This fulfills Step 5 of the roadmap.
    """
    try:
        model = joblib.load('diabetes_model.joblib')
        scaler = joblib.load('scaler.joblib')
        accuracy = joblib.load('model_accuracy.joblib')
        return model, scaler, accuracy
    except FileNotFoundError:
        st.error(
            "Model files (model, scaler, or accuracy) not found. "
            "Please run 'train_model.py' first to generate all files."
        )
        return None, None, None
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None, None


def load_image(image_file):
    """ Helper function to load images with error handling """
    if os.path.exists(image_file):
        st.image(image_file)
    else:
        st.warning(f"Plot not found: '{image_file}'. Please run 'train_model.py'.")


# --- Streamlit App UI ---

# Set page configuration
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="wide")

# Main title
st.title("🩺 Diabetes Prediction App (for Females)")
st.write("""
Enter your health metrics below. The app will predict the likelihood of diabetes using a 
pre-trained Machine Learning model.
""")
st.write("---")

# Load the trained model, scaler, and accuracy
model, scaler, accuracy = load_model_assets()

# Sidebar for model information
st.sidebar.header("Model Information")
if accuracy:
    st.sidebar.metric("Model Accuracy (on test data)", f"{accuracy * 100:.2f}%")
else:
    st.sidebar.warning("Model accuracy not available.")

st.sidebar.info(
    "This app uses a **Random Forest** model. The model was trained on the "
    "PIMA Indians Diabetes Dataset (females, aged 21+), with '0' values in key columns "
    "treated as missing data (mean imputation) and all features scaled."
)

if model and scaler:
    # Create two columns for a cleaner layout
    col1, col2 = st.columns(2)

    with col1:
        st.header("Patient Health Metrics")
        pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=1, step=1,
                                      help="Number of times pregnant")
        glucose = st.number_input("Glucose Level", min_value=0, max_value=250, value=100,
                                  help="Plasma glucose concentration (2 hours after an oral glucose tolerance test)")
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=150, value=70,
                                         help="Diastolic blood pressure")
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20,
                                         help="Triceps skin fold thickness")

    with col2:
        st.header("Additional Metrics")
        insulin = st.number_input("Insulin (mu U/ml)", min_value=0, max_value=1000, value=80,
                                  help="2-Hour serum insulin")
        bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=30.0, format="%.1f",
                              help="Weight in kg / (height in m)^2")
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.4, format="%.3f",
                              help="Scores likelihood of diabetes based on family history")
        age = st.number_input("Age (years)", min_value=21, max_value=120, value=30, step=1)

    st.write("---")

    # Center the "Predict" button
    col_btn_1, col_btn_2, col_btn_3 = st.columns([2, 1, 2])
    with col_btn_2:
        if st.button("Get Prediction", use_container_width=True, type="primary"):
            # Collect inputs into a DataFrame, matching the model's training columns
            # The column order MUST be identical to the training data
            user_input = pd.DataFrame({
                'Pregnancies': [pregnancies],
                'Glucose': [glucose],
                'BloodPressure': [blood_pressure],
                'SkinThickness': [skin_thickness],
                'Insulin': [insulin],
                'BMI': [bmi],
                'DiabetesPedigreeFunction': [dpf],
                'Age': [age]
            })

            # --- Prediction Pipeline (Step 5) ---
            try:
                # 1. Scale the user input using the loaded scaler
                user_input_scaled = scaler.transform(user_input)

                # 2. Make prediction on scaled data
                prediction = model.predict(user_input_scaled)
                prediction_proba = model.predict_proba(user_input_scaled)

                # Get the probability of the positive class (Diabetes)
                prob_diabetes = prediction_proba[0][1]

                st.write("---")
                st.header("Prediction Result")

                # Display result
                if prediction[0] == 1:
                    st.error(f"**Prediction: High Risk of Diabetes**", icon="🚨")
                    st.metric("Confidence (Risk Score)", f"{prob_diabetes * 100:.2f}%")
                else:
                    st.success(f"**Prediction: Low Risk of Diabetes**", icon="✅")
                    st.metric("Confidence (Risk Score)", f"{prob_diabetes * 100:.2f}%")

            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

    st.write("---")

    # --- New EDA Section ---
    with st.expander("Show Exploratory Data Analysis (EDA)"):
        st.header("Exploratory Data Analysis")
        st.write("""
        These plots were generated by `train_model.py` from the `diabetes.csv` dataset. 
        They show the distribution of key features *before* the '0' values were treated as 
        missing data. Note the large spikes at the '0' mark for most features, 
        which is biologically impossible and highlights the data quality issue that 
        was fixed during training.
        """)

        st.subheader("Distribution of Outcomes")
        load_image('outcome_distribution.png')

        st.subheader("Distributions of Key Features (Before Imputation)")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Glucose Level")
            load_image('glucose_histogram_before.png')

            st.markdown("##### Skin Thickness")
            load_image('skinthickness_histogram_before.png')

            st.markdown("##### Blood Pressure")
            load_image('bloodpressure_histogram_before.png')

        with c2:
            st.markdown("##### BMI (Body Mass Index)")
            load_image('bmi_histogram_before.png')

            st.markdown("##### Insulin Level")
            load_image('insulin_histogram_before.png')

else:
    st.warning("Model assets could not be loaded. Please run 'train_model.py' to generate the model files.")


