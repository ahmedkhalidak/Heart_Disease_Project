import streamlit as st
import pandas as pd
import joblib
import os

# --- Load the saved pipeline and model ---
# These paths are relative to the root of your GitHub repository
PREPROCESSOR_PATH = 'models/preprocessor.pkl'
MODEL_PATH = 'models/final_model.pkl'

# Use a try-except block to handle potential file not found errors
try:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(
        "Error: Model or preprocessor file not found. "
        "Please ensure 'final_model.pkl' and 'preprocessor.pkl' exist in the 'models' folder "
        "at the root of your repository."
    )
    st.stop()


# --- Page Configuration ---
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# --- Set up the title and sidebar ---
st.title('❤️ Heart Disease Prediction App')
st.markdown("This app uses a machine learning model to predict the risk of heart disease based on patient data.")
st.sidebar.header('Patient Health Data')


# --- Function to get user input ---
def get_user_input():
    st.sidebar.markdown("### Patient Vitals")
    age = st.sidebar.slider('Age', 29, 77, 54, help="Patient's age in years.")
    trestbps = st.sidebar.slider('Resting Blood Pressure (mm Hg)', 94, 200, 131, help="e.g., 120")
    chol = st.sidebar.slider('Serum Cholestoral (mg/dl)', 126, 564, 246, help="e.g., 200")
    thalach = st.sidebar.slider('Maximum Heart Rate Achieved', 71, 202, 149, help="e.g., 150")
    oldpeak = st.sidebar.slider('ST Depression (oldpeak)', 0.0, 6.2, 1.0, step=0.1, help="ST depression induced by exercise relative to rest.")

    st.sidebar.markdown("### Categorical Features")
    sex = st.sidebar.selectbox('Sex', ('Male', 'Female'))
    cp = st.sidebar.selectbox('Chest Pain Type', ('Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic'))
    fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', ('True', 'False'))
    restecg = st.sidebar.selectbox('Resting Electrocardiographic Results', ('Normal', 'ST-T wave abnormality', 'Left ventricular hypertrophy'))
    exang = st.sidebar.selectbox('Exercise Induced Angina', ('Yes', 'No'))
    slope = st.sidebar.selectbox('Slope of the Peak Exercise ST Segment', ('Upsloping', 'Flat', 'Downsloping'))
    ca = st.sidebar.selectbox('Number of Major Vessels Colored by Flourosopy', (0, 1, 2, 3))
    thal = st.sidebar.selectbox('Thalassemia', ('Normal', 'Fixed defect', 'Reversable defect'))

    # This dictionary will hold all the 20 features required by the preprocessor
    all_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'sex_1', 'cp_2',
                'cp_3', 'cp_4', 'fbs_1', 'restecg_1', 'restecg_2', 'exang_1',
                'slope_2', 'slope_3', 'ca_1.0', 'ca_2.0', 'ca_3.0', 'thal_6.0', 'thal_7.0']
    
    input_data = {col: 0 for col in all_cols}

    # --- Populate the dictionary with user inputs ---
    input_data['age'] = age
    input_data['trestbps'] = trestbps
    input_data['chol'] = chol
    input_data['thalach'] = thalach
    input_data['oldpeak'] = oldpeak

    # --- Convert categorical inputs to the one-hot encoded format ---
    # Sex
    if sex == 'Male': input_data['sex_1'] = 1
    # Chest Pain Type
    if cp == 'Atypical Angina': input_data['cp_2'] = 1
    elif cp == 'Non-anginal Pain': input_data['cp_3'] = 1
    elif cp == 'Asymptomatic': input_data['cp_4'] = 1
    # Fasting Blood Sugar
    if fbs == 'True': input_data['fbs_1'] = 1
    # Resting ECG
    if restecg == 'ST-T wave abnormality': input_data['restecg_1'] = 1
    elif restecg == 'Left ventricular hypertrophy': input_data['restecg_2'] = 1
    # Exercise Induced Angina
    if exang == 'Yes': input_data['exang_1'] = 1
    # Slope
    if slope == 'Flat': input_data['slope_2'] = 1
    elif slope == 'Downsloping': input_data['slope_3'] = 1
    # CA
    if ca == 1: input_data['ca_1.0'] = 1
    elif ca == 2: input_data['ca_2.0'] = 1
    elif ca == 3: input_data['ca_3.0'] = 1
    # Thalassemia
    if thal == 'Fixed defect': input_data['thal_6.0'] = 1
    elif thal == 'Reversable defect': input_data['thal_7.0'] = 1

    # Convert the dictionary to a pandas DataFrame
    return pd.DataFrame([input_data])

# --- Get user input ---
input_df = get_user_input()


# --- Prediction Button ---
st.header("Prediction")
if st.button('Predict Heart Disease Risk', key='predict_button'):
    try:
        # --- 1. Use the pipeline to transform the input data ---
        transformed_data = preprocessor.transform(input_df)
        
        # --- 2. Make a prediction ---
        prediction = model.predict(transformed_data)
        prediction_proba = model.predict_proba(transformed_data)

        # --- 3. Display the result ---
        st.subheader('Prediction Result')
        prob_score = prediction_proba[0][1] * 100
        
        if prediction[0] == 1:
            st.error(f'**High Risk of Heart Disease** (Probability: {prob_score:.2f}%)')
        else:
            st.success(f'**Low Risk of Heart Disease** (Probability: {prob_score:.2f}%)')

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

st.markdown("---")
st.write("Disclaimer: This prediction is based on a machine learning model and is not a substitute for professional medical advice.")