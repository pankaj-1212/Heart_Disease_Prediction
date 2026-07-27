import streamlit as st
import pickle
import numpy as np

# 1. Load the saved model and scaler files
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# 2. Web app title and interface setup
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title('Heart Disease Prediction System ❤️')
st.write('Fill in the patient details to check the probability of heart disease.')

# 3. Create column layout for inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Age', min_value=1, max_value=120, value=40)
    cp = st.selectbox('Chest Pain Type (0 to 3)', [0, 1, 2, 3])
    chol = st.number_input('Serum Cholesterol (mg/dl)', value=240)
    restecg = st.selectbox('Resting ECG Results (0, 1, 2)', [0, 1, 2])
    exang = st.selectbox('Exercise Induced Angina (1=Yes, 0=No)', [1, 0])

with col2:
    sex = st.selectbox('Sex (1=Male, 0=Female)', [1, 0])
    trestbps = st.number_input('Resting Blood Pressure (mm Hg)', value=130)
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)', [1, 0])
    thalach = st.number_input('Maximum Heart Rate Achieved', value=150)
    oldpeak = st.number_input('Oldpeak (ST depression)', value=0.0, step=0.1)

slope = st.selectbox('Slope of Peak Exercise ST Segment (0, 1, 2)', [0, 1, 2])

# 4. Prediction button and logic
if st.button('Predict', use_container_width=True):
    # Convert input data to numpy array
    features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope]])
    
    # Transform data using the loaded scaler
    scaled_features = scaler.transform(features)
    
    # Get prediction from the model
    prediction = model.predict(scaled_features)
    
    # Display the result
    st.markdown("---")
    if prediction[0] == 1:
        st.error('### ⚠️ The person HAS heart disease.')
    else:
        st.success('### ✅ The person does NOT have heart disease.')