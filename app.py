import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# Cache model and preprocessors so they load once instead of on every click
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model('ann_model.h5')
    with open('LabelEncoder_Gender.pkl', 'rb') as file:
        label_encoder_gender = pickle.load(file)
    with open('OHE_Geography.pkl', 'rb') as file:
        onehot_encoder_geo = pickle.load(file)
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    return model, label_encoder_gender, onehot_encoder_geo, scaler

model, label_encoder_gender, onehot_encoder_geo, scaler = load_artifacts()

# App Title
st.title('Customer Churn Prediction')
st.write('Enter customer details below to predict the likelihood of churn.')

# User Inputs
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92, 40)
balance = st.number_input('Balance', min_value=0.0, value=None, step=1000.0, placeholder='Enter balance...')
credit_score = st.number_input('Credit Score', min_value=300, max_value=850, value=None, placeholder='Enter credit score (300-850)...')
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=None, step=1000.0, placeholder='Enter estimated salary...')
tenure = st.slider('Tenure (Years)', 0, 10, 3)
num_of_products = st.slider('Number of Products', 1, 4, 2)
has_cr_card = st.selectbox('Has Credit Card', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
is_active_member = st.selectbox('Is Active Member', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')

# Predict churn
if st.button('Predict Churn'):
    if balance is None or credit_score is None or estimated_salary is None:
        st.warning('⚠️ Please fill in Balance, Credit Score, and Estimated Salary before predicting.')
    else:
        # Prepare input data matching exact training column order
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Gender': [label_encoder_gender.transform([gender])[0]],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_of_products],
            'HasCrCard': [has_cr_card],
            'IsActiveMember': [is_active_member],
            'EstimatedSalary': [estimated_salary]
        })

        # One-hot encode 'Geography'
        geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
        geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

        # Combine one-hot encoded columns with input data
        input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

        # Scale the input data
        input_data_scaled = scaler.transform(input_data)

        prediction = model.predict(input_data_scaled)
        prediction_proba = prediction[0][0]

        st.subheader(f'Churn Probability: {prediction_proba * 100:.2f}%')

        if prediction_proba > 0.5:
            st.error('⚠️ The customer is likely to churn.')
        else:
            st.success('✅ The customer is not likely to churn.')
