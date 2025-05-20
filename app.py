import pandas as pd
import streamlit as st
import joblib

# Load model, features, and encoder
model = joblib.load('model.pkl')
features = joblib.load('feature.pkl')  # Ensure this is a list
modified_encoder = joblib.load('modified_encoder.pkl')

st.title('Smart Watch Fitness Prediction')

# input dictionary
def input_dict():
    data = {}
    
    for feature in features:
        if feature in modified_encoder.feature_names_in_:
            idx = list(modified_encoder.feature_names_in_).index(feature)
            categories = modified_encoder.categories_[idx]
            data[feature] = st.selectbox(f"Select {feature}:", options=categories)
        else:
            data[feature] = st.number_input(f"Enter {feature}:", value=0.0)
    
    return data

# Get user input
user_input = input_dict()


if st.button('Predict'):
    df = pd.DataFrame([user_input])
    df = df[features]
    
   # encoding the categorical values
    df[modified_encoder.feature_names_in_] = modified_encoder.transform(df[modified_encoder.feature_names_in_])
    
    # Ensure correct feature order
    df = df[model.feature_names_in_]
    
    prediction = model.predict(df)
    st.success(f"Predicted Rating: {prediction[0]:.2f}")