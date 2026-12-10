import streamlit as st
import pandas as pd
import pickle

# 1. अपने सेव किए हुए ML मॉडल को लोड करना
model = pickle.load(open('car_model.pkl', 'rb'))

# [MAGIC STEP] मॉडल को कौन से फीचर्स किस क्रम में चाहिए, उनकी लिस्ट खुद निकालना
expected_features = model.feature_names_in_

# 2. वेब पेज का टाइटल और हेडिंग सेट करना
st.title("🚗 Used Car Price Predictor")
st.write("Enter the car details below to predict its resale value:")

# 3. यूजर से इनपुट लेने के लिए बॉक्स और ड्रॉपडाउन बनाना
age = st.number_input("Car Age (in years):", min_value=0, max_value=40, value=5)
kms_driven = st.number_input("Kilometers Driven:", min_value=0, value=30000)

fuel = st.selectbox("Fuel Type:", ["Diesel", "Electric", "LPG", "Petrol", "CNG"])
seller_type = st.selectbox("Seller Type:", ["Individual", "Dealer", "Trustmark Dealer"])
transmission = st.selectbox("Transmission Type:", ["Manual", "Automatic"])
owner = st.selectbox("Owner Type:", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"])

# 4. जब यूजर "Predict Price" बटन दबाए
if st.button("Predict Resale Value 💰"):
    # एक खाली डिक्शनरी बनाना जिसमें सारे फीचर्स पहले 0 होंगे
    input_data = {feature: 0 for feature in expected_features}
    
    # मुख्य फीचर्स की वैल्यू भरना
    if 'km_driven' in input_data:
        input_data['km_driven'] = kms_driven
    if 'Age' in input_data:
        input_data['Age'] = age
        
    # Categorical features को 1 करना (One-Hot Encoding मैच करने के लिए)
    fuel_col = f"fuel_{fuel}"
    if fuel_col in input_data:
        input_data[fuel_col] = 1
        
    seller_col = f"seller_type_{seller_type}"
    if seller_col in input_data:
        input_data[seller_col] = 1
        
    trans_col = f"transmission_{transmission}"
    if trans_col in input_data:
        input_data[trans_col] = 1
        
    owner_col = f"owner_{owner}"
    if owner_col in input_data:
        input_data[owner_col] = 1

    # डेटा को DataFrame में बदलना और मॉडल के अनुसार सही क्रम में सेट करना
    input_df = pd.DataFrame([input_data])[expected_features]
    
    # प्रेडिक्शन करना
    prediction = model.predict(input_df)
    
    # रिजल्ट को स्क्रीन पर दिखाना
    st.success(f"The estimated resale price for this car is: ₹ {round(prediction[0], 2):,}")