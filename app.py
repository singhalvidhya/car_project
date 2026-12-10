import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. अपने सेव किए हुए ML मॉडल को लोड करना
model = pickle.load(open('car_model.pkl', 'rb'))

# [MAGIC STEP] मॉडल को कौन से फीचर्स किस क्रम में चाहिए, उनकी लिस्ट खुद निकालना
expected_features = model.feature_names_in_

# 2. वेब पेज का टाइटल और हेडिंग सेट करना
st.title("🚗 Used Car Price Predictor")
st.write("Enter the car details below to predict its resale value:")

# 3. यूजर से इनपुट लेने के लिए बॉक्स और ड्रॉपडाउन बनाना
age = st.number_input("Car Age (in years):", min_value=1, max_value=50, value=1, key="car_age")
kms_driven = st.number_input("Kilometers Driven:", min_value=1, value=1, key="km_driven")

fuel = st.selectbox("Fuel Type:", ["select","Diesel", "Electric", "LPG", "Petrol", "CNG"])
seller_type = st.selectbox("Seller Type:", ["Individual", "Dealer", "Trustmark Dealer"])
transmission = st.selectbox("Transmission Type:", ["select","Manual", "Automatic"])
owner = st.selectbox("Owner Type:", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"])

# 4. जब यूजर "Predict Price" बटन दबाए
if st.button("Predict Resale Value 💰"):
    # 1. यहाँ चेक करेंगे कि यूजर ने 'select' तो नहीं छोड़ दिया
    if fuel == "select" or transmission == "select":
        st.warning("⚠️ Please select a valid Fuel Type and Transmission Type before predicting!")
    else:
        # 2. अगर सब सही है, तो ही प्रेडिक्शन का यह पुराना कोड चले (4 स्पेस आगे खिसकाया हुआ)
        input_data = {feature: 0 for feature in expected_features}
        
        # मुख्य फीचर्स की वैल्यू भरना
        if 'km_driven' in input_data:
            input_data['km_driven'] = kms_driven
        if 'Age' in input_data:
            input_data['Age'] = age
            
        # Categorical features को 1 करना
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
            
        # डेटा को DataFrame में बदलना
        input_df = pd.DataFrame([input_data])[expected_features]
        
        # प्रेडिक्शन करना
        prediction = model.predict(input_df)
        prediction_value = np.expm1(prediction[0])
        
        # रिजल्ट स्क्रीन पर दिखाना
        st.success(f"The estimated resale price for this car is: ₹ {round(prediction_value, 2)}")
        
        # --- आपका ग्राफ का कोड इसके नीचे रहेगा ---
        trend_days = [age, age + 2, age + 4, age + 6]
        trend_prices = [prediction_value, prediction_value * 0.85, prediction_value * 0.70, prediction_value * 0.55]
        chart_data = pd.DataFrame({
            'Car Age (Future Years)': trend_days,
            'Estimated Value (₹)': trend_prices
        }).set_index('Car Age (Future Years)')
        st.line_chart(chart_data)
        
        # पुराने रीसेट बटन के पूरे कोड को हटाकर सिर्फ यह लिखें:
# पुराने रीसेट बटन के कोड को हटाकर सिर्फ यह 3 लाइनें लिखें
st.write("---")  # एक पतली लाइन खींचने के लिए
st.components.v1.html(
    """
    <button onclick="window.parent.location.reload()" style="background-color: #FF4B4B; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; font-size: 16px; font-weight: bold; width: 100%;">🔄 Reset Inputs</button>
    """,
    height=50,
)
