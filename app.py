import streamlit as st
import pandas as pd
import joblib
import lightgbm as lgb
from geopy.distance import geodesic

#loading thr model
model = joblib.load("fraud_detection_model.jb")
encoder = joblib.load('label_encoder.jb')

#function to handle the distance between the transaction location and the card holder location
def haversine(lat1, lon1, lat2, lon2):
    return geodesic((lat1, lon1), (lat2, lon2)).km

#title for the interface
st.title("Fraud Detection System")
st.write("Enter the Transaction Details Below")

#input areas
merchant = st.text_input("Merchant Name")
category = st.text_input("Category")
amt = st.number_input("Transaction Amount", min_value=0.0, format="%.2f")
lat = st.number_input("Latitude",format="%.6f")
long = st.number_input("Longitude",format="%.6f")
merch_lat = st.number_input("Merchant Latitude",format="%.6f")
merch_long = st.number_input("Merchant Longitude",format="%.6f")
hour = st.slider("Transaction Hour",0,23,12)
day = st.slider("Transaction Day",1,31,15)
month = st.slider("Transaction Month",1,12,6)
gender = st.selectbox("Gender",["Male","Female"])
cc_num = st.text_input("Credit Card Number")

#after getting the input of longitude and latitude, we will pre-process it through the function
#created above which we will give to the model for prediction
distance = haversine(lat,long,merch_lat,merch_long)

#create a button that checks for fraud
#create a pandas dataframe for all the inputs received from the user
#encode categorical columns which are the merchant catory and the gender with help of label we loaded above
#trasform the credit card number received from the user or the predictions
#after all the pre-processing on the user's input, we will pass the Panda's dataframe of input to the model for the predictions
#after getting the predictions from the model we will show it on the web interface
#if the prediction received is 1 then the transaction is fraudulent and if prediction is 0 then transaction is legitimate

if st.button("Check for Fraud"):
    if merchant and category and cc_num:
        input_data = pd.DataFrame([[merchant, category, amt, distance, hour, day, month, gender, cc_num]],
                                  columns=['merchant', 'category', 'amt', 'distance', 'hour', 'day', 'month', 'gender', 'cc_num'])
        
        categorical_col =  ['merchant', 'category', 'gender']
        for col in categorical_col:
            try:
                input_data[col] = encoder[col].transform(input_data[col])
            except ValueError:
                input_data[col]=-1
        
        input_data['cc_num'] = input_data['cc_num'].apply(lambda x:hash(x) %(10 ** 2))
        prediction = model.predict(input_data)[0]
        result = "Fraudulent Transaction" if prediction == 1 else "Legitimate Transaction"
        st.subheader(f"Prediction: {result}")
    else:
        st.error("Please Fill all required fields")