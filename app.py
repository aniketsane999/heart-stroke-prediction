import streamlit as st
import pandas as pd
import pickle

model = pickle.load(open("KNN_model.pkl",'rb'))

columns = pickle.load(open("columns.pkl", "rb"))

try:
    scaler = pickle.load(open("scaler.pkl", "rb"))
    use_scaler = True
except:
    use_scaler = False

st.title("📊 Heart Stroke Prediction By Aniket Sane ")
st.markdown("Provide the following details.")
age = st.slider("Age:" , 18 , 100 , 40)
sex = st.selectbox("SEX:", ["M" , "F"])
chest_pain = st.selectbox("Chest pain type:",[ 'ATA', 'NAP', 'ASY', 'TA' ])
resting_bp = st.number_input("Resting Blood Pressure:", 80 , 200 , 120)
cholestrole = st.number_input("Cholestrole (MG / DL)", 100 , 600 ,200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/DL",[0,1])
eesting_ecg = st.selectbox("RestingECG", ['Normal', 'SVH' , 'ST'])
max_hr = st.number_input("Maximum Heart Rate:", 60 , 220 , 150)
exercise_angina = st.selectbox("Excersise Angina", ['Y', 'N'])
st_slope = st.selectbox("ST Slope", ['Up', "Flat", "Down"])

if st.button("Predict"):
    raw_input = {
    "Age": age,
    "Sex": sex,
    "ChestPainType": chest_pain,
    "RestingBP": resting_bp,
    "Cholesterol": cholestrole,
    "FastingBS": fasting_bs,
    "RestingECG": eesting_ecg,
    "MaxHR": max_hr,
    "ExerciseAngina": exercise_angina,
    "ST_Slope": st_slope
}
     
    input_data = pd.DataFrame([raw_input])

# One-hot encode categorical variables
    input_data = pd.get_dummies(input_data)

# Add missing columns
    for col in columns:
        if col not in input_data.columns:
            input_data[col] = 0

# Keep the same column order as training
    input_data = input_data[columns]

# Scale
    if use_scaler:
        input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]



    if prediction == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Haeart Disease")