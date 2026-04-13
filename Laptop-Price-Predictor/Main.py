import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.title("Laptop Price Predictor")


pipe = joblib.load('Laptop_model.pkl')

company_list = ['Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'MSI', 'Toshiba',
                'Samsung']
os_list = ['macOS', 'Windows', 'Linux', 'Android', 'Chrome OS']

col1, col2 = st.columns(2)

with col1:
    select_company = st.selectbox("Select Company", sorted(company_list))
with col2:
    select_os = st.selectbox("Select OS", sorted(os_list))

col3, col4, col5 , col6 = st.columns(4)
with col3:
    inches = st.number_input("Inches")
with col4:
    width = st.number_input("Width")
with col5:
    height = st.number_input("Height")
with col6:
    weight = st.number_input("Weight")

col7, col8 = st.columns(2)
with col7:
    ram = st.number_input("RAM")
with col8:
    ssd = st.number_input("SSD")

col9, col10 = st.columns(2)
with col9:
    gpu = st.text_input("GPU")
with col10:
    cpu = st.text_input("CPU")

col11, col12, col13, col14, col15 , col16= st.columns(6)
with col11:
    touch_screen = st.checkbox("Touch Screen")
with col12:
    ips_display = st.checkbox("IPS Display")
with col13:
    four_K = st.checkbox("4K")
with col14:
    retina = st.checkbox("Retina")
with col15:
    full_hd = st.checkbox("Full HD")
with col16:
    quad_hd = st.checkbox("Quad HD")


if st.button("Predict Price"):
    input_data = {
        'Company': select_company,
        'Size(In)': inches,
        'RAM': ram,
        'OS' : select_os,
        'Weight': weight,
        'Touchscreen': touch_screen,
        'SSD' : ssd,
        'GPU' : gpu,
        'CPU' : cpu,
        'width': width,
        'height': height,
        'IPS': ips_display,
        '4K' : four_K,
        'RETINA': retina,
        'FULL_HD': full_hd,
        'QUAD_HD':  quad_hd
    }

    df = pd.DataFrame([input_data])
    result = pipe.predict(df)
    st.header("Approx Price is: "+ str(result))








