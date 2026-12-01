import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.title("📈 Sales Prediction App")
st.write("Advertising kharcha dalo, Sale ka andaza pao!")

# Data Load
url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/Advertising.csv"
data = pd.read_csv(url)

X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

st.sidebar.header("Advertising Budget ($1000s me)")
tv = st.sidebar.slider("TV", 0, 300, 150)
radio = st.sidebar.slider("Radio", 0, 50, 25)
newspaper = st.sidebar.slider("Newspaper", 0, 100, 30)

if st.button("Sale Batao"):
    prediction = model.predict([[tv, radio, newspaper]])
    st.success(f"Predicted Sales: {prediction[0]:.2f} Units (1000s me)")

st.write("---")
st.write("Sample Data:")
st.dataframe(data.head())
