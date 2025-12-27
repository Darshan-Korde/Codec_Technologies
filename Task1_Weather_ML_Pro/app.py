"""
Streamlit Weather Prediction Dashboard (Histogram View - LightGBM)

Features:
- Uses OpenWeatherMap API for live weather + AQI and pressure.
- Predicts temperature + descriptive condition (Sunny, Cloudy, Rainy, Hot, Cold).
- Displays 24-hour forecast as a histogram with readable hour labels.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from datetime import datetime
import matplotlib.pyplot as plt

# -----------------------------
# CONFIGURATION
# -----------------------------
API_KEY = "b14059c68ae32248c5f1870cc473f755"  # replace with your actual API key
CITIES = [
    'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
    'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose'
]

# -----------------------------
# LOAD MODELS
# -----------------------------
@st.cache_resource
def load_models():
    try:
        reg_model = joblib.load('regressor_lgbm_2.joblib')
        clf_model = joblib.load('classifier_lgbm_2.joblib')
        return reg_model, clf_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

# -----------------------------
# SYMBOLIC WEATHER CONDITIONS
# -----------------------------
def get_weather_symbol(temp, condition_label):
    if condition_label == 1:
        return "🌧️", "Rainy"
    elif temp < 10:
        return "❄️", "Cold"
    elif 10 <= temp < 20:
        return "☁️", "Cloudy"
    elif 20 <= temp < 35:
        return "☀️", "Sunny"
    else:
        return "🔥", "Hot"

# -----------------------------
# FETCH LIVE WEATHER DATA
# -----------------------------
def fetch_live_weather(city):
    """Fetch current weather + AQI for city from OpenWeatherMap API"""
    try:
        # Weather data
        url_weather = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        res_weather = requests.get(url_weather).json()
        if 'main' not in res_weather:
            st.error(f"Weather fetch failed: {res_weather.get('message', 'Unknown error')}")
            return None

        humidity = res_weather['main']['humidity']
        wind_speed = res_weather['wind']['speed'] * 3.6  # m/s -> km/h
        temperature = res_weather['main']['temp']
        pressure = res_weather['main']['pressure']  # hPa
        lat, lon = res_weather['coord']['lat'], res_weather['coord']['lon']

        

        return {
            "humidity": humidity,
            "wind_speed": wind_speed,
            "temperature": temperature,
            "pressure": pressure,
          
        }

    except Exception as e:
        st.error(f"Failed to fetch live data: {e}")
        return None

# -----------------------------
# PREPROCESS INPUT
# -----------------------------
def preprocess_input(location, date_time, humidity, wind_speed, pressure):
    hour = date_time.hour
    dayofyear = date_time.timetuple().tm_yday
    features = {
        'Location_code': CITIES.index(location),
        'hour_sin': np.sin(2 * np.pi * hour / 24),
        'hour_cos': np.cos(2 * np.pi * hour / 24),
        'day_sin': np.sin(2 * np.pi * dayofyear / 365),
        'day_cos': np.cos(2 * np.pi * dayofyear / 365),
        'Humidity_pct': humidity,
        'Precipitation_mm': 0.0,   # placeholder for classification
        'Wind_Speed_kmh': wind_speed,
        'Pressure_hPa': pressure,
        
    }
    return pd.DataFrame([features])

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="🌦️ Live Weather Predictor", page_icon="🌤️", layout="centered")
st.title("🌦️ AI-Powered Weather Dashboard")
st.title("Weatherly")
st.markdown("### Get real-time weather and 24-hour AI-based prediction")

with st.sidebar:
    st.header("🌍 Select City & Time")
    location = st.selectbox("Select City", CITIES)
    date = st.date_input("Select Date", datetime.now().date())
    time_input = st.time_input("Select Time", datetime.now().time())
    date_time = datetime.combine(date, time_input)
    predict_btn = st.button("🔮 Predict 24-Hour Weather")

# -----------------------------
# MAIN LOGIC
# -----------------------------
reg_model, clf_model = load_models()

if predict_btn:
    live_data = fetch_live_weather(location)
    if not live_data:
        st.stop()

    humidity = live_data['humidity']
    wind_speed = live_data['wind_speed']
    current_temp = live_data['temperature']
    pressure = live_data['pressure']
    

    st.markdown("### 🌡️ **Current Live Weather Data**")
    st.write(f"- Temperature: {current_temp:.1f}°C")
    st.write(f"- Humidity: {humidity}%")
    st.write(f"- Wind Speed: {wind_speed:.1f} km/h")
    st.write(f"- Pressure: {pressure} hPa")
    

    if not reg_model or not clf_model:
        st.error("⚠️ Models not found. Ensure LightGBM models exist.")
        st.stop()

    # -----------------------------
    # 24-hour forecast visualization
    # -----------------------------
    st.markdown("### 📈 24-Hour Weather Forecast")
    hours = np.arange(24)
    temp_preds, cond_preds, hour_labels = [], [], []

    for h in hours:
        time_point = date_time.replace(hour=h, minute=0)
        df_hour = preprocess_input(location, time_point, humidity, wind_speed, pressure)
        temp_h = reg_model.predict(df_hour)[0]
        cond_h = clf_model.predict(df_hour)[0]

        temp_preds.append(temp_h)
        cond_preds.append(cond_h)
        label = time_point.strftime("%I %p").lstrip("0")
        hour_labels.append(label)

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(hour_labels, temp_preds, color="skyblue", edgecolor="black")
    ax.set_title(f"Temperature Forecast for Next 24 Hours in {location}", fontsize=14)
    ax.set_xlabel("Time of Day", fontsize=12)
    ax.set_ylabel("Predicted Temperature (°C)", fontsize=12)
    plt.xticks(rotation=45)

    

    st.pyplot(fig)
