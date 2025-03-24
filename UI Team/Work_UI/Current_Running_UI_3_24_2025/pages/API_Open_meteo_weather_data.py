'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import pandas as pd
import requests
import datetime
import matplotlib.pyplot as plt
# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv



# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Open-Meteo Weather Forcast Test", layout="centered")

st.title("Open-Meteo Weather App")
st.write("Get weather forecast for any launch site!!!")

# User input for latitude and longitude
latitude = st.number_input("Enter latitude:", value=40.7128, format="%.4f")
longitude = st.number_input("Enter longitude:", value=-74.0060, format="%.4f")


if st.button("Get Weather"):
    # Fetch weather data from Open-Meteo API
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current_weather=true&hourly=temperature_2m"
    weather_response = requests.get(weather_url).json()

    # Extract current weather data
    current_temp = weather_response["current_weather"]["temperature"]
    wind_speed = weather_response["current_weather"]["windspeed"]
    weather_code = weather_response["current_weather"]["weathercode"]

    # Weather description mapping (simplified)
    weather_conditions = {
        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Rime Fog",
        51: "Drizzle",
        53: "Moderate Drizzle",
        55: "Heavy Drizzle",
        61: "Rain Showers",
        63: "Moderate Rain",
        65: "Heavy Rain",
        80: "Light Showers",
        81: "Moderate Showers",
        82: "Heavy Showers",
        95: "Thunderstorms",
        96: "Thunderstorms + Hail",
    }

    condition = weather_conditions.get(weather_code, "Unknown Weather")

    # Display weather information
    st.subheader(f"Location: ({latitude}, {longitude})")
    st.metric("Temperature", f"{current_temp}°C")
    st.metric("Wind Speed", f"{wind_speed} km/h")
    st.write(f"Condition: **{condition}**")

    # Hourly temperature trend visualization
    hourly_temps = weather_response["hourly"]["temperature_2m"]
    time_stamps = [datetime.datetime.utcnow() + datetime.timedelta(hours=i) for i in range(len(hourly_temps))]

    df = pd.DataFrame({"Time": time_stamps[:24], "Temperature (°C)": hourly_temps[:24]})
    df.set_index("Time", inplace=True)

    # Plot temperature trend
    st.write("**Hourly Temperature Trend**")
    fig, ax = plt.subplots()
    ax.plot(df.index, df["Temperature (°C)"], marker="o", linestyle="-", color="blue")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Hourly Temperature Forecast")
    ax.grid()
    st.pyplot(fig)








    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
