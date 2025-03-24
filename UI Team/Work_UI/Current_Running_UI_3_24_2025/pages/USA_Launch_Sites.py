'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import folium
import requests
from streamlit_folium import folium_static
import datetime
import matplotlib.pyplot as plt
import pandas as pd
# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv







                          

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="US Map with Colored Dots", layout="centered")

st.title("US Map with Dynamic Markers")
st.write("This map displays two locations with color-coded markers based on a value.")

# User input for two locations
st.sidebar.header("Enter Location Details")
location1_name = st.sidebar.text_input("Location 1 Name", "Cape Canaveral Launch Site")
location1_lat = st.sidebar.number_input("Location 1 Latitude", value=28.396837, format="%.4f")
location1_lon = st.sidebar.number_input("Location 1 Longitude", value=-80.605659, format="%.4f")
location1_value = st.sidebar.number_input("Location 1 Value", value=1)

location2_name = st.sidebar.text_input("Location 2 Name", "Vandenberg Launch Site")
location2_lat = st.sidebar.number_input("Location 2 Latitude", value=34.7483, format="%.4f")
location2_lon = st.sidebar.number_input("Location 2 Longitude", value=-120.5182, format="%.4f")
location2_value = st.sidebar.number_input("Location 2 Value", value=-1)

# User input for value thresholds
st.sidebar.header("Set Value Ranges for Color Change")
threshold_red = st.sidebar.number_input("Red Threshold (Before Value)", value=-1.0, format="%.1f")
threshold_yellow = st.sidebar.number_input("Yellow Threshold (At Value)", value=0.0, format="%.1f")
threshold_green = st.sidebar.number_input("Green Threshold (After Value)", value=1.0, format="%.1f")

# Define locations with user input
locations = [
    {"name": location1_name, "lat": location1_lat, "lon": location1_lon, "value": location1_value},
    {"name": location2_name, "lat": location2_lat, "lon": location2_lon, "value": location2_value},
]

# Function to determine marker color
def get_marker_color(value):
    if value < threshold_red:
        return "red"
    elif threshold_red <= value <= threshold_yellow:
        return "yellow"
    else:
        return "green"

# Create a folium map centered on the China
m = folium.Map(location=[37.09024, -95.712891], zoom_start=4)

# Add markers to the map
for loc in locations:
    folium.Marker(
        location=[loc["lat"], loc["lon"]],
        popup=f"{loc['name']}: {loc['value']}°C",
        icon=folium.Icon(color=get_marker_color(loc["value"]))
    ).add_to(m)

# Display the map
folium_static(m)
#---------------------------------------<<<<<<Weather>>>>>>
# User input for latitude and longitude
# Date input
latitude = st.number_input("Enter latitude:", value=28.3968, format="%.4f")
longitude = st.number_input("Enter longitude:", value=-80.6057, format="%.4f")
selected_date = st.date_input("Pick a date", max_value=datetime.date.today())
formatted_date = selected_date.strftime("%Y-%m-%d")

# Fetch weather data on button click
if st.button("Get Weather"):
    # Open-Meteo API URL for forecast on selected date
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}"
        f"&start_date={formatted_date}&end_date={formatted_date}"
        f"&hourly=temperature_2m&current_weather=true&timezone=auto"
    )

    weather_response = requests.get(weather_url).json()

    # Extract current weather (if available)
    if "current_weather" in weather_response:
        current_temp = weather_response["current_weather"]["temperature"]
        wind_speed = weather_response["current_weather"]["windspeed"]
        weather_code = weather_response["current_weather"]["weathercode"]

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

        # Display weather info
        st.subheader(f"Weather for {formatted_date} at ({latitude}, {longitude})")
        st.metric("Temperature", f"{current_temp}°C")
        st.metric("Wind Speed", f"{wind_speed} km/h")
        st.write(f"Condition: **{condition}**")

    # Hourly forecast
    if "hourly" in weather_response and "temperature_2m" in weather_response["hourly"]:
        time_stamps = weather_response["hourly"]["time"]
        hourly_temps = weather_response["hourly"]["temperature_2m"]

        df = pd.DataFrame({"Time": time_stamps, "Temperature (°C)": hourly_temps})

        # Convert string time to datetime
        df["Time"] = pd.to_datetime(df["Time"])
        df.set_index("Time", inplace=True)

        # Plot larger temperature graph
        st.write("**Hourly temperature for selected day**")
        fig, ax = plt.subplots(figsize=(16, 6))  #Bigger graph

        ax.plot(df.index, df["Temperature (°C)"], marker="o", color="green")
        ax.set_xlabel("Time")
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"Hourly Temperature Forecast for {formatted_date}")
        ax.grid(True)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        st.warning("Hourly temperature data not available for this location/date.")

# Background color
# Use st.html to inject CSS (works in latest Streamlit)
st.html("""
    <style>
    .stApp {
        background-color: lightblue; /* Change background color */
    }
    </style>
""")

    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
