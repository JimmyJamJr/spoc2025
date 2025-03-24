'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import folium
from streamlit_folium import folium_static
import datetime
import random
# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv







                          

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="US Map with Colored Dots", page_icon="🗺", layout="centered")

st.title("🗺 US Map with Dynamic Markers")
st.write("This map displays two locations with color-coded markers based on a value.")

# User input for forecast date
st.sidebar.header("Enter Forecast Details")
forecast_date = st.sidebar.date_input("Forecast Date", datetime.date.today())

# User input for two locations
st.sidebar.header("Enter Location Details")
location1_name = st.sidebar.text_input("Location 1 Name", "New York")
location1_lat = st.sidebar.number_input("Location 1 Latitude", value=40.7128, format="%.4f")
location1_lon = st.sidebar.number_input("Location 1 Longitude", value=-74.0060, format="%.4f")
location1_value = st.sidebar.number_input("Location 1 Value", value=15)

location2_name = st.sidebar.text_input("Location 2 Name", "Los Angeles")
location2_lat = st.sidebar.number_input("Location 2 Latitude", value=34.0522, format="%.4f")
location2_lon = st.sidebar.number_input("Location 2 Longitude", value=-118.2437, format="%.4f")
location2_value = st.sidebar.number_input("Location 2 Value", value=30)

# User input for value thresholds
st.sidebar.header("Set Value Ranges for Color Change")
threshold_red = st.sidebar.number_input("Red Threshold (Before Value)", value=0.0, format="%.1f")
threshol_yellow = st.sidebar.number_input("Yellow Threshold (At Value)", value=0.0, format="%.1f")
threshold_green = st.sidebar.number_input("Green Threshold (After Value)", value=0.0, format="%.1f")

# Define locations with user input
locations = [
    {"name": location1_name, "lat": location1_lat, "lon": location1_lon, "value": location1_value},
    {"name": location2_name, "lat": location2_lat, "lon": location2_lon, "value": location2_value},
]

# Function to determine marker color
def get_marker_color(value):
    if value < threshold_red:
        return "red"
    elif threshold_red <= value <= threshol_yellow:
        return "yellow"
    else:
        return "green"

# Simple probability model function
def launch_probability(value):
    return round(random.uniform(0, 1) * value, 2)  # Simulated probability based on input value

# Create a folium map centered on the US
m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)

# Add markers to the map
for loc in locations:
    probability = launch_probability(loc["value"])  # Get probability from model
    folium.Marker(
        location=[loc["lat"], loc["lon"]],
        popup=f"{loc['name']}: {loc['value']}°C\nForecast Date: {forecast_date}\nLaunch Probability: {probability}%",
        icon=folium.Icon(color=get_marker_color(loc["value"]))
    ).add_to(m)

# Display the map
folium_static(m)

# Display forecast date and probability results
st.write(f"### Selected Forecast Date: {forecast_date}")
st.write(f"### Launch Probability Predictions")
for loc in locations:
    probability = launch_probability(loc["value"])
    st.write(f"🚀 {loc['name']}: {probability}% Probability of Launch")


    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
