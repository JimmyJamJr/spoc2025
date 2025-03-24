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
location1_name = st.sidebar.text_input("Location 1 Name", "Jiuquan Satellite Launch Center")
location1_lat = st.sidebar.number_input("Location 1 Latitude", value=40.9601, format="%.4f")
location1_lon = st.sidebar.number_input("Location 1 Longitude", value=100.2983, format="%.4f")
location1_value = st.sidebar.number_input("Location 1 Value", value=1)

location2_name = st.sidebar.text_input("Location 2 Name", "Wenchang Space Launch Site")
location2_lat = st.sidebar.number_input("Location 2 Latitude", value=19.6144, format="%.4f")
location2_lon = st.sidebar.number_input("Location 2 Longitude", value=110.9516, format="%.4f")
location2_value = st.sidebar.number_input("Location 2 Value", value=-1)

location3_name = st.sidebar.text_input("Location 3 Name", "Hainan Island Launch Site")
location3_lat = st.sidebar.number_input("Location 3 Latitude", value=19.6145, format="%.4f")
location3_lon = st.sidebar.number_input("Location 3 Longitude", 110.9511, format="%.4f")
location3_value = st.sidebar.number_input("Location 3 Value", value=0)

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
m = folium.Map(location=[30.2873, 105.6249], zoom_start=4)

# Add markers to the map
for loc in locations:
    folium.Marker(
        location=[loc["lat"], loc["lon"]],
        popup=f"{loc['name']}: {loc['value']}°C",
        icon=folium.Icon(color=get_marker_color(loc["value"]))
    ).add_to(m)

# Display the map
folium_static(m)





    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
