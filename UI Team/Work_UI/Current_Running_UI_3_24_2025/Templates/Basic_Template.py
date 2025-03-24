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
from datetime import date, timedelta
import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry



# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv







                          

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv



# Setup Open-Meteo API client with caching and retry mechanism
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Streamlit App Title
st.title("Rocket Launch Weather Predictor")

# Sidebar for User Input
st.sidebar.header("User Input")
latitude = st.sidebar.number_input("Enter Latitude", value=19.614492, format="%.6f")
longitude = st.sidebar.number_input("Enter Longitude", value=110.951133, format="%.6f")

# Define date constraints
min_launch_date = date(2016, 1, 1)
max_launch_date = date.today() + timedelta(days=15)
launch_date = st.sidebar.date_input("Select Date", value=date.today(), min_value=min_launch_date, max_value=max_launch_date)

lead_time = st.sidebar.number_input("Lead Time (days)", min_value=0, max_value=7, value=1)

# Create a Folium Map with Default Location
m = folium.Map(location=[latitude, longitude], zoom_start=5)
folium.Marker([latitude, longitude], popup="Launch Location", tooltip="Rocket Launch Site").add_to(m)

# Display Map
folium_static(m)

# Fetch Weather Data from Open-Meteo Previous Model Runs API
forecast_date = launch_date + timedelta(days=lead_time)
lead_time_str = f"day{lead_time}"
api_url = "https://previous-runs-api.open-meteo.com/v1/forecast"
params = {
    "latitude": latitude,
    "longitude": longitude,
    "hourly": [
        f"temperature_2m_previous_{lead_time_str}", f"relative_humidity_2m_previous_{lead_time_str}",
        f"dew_point_2m_previous_{lead_time_str}", f"apparent_temperature_previous_{lead_time_str}",
        f"precipitation_previous_{lead_time_str}", f"rain_previous_{lead_time_str}",
        f"showers_previous_{lead_time_str}", f"snowfall_previous_{lead_time_str}",
        f"weather_code_previous_{lead_time_str}", f"pressure_msl_previous_{lead_time_str}",
        f"cloud_cover_previous_{lead_time_str}", f"surface_pressure_previous_{lead_time_str}",
        f"wind_speed_10m_previous_{lead_time_str}", f"wind_direction_10m_previous_{lead_time_str}",
        f"wind_speed_80m_previous_{lead_time_str}", f"wind_speed_120m_previous_{lead_time_str}",
        f"wind_speed_180m_previous_{lead_time_str}", f"wind_direction_80m_previous_{lead_time_str}",
        f"wind_direction_120m_previous_{lead_time_str}", f"wind_direction_180m_previous_{lead_time_str}"
    ],
    "models": "best_match",
    "start_date": forecast_date.strftime("%Y-%m-%d"),
    "end_date": forecast_date.strftime("%Y-%m-%d")
}

responses = openmeteo.weather_api(api_url, params=params)

if responses:
    response = responses[0]
    hourly = response.Hourly()
    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }
    
    # Extract hourly weather data
    weather_params = params["hourly"]
    for i, param in enumerate(weather_params):
        hourly_data[param] = hourly.Variables(i).ValuesAsNumpy()
    
    hourly_dataframe = pd.DataFrame(data=hourly_data)
    st.subheader("Weather Forecast for Launch Date")
    st.write(hourly_dataframe)
else:
    st.error("Failed to fetch weather data. Please try again later.") 



    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
