'''
# Name: Wyatt and Jacob
# Date: 4/4/2025
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''
import streamlit as st
import folium
from streamlit_folium import st_folium
from datetime import date, timedelta
import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import os

# Setup Open-Meteo API client with caching and retry mechanism
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Streamlit App Title
st.title("Rocket Launch Weather Predictor")

# Sidebar for User Input
st.sidebar.header("User Input")

# Get the directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Move up to 'Finalized UI'
finalized_ui_dir = os.path.abspath(os.path.join(script_dir, ".."))

# Build the path to the CSV in 'data' folder
csv_path = os.path.join(finalized_ui_dir, "data", "adversary_sites_with_closest_stations.csv")

# Check if CSV exists
if not os.path.exists(csv_path):
    st.error(f"CSV file 'adversary_sites_with_closest_stations.csv' not found at: {csv_path}")
    st.stop()

# Load the CSV
launch_df = pd.read_csv(csv_path)


launch_df = pd.read_csv(csv_path)  # Expects columns: country, latitude, longitude, site_name

# Country Selection
countries = sorted(launch_df['Country'].unique())
country = st.sidebar.radio("Select a Country", countries)

# Filter launch sites by selected country
country_sites = launch_df[launch_df['Country'] == country]

# Auto-fill logic variables
clicked_site = None
site_names = country_sites['Site'].tolist()

# Display Interactive Map and capture click first
latitudes = country_sites['LAT']
longitudes = country_sites['LON']
padding = 0.5  # degree buffer around the edges
min_lat, max_lat = latitudes.min() - padding, latitudes.max() + padding
min_lon, max_lon = longitudes.min() - padding, longitudes.max() + padding
avg_lat = (min_lat + max_lat) / 2
avg_lon = (min_lon + max_lon) / 2
m = folium.Map(location=[avg_lat, avg_lon], zoom_start=5)

for _, row in country_sites.iterrows():
    folium.Marker([row['LAT'], row['LON']], popup=row['Site'], tooltip=row['Site']).add_to(m)

m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])
map_data = st_folium(m, width=700, height=500)

# Determine if a map click changed the selected site
if map_data and map_data.get("last_object_clicked"):
    click_lat = map_data["last_object_clicked"]["lat"]
    click_lon = map_data["last_object_clicked"]["lng"]
    for _, row in country_sites.iterrows():
        if abs(row['LAT'] - click_lat) < 0.01 and abs(row['LON'] - click_lon) < 0.01:
            clicked_site = row['Site']
            break

# Select box and update only if no click happened
selected_site = st.sidebar.selectbox("Select a Launch Site", site_names, index=site_names.index(clicked_site) if clicked_site else 0)
selected_info = country_sites[country_sites['Site'] == selected_site].iloc[0]
selected_coords = (selected_info['LAT'], selected_info['LON'])

# Fetch Weather Data for Selected Launch Site
latitude, longitude = selected_coords
min_launch_date = date(2016, 1, 1)
max_launch_date = date.today() + timedelta(days=15)
launch_date = st.sidebar.date_input("Select Date", value=date.today(), min_value=min_launch_date, max_value=max_launch_date)

# Set dynamic lead time constraints
max_lead_time = max(0, min(7, 15 - (launch_date - date.today()).days))
lead_time = st.sidebar.number_input("Lead Time (days)", min_value=0, max_value=max_lead_time, value=0)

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
    st.subheader(f"Weather Forecast for {selected_site} on {launch_date}")
    st.write(hourly_dataframe)
else:
    st.error("Failed to fetch weather data. Please try again later.")
