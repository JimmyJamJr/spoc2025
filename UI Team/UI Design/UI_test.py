import streamlit as st
import folium
from streamlit_folium import folium_static
from datetime import date, timedelta
import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry

# Setup Open-Meteo API client with caching and retry mechanism
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Streamlit App Title
st.title("Rocket Launch Weather Predictor")

# Sidebar for User Input
st.sidebar.header("User Input")

# Country Selection
country = st.sidebar.radio("Select a Country", ["Russia", "China", "Iran"])

# Launch Sites Data
launch_sites = {
    "Russia": [
        (59.328, 39.944, "Vologda-20 Missile Base"),
        (80.616, 58.049, "Ernst Krenkel Observatory"),
        (62.927, 40.574, "Plesetsk Cosmodrome"),
        (57.255, 33.069, "Gorodomlya Island"),
        (51.416, 128.116, "Svobodny Cosmodrome"),
        (48.567, 45.720, "Kapustin Yar"),
        (51.883, 128.334, "Vostochny Cosmodrome"),
        (51.884, 128.332, "Vostochny Cosmodrome Site 1A"),
        (51.885, 128.335, "Vostochny Cosmodrome Site 1S")
    ],
    "China": [
        (40.958, 100.291, "Jiuquan Satellite Launch Center"),
        (37.590, 112.550, "Taiyuan Satellite Launch Center"),
        (28.246, 102.026, "Xichang Satellite Launch Center"),
        (19.614, 110.951, "Hainan Island Launch Site"),
        (39.847, 106.003, "Jilantai Missile Test Range")
    ],
    "Iran": [
        (35.234, 53.922, "Imam Khomeini Space Center"),
        (34.640, 50.876, "Qom Space Center"),
        (35.243, 53.950, "Semnan Launch Pad"),
        (35.745, 50.949, "Mahdasht Space Center"),
        (34.985, 50.780, "Kenesht Canyon Missile Site"),
        (33.543, 51.128, "Panj Pelleh Missile Site")
    ]
}

# Set map center and zoom level based on selected country
country_centers = {
    "Russia": [60, 90, 3],
    "China": [35, 105, 4],
    "Iran": [32, 54, 5]
}
map_center, map_zoom = country_centers[country][:2], country_centers[country][2]

# Create a Folium Map with Default Location
m = folium.Map(location=map_center, zoom_start=map_zoom)

# Add Markers for Selected Country
for lat, lon, name in launch_sites[country]:
    folium.Marker([lat, lon], popup=name, tooltip=name).add_to(m)

# Display Map
folium_static(m)

# User selects a launch site
selected_site = st.sidebar.selectbox("Select a Launch Site", [site[2] for site in launch_sites[country]])
selected_coords = next((lat, lon) for lat, lon, name in launch_sites[country] if name == selected_site)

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
