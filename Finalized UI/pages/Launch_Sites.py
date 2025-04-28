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
import requests
import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import os
import matplotlib.pyplot as plt

# Tell Streamlit to load Leaflet’s CSS so marker icons render immediately.
st.markdown(
    """
    <link
      rel="stylesheet"
      href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css"
      integrity="sha512-xwE/4gFTKJmFSw8+Gxyg3QAnbxV2sPyXQ5ttuU3XChvohIMfE1OzKA8byM3zFhc1T"
      crossorigin=""
    />
    """,
    unsafe_allow_html=True,
)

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
csv_path = os.path.join(finalized_ui_dir, "data", "adversary_sites.csv")

# Check if CSV exists
if not os.path.exists(csv_path):
    st.error(f"CSV file 'adversary_sites.csv' not found at: {csv_path}")
    st.stop()

# Load both adversary and friendly CSVs
adversary_csv_path = os.path.join(finalized_ui_dir, "data", "adversary_sites.csv")
friendly_csv_path = os.path.join(finalized_ui_dir, "data", "friendly_sites.csv")

# Check if files exist
if not os.path.exists(adversary_csv_path):
    st.error(f"Adversary CSV file not found at: {adversary_csv_path}")
    st.stop()

if not os.path.exists(friendly_csv_path):
    st.error(f"Friendly CSV file not found at: {friendly_csv_path}")
    st.stop()

# Read them
adversary_df = pd.read_csv(adversary_csv_path)
friendly_df = pd.read_csv(friendly_csv_path)

# Add a new column to each to distinguish type
adversary_df["Type"] = "Adversary"
friendly_df["Type"] = "Friendly"

# Combine into one big dataframe
sites_df = pd.concat([adversary_df, friendly_df], ignore_index=True)

# Country Selection
countries = sorted(sites_df['Country'].unique())
country = st.sidebar.radio("Select a Country", countries)

# Filter launch sites by selected country
country_sites = sites_df[sites_df['Country'] == country]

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
            print(f"clicked site: {clicked_site}")
            st.session_state.selected_country = row['Country']
            st.session_state.selected_site = row['Site']
            st.success(f"Selected launch site: {st.session_state.selected_site}, {st.session_state.selected_country}.\nGo to the Prediction tab to make a prediction.", icon=":material/check:")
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
hourly_data = {
    "time": pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    )
}

# Extract the data for each selected variable
for i, param in enumerate(weather_params):
    try:
        hourly_data[param] = hourly.Variables(i).ValuesAsNumpy()
    except Exception as e:
        st.warning(f"Could not load data for: {param} — {e}")

# Create DataFrame
hourly_dataframe = pd.DataFrame(data=hourly_data)

# Display it
st.subheader(f"Weather Forecast for {selected_site} on {launch_date}")
st.dataframe(hourly_dataframe.head())

#--- Weather Variable Selection ---
with st.sidebar.expander("Weather Variables", expanded=False):
    st.markdown("Select the variables you'd like to include in the forecast plot.")
    
    weather_options = {
        "Temperature (2m)": "temperature_2m_previous_day0",
        "Relative Humidity (2m)": "relative_humidity_2m_previous_day0",
        "Dew Point (2m)": "dew_point_2m_previous_day0",
        "Precipitation": "precipitation_previous_day0",
        "Rain": "rain_previous_day0",
        "Showers": "showers_previous_day0",
        "Snowfall": "snowfall_previous_day0",
        "Weather Code": "weather_code_previous_day0",
        "Pressure (MSL)": "pressure_msl_previous_day0",
        "Cloud Cover": "cloud_cover_previous_day0",
        "Surface Pressure": "surface_pressure_previous_day0",
        "Wind Speed (10m)": "wind_speed_10m_previous_day0",
        "Wind Direction (10m)": "wind_direction_10m_previous_day0",
        "Wind Speed (80m)": "wind_speed_80m_previous_day0",
        "Wind Speed (120m)": "wind_speed_120m_previous_day0",
        "Wind Speed (180m)": "wind_speed_180m_previous_day0",
        "Wind Direction (80m)": "wind_direction_80m_previous_day0",
        "Wind Direction (120m)": "wind_direction_120m_previous_day0",
        "Wind Direction (180m)": "wind_direction_180m_previous_day0"
    }

    selected_labels = []
    selected_vars = []
    for label, full_api_var in weather_options.items():
        if st.checkbox(label, value=("Temperature" in label or "Precipitation" in label), key=label):
            selected_labels.append(label)
            selected_vars.append(full_api_var)

latitude, longitude = selected_coords
api_url = "https://previous-runs-api.open-meteo.com/v1/forecast"
params = {
    "latitude": latitude,
    "longitude": longitude,
    "hourly": selected_vars,
    "models": "best_match",
    "start_date": launch_date.strftime("%Y-%m-%d"),
    "end_date": launch_date.strftime("%Y-%m-%d"),
    "timezone": "UTC"
}

try:
    response = requests.get(api_url, params=params)
    response.raise_for_status()
    data = response.json()

    if "hourly" in data and "time" in data["hourly"]:
        df = pd.DataFrame(data["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        df.set_index("time", inplace=True)

        st.subheader(f"Weather Forecast Plot for {selected_site} on {launch_date}")

        fig, ax = plt.subplots(figsize=(34, 16))  # Bigger chart
        plotted = 0

        for label, var in zip(selected_labels, selected_vars):
            base_var = var.replace("_previous_day0", "")
            if base_var in df.columns:
                ax.plot(df.index, df[base_var], label=label, linewidth=2)
                plotted += 1
            else:
                st.warning(f"Variable `{label}` not in API response")

        if plotted > 0:
            ax.set_title("Weather Forecast Over 24Hrs", fontsize=34)
            ax.set_xlabel("Time (UTC)", fontsize=30)
            ax.set_ylabel("Value", fontsize=30)
            ax.tick_params(axis='both', labelsize=26)
            ax.legend(fontsize=26)
            ax.grid(True)
            st.pyplot(fig)
        else:
            st.error("No selected variables could be plotted.")
    else:
        st.warning("No hourly data returned for this site/date.")
except Exception as e:
    st.error(f"API error: {e}")
# Color of the Background
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #CFB991;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)
