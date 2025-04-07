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
from math import isclose
import pandas as pd
import matplotlib.pyplot as plt
import requests

st.set_page_config(page_title="Rocket Launch Weather", layout="wide")
st.title("Launch Weather Predictor")

# --- Sidebar Input ---
st.sidebar.header("User Input")
country = st.sidebar.radio("Select a Country", ["Russia", "China", "Iran", "USA"])

# --- Launch Sites ---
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
    ],
    "USA": [
        (28.5721, -80.6480, "Cape"),
        (34.742, -120.572, "Vandenberg Space Force Base")
    ]
}

country_centers = {
    "Russia": [60, 90, 3],
    "China": [35, 105, 4],
    "Iran": [32, 54, 5],
    "USA": [37, -95, 4]
}
map_center, zoom = country_centers[country][:2], country_centers[country][2]
sites = launch_sites[country]

if "selected_site" not in st.session_state or st.session_state.selected_site not in [s[2] for s in sites]:
    st.session_state.selected_site = sites[0][2]

site_names = [site[2] for site in sites]
st.sidebar.selectbox("Select a Launch Site", site_names, index=site_names.index(st.session_state.selected_site), key="selected_site")

selected_coords = next((lat, lon) for lat, lon, name in sites if name == st.session_state.selected_site)
m = folium.Map(location=selected_coords, zoom_start=zoom)

for lat, lon, name in sites:
    color = "red" if name == st.session_state.selected_site else "blue"
    folium.Marker(
        location=[lat, lon],
        popup=name,
        tooltip="Click to select",
        icon=folium.Icon(color=color)
    ).add_to(m)

map_data = st_folium(m, height=550, returned_objects=["last_clicked"])
clicked = map_data.get("last_clicked", None)

if clicked:
    clicked_lat = clicked["lat"]
    clicked_lon = clicked["lng"]
    for lat, lon, name in sites:
        if isclose(lat, clicked_lat, abs_tol=0.01) and isclose(lon, clicked_lon, abs_tol=0.01):
            st.session_state.selected_site = name
            st.experimental_rerun()

min_launch_date = date(2016, 1, 1)
max_launch_date = date.today() + timedelta(days=15)
launch_date = st.sidebar.date_input("Select Launch Date", value=date.today(), min_value=min_launch_date, max_value=max_launch_date)

# --- Weather Variable Selection ---
st.sidebar.subheader("Weather Variables")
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
    if st.sidebar.checkbox(label, value=("Temperature" in label or "Precipitation" in label)):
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

        st.subheader(f"Weather Forecast for {st.session_state.selected_site} on {launch_date}")
        st.dataframe(df.head())

        fig, ax = plt.subplots(figsize=(14, 6))
        plotted = 0

        for label, var in zip(selected_labels, selected_vars):
            base_var = var.replace("_previous_day0", "")
            if base_var in df.columns:
                ax.plot(df.index, df[base_var], label=label)
                plotted += 1
            else:
                st.warning(f"⚠️ Variable `{label}` not in API response")

        if plotted > 0:
            ax.set_title("Weather Forecast Over Time")
            ax.set_xlabel("Time (UTC)")
            ax.set_ylabel("Value")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        else:
            st.error("❌ No selected variables could be plotted.")
    else:
        st.warning("⚠️ No hourly data returned for this site/date.")
except Exception as e:
    st.error(f"❌ API error: {e}")

