# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import pickle
import sklearn
import folium
from streamlit_folium import st_folium

from keras.models import load_model
from datetime import datetime, timezone, timedelta

from utils import data_processor
from utils.data_processor import angle_transform

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Prediction", page_icon="🗺", layout="centered")
st.title("Prediction")

st.markdown(
    """
    <style>
    /* This targets the overall sidebar container */
    [data-testid="stSidebar"] {
        background-color: #CFB991; /* any valid CSS color code */
    }
    /* Optionally, change the hover color */
    [data-testid="stButton"] > button:hover {
        background-color: white; /* your chosen hover color */
        border: 2px solid #CFB991;
        color: #CFB991;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Initialize session state variables if not already set
if "loaded_model" not in st.session_state:
    st.session_state.loaded_model = None
if "predict_data" not in st.session_state:
    st.session_state.predict_data = None
if "predict_data_processed" not in st.session_state:
    st.session_state.predict_data_processed = None
if "model_message" not in st.session_state:
    st.session_state.model_message = ""
if "datetime_val" not in st.session_state:
    st.session_state.datetime_val = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
if "prediction_range" not in st.session_state:
    st.session_state.prediction_range = None

# Find all model files
models_folder = st.session_state.model_dir if "model_dir" in st.session_state else "./models"
model_files = [f for f in os.listdir(models_folder) if f.endswith(".keras") or f.endswith(".h5") or f.endswith(".pkl")]
if not model_files:
    st.error("No model files found in the models folder.")

# Read launch sites from file
try:
    friendly_sites_df = pd.read_csv("data/friendly_sites.csv")
except FileNotFoundError as e:
    st.error(str(e))
    raise FileNotFoundError("Error: 'data/friendly_sites.csv' not found. Please ensure the file exists at the specified path.") from e
try:
    adversary_sites_df = pd.read_csv("data/adversary_sites.csv")
except FileNotFoundError as e:
    st.error(str(e))
    raise FileNotFoundError("Error: 'data/adversary_sites.csv' not found. Please ensure the file exists at the specified path.") from e

countries = pd.concat([friendly_sites_df["Country"], adversary_sites_df["Country"]]).unique()
friendly_countries = friendly_sites_df["Country"].unique()
adversary_countries = adversary_sites_df["Country"].unique()

# Get the launch sites of the currently selected country
# Default to USA if no country selected
if "selected_country" not in st.session_state:
    st.session_state.selected_country = friendly_countries[0]
else:
    print("selected country: ", st.session_state.selected_country)
if st.session_state.selected_country in friendly_countries:
    selected_country_sites = friendly_sites_df[friendly_sites_df["Country"] == st.session_state.selected_country]["Site"]
else:
    selected_country_sites = adversary_sites_df[adversary_sites_df["Country"] == st.session_state.selected_country]["Site"]
if "selected_site" not in st.session_state:
    st.session_state.selected_site = selected_country_sites[0]

col1, col2 = st.columns(2)
with col1:
    def country_select_callback():
        # st.session_state.selected_country = selected
        if st.session_state.selected_country in friendly_countries:
            selected_country_sites = \
            friendly_sites_df[friendly_sites_df["Country"] == st.session_state.selected_country]["Site"]
        else:
            selected_country_sites = \
            adversary_sites_df[adversary_sites_df["Country"] == st.session_state.selected_country]["Site"]
        st.session_state.selected_site = list(selected_country_sites)[0]

    default_index = list(countries).index(st.session_state.selected_country)
    st.selectbox("Select Country", countries, key="selected_country", index=default_index, on_change=country_select_callback)

with col2:
    default_index = list(selected_country_sites).index(st.session_state.selected_site)
    st.selectbox("Select a launch site", selected_country_sites, index=default_index, key="selected_site")

with st.expander("Launch Site Info"):
    # st.write("Launch Site Info")
    if st.session_state.selected_country in friendly_countries:
        type = "Friendly"
        country = st.session_state.selected_country
        lat = friendly_sites_df[friendly_sites_df["Site"] == st.session_state.selected_site][
            "LAT"].squeeze()
        lon = friendly_sites_df[friendly_sites_df["Site"] == st.session_state.selected_site][
            "LON"].squeeze()
    else:
        type = "Adversary"
        country = st.session_state.selected_country
        lat = adversary_sites_df[adversary_sites_df["Site"] == st.session_state.selected_site][
            "LAT"].squeeze()
        lon = adversary_sites_df[adversary_sites_df["Site"] == st.session_state.selected_site][
            "LON"].squeeze()
    st.write(f"***{st.session_state.selected_site}***")
    st.write("Country: ", country)
    st.write("Country Type: ", type)
    st.write(f"Lat: {lat:.4f}, Lon: {lon:.4f}")
    map = folium.Map(location=[lat, lon], zoom_start=4)
    folium.Marker([lat, lon]).add_to(map)
    st_folium(map, width=700, height=300)


    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
