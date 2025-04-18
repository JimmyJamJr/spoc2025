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
# from utils.data_processor import angle_transform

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


# Function for returning a dictionary of the format code: file_path
# for each adversarial launch site given the directory
def gather_adversarial_ua(dir_path: str) -> dict:
    file_dict = {}
    # Find all csv files in dir
    for file_name in os.listdir(dir_path):
        if file_name.endswith(".csv"):
            # Names are in the form SAR_14210_UA_{code}.csv
            parts = file_name.split("_")
            code = parts[3].split(".")[0]
            file_path = os.path.join(dir_path, file_name)
            file_dict[code] = file_path
    return file_dict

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
    st.session_state.prediction_range = 1

if "date_time" not in st.session_state:
    st.session_state.date_time = datetime.now(timezone.utc)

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

# Read the adversarial UA data from file
adversarial_ua_dict = gather_adversarial_ua("data/adversarial_ua/")
print(adversarial_ua_dict)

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

# Multi-select box to select models for prediction
st.multiselect("Select Prediction Model(s)", model_files, key = "selected_models")
# TODO: Support multiple models
# if len(st.session_state.selected_models) > 1:
    # st.error("Prediction from multiple models not supported")

col1, col2 = st.columns(2)
with col1:
    day = st.date_input("Enter Prediction Date (UTC):", st.session_state.date_time.date())
with col2:
    time = st.text_input("Time (HH:MM):", st.session_state.date_time.strftime("%H:%M"))

    # Check if the time passed in is a valid time
    try:
        time = datetime.strptime(time, "%H:%M").time()
        date_time = datetime.combine(day, time)
        st.session_state.datetime = date_time
        st.session_state.datetime_val = date_time.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        st.session_state.date_time = datetime.combine(day,  datetime.now(timezone.utc).time())
        st.session_state.datetime_val = st.session_state.date_time.strftime("%Y-%m-%d %H:%M:%S")
        st.rerun()

# Current time hint
st.write(f"**Current time is:** *{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}*")

# Textbox for prediction range
st.number_input("Enter Prediction Range:", value = 1, min_value = 1, step = 1, key="prediction_range")

# Display text for prediction range
start_datetime = st.session_state.date_time# Predict button, disabled if no models selected
end_datetime = start_datetime + timedelta(hours=st.session_state.prediction_range)
st.write(f"Prediction will go from *{start_datetime.strftime('%Y-%m-%d %H:%M')}* "
         f"to *{end_datetime.strftime('%Y-%m-%d %H:%M')}*")

# Predict button, disabled if no models selected
if st.button("Predict", disabled=not len(st.session_state.selected_models)):
    with st.status("Getting predictions..."):
        # 1) Gather processed inputs once
        inputs = st.session_state.predict_data_processed  # shape (H, F)

        all_model_probs = []
        # 2) Loop through every selected model file
        for model_name in st.session_state.selected_models:
            st.write(f"🔄 Loading {model_name}…")
            model_path = os.path.join(models_folder, model_name)

            try:
                # 3a) Keras model
                if model_name.endswith((".keras", ".h5")):
                    mdl = load_model(model_path)
                    raw = mdl.predict(inputs)       # shape (H,1) or (H,)
                    probs = raw.squeeze().tolist()

                # 3b) pickle’d scikit‑learn
                else:
                    with open(model_path, "rb") as f:
                        mdl = pickle.load(f)
                    if hasattr(mdl, "predict_proba"):
                        pp = mdl.predict_proba(inputs)
                        # positive class is column 1
                        probs = [float(p[1]) for p in pp]
                    else:
                        pr = mdl.predict(inputs)
                        probs = [float(x) for x in pr]

            except Exception as e:
                st.error(f"Error loading {model_name}: {e}")
                probs = [0.0] * len(inputs)

            all_model_probs.append(probs)

        # 4) Ensemble average across models → shape (H,)
        import numpy as np
        avg_probs = np.mean(np.vstack(all_model_probs), axis=0).tolist()

    # 5) downstream logic stays the same, but use avg_probs instead of single-model `probs`
    if st.session_state.selected_country not in friendly_countries:
        st.warning("Using estimated UA conditions for adversarial launch site")

    with st.expander("Predicted probabilities (averaged)"):
        initial_time = datetime.strptime(
            st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S"
        )
        pred_times = [
            (initial_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M")
            for i in range(len(avg_probs))
        ]

        for t, p in zip(pred_times, avg_probs):
            if p > 0.5:
                st.success(f"{t} → launch prob {p:.3f} (GOOD)")
            else:
                st.error(f"{t} → launch prob {p:.3f} (NO)")

    # Plot the ensembled probabilities
    df = pd.DataFrame({"Time": pred_times, "Predicted Prob": avg_probs}).set_index("Time")
    fig, ax = plt.subplots()
    ax.plot(df.index, df["Predicted Prob"], marker="o", linestyle="-")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Ensembled Launch Probability at {st.session_state.selected_site}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Success Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    st.pyplot(fig)





    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
