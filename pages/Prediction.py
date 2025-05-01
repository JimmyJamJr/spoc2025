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
if "selected_models" not in st.session_state:
    st.session_state["selected_models"] = ["DNN.h5"]
if "loaded_models" not in st.session_state:
    st.session_state.loaded_models = None
if "predict_data" not in st.session_state:
    st.session_state.predict_data = None
if "predict_data_processed" not in st.session_state:
    st.session_state.predict_data_processed = None
if "model_message" not in st.session_state:
    st.session_state.model_message = ""
if "datetime_val" not in st.session_state:
    st.session_state.datetime_val = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
if "prediction_range" not in st.session_state:
    st.session_state.prediction_range = 0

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
# print(adversarial_ua_dict)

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
    st.session_state.selected_country = st.selectbox("Select Country", countries, index=default_index, on_change=country_select_callback)

with col2:
    default_index = list(selected_country_sites).index(st.session_state.selected_site)
    st.session_state.selected_site = st.selectbox("Select a launch site", selected_country_sites, index=default_index)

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
if len(st.session_state.selected_models) > 1:
    # st.error("Prediction from multiple models not supported")
    st.info("Using multiple models")

col1, col2 = st.columns(2)
with col1:
    day = st.date_input("Enter Prediction Date (UTC):", st.session_state.date_time.date())
with col2:
    time = st.text_input("Time (HH:MM):", st.session_state.date_time.strftime("%H:%M"))

    # Check if the time passed in is a valid time
    try:
        time = datetime.strptime(time, "%H:%M").time()
        date_time = datetime.combine(day, time).replace(tzinfo=timezone.utc)
        st.session_state.date_time = date_time
        st.session_state.datetime_val = date_time.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        st.session_state.date_time = datetime.combine(day,  datetime.now(timezone.utc).time())
        st.session_state.datetime_val = st.session_state.date_time.strftime("%Y-%m-%d %H:%M:%S")
        st.rerun()

# Check to make sure the prediction time isn't in the past
now_utc = datetime.now(timezone.utc)
delta  = now_utc - st.session_state.date_time
if delta.total_seconds() > 3600:
    st.warning(
        "⚠️ You have selected a prediction time in the past."
    )

# Current time hint
st.write(f"**Current time is:** *{now_utc.strftime('%Y-%m-%d %H:%M')}* (utc)")

# Textbox for prediction range
st.number_input("Enter Prediction Range (hours):", value = st.session_state.prediction_range, min_value = 0, step = 1, key="prediction_range")

# Display text for prediction range
start_datetime = st.session_state.date_time
end_datetime = start_datetime + timedelta(hours=st.session_state.prediction_range + 1, minutes=-1)
# st.write(f"Prediction will go from *{start_datetime.strftime('%Y-%m-%d %H:%M')}* "
#          f"to *{end_datetime.strftime('%Y-%m-%d %H:%M')}*")

st.write(f"Will get hourly predictions between *{start_datetime.strftime('%Y-%m-%d %H:%M')}* "
         f"and *{(start_datetime + timedelta(hours=st.session_state.prediction_range)).strftime('%Y-%m-%d %H:%M')}*")

# Predict button, disabled if no models selected
if st.button("Predict", disabled = not len(st.session_state.selected_models)):
    # Load selected model(s)

    # Store prediction time
    st.session_state.prediction_made_time = datetime.now(timezone.utc)

    with st.status("Getting predictions..."):
        st.write("Loading selected model files...")
        loaded_models = []
        for selected_model in st.session_state.selected_models:
        # selected_model = st.session_state.selected_models[0]
            model_path = os.path.join(models_folder, selected_model)
            try:
                if selected_model.endswith(".keras") or selected_model.endswith(".h5"):
                    # Load Keras model
                    loaded_models.append(load_model(model_path))
                    # st.session_state.loaded_model = load_model(model_path)
                elif selected_model.endswith(".pkl"):
                    # Load scikit-learn model
                    with open(model_path, "rb") as f:
                        loaded_models.append(pickle.load(f))
                        # st.session_state.loaded_model = pickle.load(f)
            except Exception as e:
                st.error(f"Error loading model: {e}")
            st.write(f"Model {selected_model} loaded...")

        st.session_state.loaded_models = loaded_models
        data_list = []
        processed_data_list = []

        st.write("Fetching prediction data...")
        initial_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
        request_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        # Iterate through all the hours starting from the initial prediction time
        for hour_offset in range(int(st.session_state.prediction_range) + 1):
            current_time = initial_time + timedelta(hours=hour_offset)

            st.write(f"Fetching prediction data for {current_time.strftime('%Y-%m-%d %H:%M')}...")

            # Fetch data for each hour
            selected_site = st.session_state.selected_site
            country = st.session_state.selected_country

            if country in friendly_countries:
                lat = friendly_sites_df[friendly_sites_df["Site"] == st.session_state.selected_site][
                    "LAT"].squeeze()
                lon = friendly_sites_df[friendly_sites_df["Site"] == st.session_state.selected_site][
                    "LON"].squeeze()
                station_num = friendly_sites_df[friendly_sites_df["Site"] == st.session_state.selected_site][
                    "station_num"].squeeze()
                predict_data = data_processor.get_prediction_data(
                    current_time, selected_site, station_num, lat, lon, False
                )
            else:
                lat = adversary_sites_df[adversary_sites_df["Site"] == st.session_state.selected_site][
                    "LAT"].squeeze()
                lon = adversary_sites_df[adversary_sites_df["Site"] == st.session_state.selected_site][
                    "LON"].squeeze()
                station_num = adversary_sites_df[adversary_sites_df["Site"] == st.session_state.selected_site][
                    "closest_valid_station_id"].squeeze()
                adversary_csv = adversarial_ua_dict[station_num]
                predict_data = data_processor.get_prediction_data(
                    current_time, selected_site, adversary_csv, lat, lon, False, True
                )

            # Process the prediction data
            predict_data_processed = data_processor.process_prediction_data(predict_data.copy())
            # Add the prediction data for that hour into the list
            processed_data_list.append(predict_data_processed)

            # Add original data df to data_list for printing (add time)
            predict_data.insert(0, "datetime", current_time)
            data_list.append(predict_data)

        st.write(f"Using UA data from: {request_time} (utc)")
        st.session_state.predict_data = pd.concat(data_list, ignore_index=True)
        st.session_state.predict_data_processed = np.vstack(processed_data_list)
        st.write(f"Prediction data processed...")
        st.write(f"Getting model predictions...")

        model_outputs = {}
        for selected_model, loaded_model in zip(st.session_state.selected_models, st.session_state.loaded_models):
            # Decide how to make predictions based on model type
            if selected_model.endswith(".keras") or selected_model.endswith(".h5"):
                # Keras model predicts probability with .predict()
                prediction = loaded_model.predict(
                    st.session_state.predict_data_processed
                )
                probs = [float(prediction[i][0]) for i in range(len(prediction))]
            else:
                # scikit-learn model
                # model = st.session_state.loaded_model
                # If it is a classifier that supports predict_proba:
                if hasattr(loaded_model, "predict_proba"):
                    prediction_proba = loaded_model.predict_proba(st.session_state.predict_data_processed)
                    # Probability of the positive class is usually the second column
                    probs = [float(prediction_proba[i][1]) for i in range(len(prediction_proba))]
                else:
                    # Fallback to predict() - but note this might return classes if it's a classifier
                    # or numeric values if it's a regression. Adjust as needed for your use case.
                    pred = loaded_model.predict(st.session_state.predict_data_processed)
                    probs = [float(pred[i]) for i in range(len(pred))]
            model_outputs[selected_model] = probs

    if country not in friendly_countries:
        st.warning("Using estimated UA conditions for adversarial launch site")

    with st.expander("Predicted probabilities"):
        # initial_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
        initial_time = datetime.strptime(
            st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S"
        ).replace(tzinfo=timezone.utc)

        # read when the prediction was made
        made_time = st.session_state.prediction_made_time

        delta = initial_time - made_time
        if delta.total_seconds() < 0:
            # first prediction is already in the past – clamp to zero
            delta = timedelta(0)

        hours, rem = divmod(delta.total_seconds(), 3600)
        minutes = rem // 60
        st.markdown(
            f"**Time between request and first prediction:** "
            f"{int(hours)}h {int(minutes)}m"
        )

        pred_times = []
        pred_probs = []
        if len(st.session_state.selected_models) == 1:
            probs = model_outputs[st.session_state.selected_models[0]]
            for i, prob in enumerate(probs):
                current_time = (initial_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M")
                pred_times.append(current_time)
                pred_probs.append(prob)

                # st.write(f"{prob:.4f}")
                if prob > 0.5:
                    st.success(f"Launch prob: {prob:.4f}. Model predicts that conditions are good for launch at {current_time}")
                else:
                    st.error(
                        f"Launch prob: {prob:.4f}. Model predicts that conditions are not good for launch at {current_time}")

                # Plot the predicted launch prob over time in a line plot
                df = pd.DataFrame({"Time": pred_times, "Predicted Prob": pred_probs})
                df.set_index("Time", inplace=True)

                # Create figure
                fig, ax = plt.subplots()
                ax.axhline(0.5, linestyle="--")
                ax.plot(pred_times, pred_probs, marker="o", linestyle="-", color="#CFB991")

                plt.xticks(rotation=45, ha="right", fontsize=8)
                # ax.set_title(f"Predicted Launch Probability at {st.session_state.selected_site}")
                ax.set_title(
                    f"Predicted Launch Prob. – {st.session_state.selected_site}, {st.session_state.selected_country}",
                    fontsize=14,
                    pad=20
                )
                request_str = made_time.strftime("%Y-%m-%d %H:%M UTC")
                delay_str = f"{int(hours)}h {int(minutes)}m"
                ax.text(
                    0.5, 1.02,
                    f"Requested at: {request_str}   |   Time til 1st prediction: {delay_str}",
                    transform=ax.transAxes,
                    ha="center", va="bottom",
                    fontsize=9, color="dimgray"
                )
                ax.set_xlabel("Time")
                ax.set_ylabel("Success Probability")
                plt.tight_layout()
                ax.set_ylim(bottom=0, top=1)
        else:

            def highlight_good(row):
                # If the “Average” for this row is > 0.5, paint the whole row light green
                # return ['background-color: lightgreen' if row.Average > 0.5 else '' for _ in row]
                if row.Average >= 0.5:
                    bg_color = "rgba(144, 238, 144, 0.3)"  # lightgreen @ 30% opacity
                else:
                    bg_color = "rgba(255, 99,  71,  0.3)"  # tomato red @ 30% opacity
                return [f"background-color: {bg_color}" for _ in row]

            initial_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            n_hours = int(st.session_state.prediction_range) + 1
            times = [
                (initial_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M")
                for i in range(n_hours)
            ]
            df_probs = pd.DataFrame(
                {name: model_outputs[name] for name in st.session_state.selected_models},
                index=times
            )
            df_probs["Average"] = df_probs.mean(axis=1)
            st.subheader("All model probabilities (and their average)")
            df_styled = df_probs.style.apply(highlight_good, axis=1)
            st.dataframe(df_styled)
            fig, ax = plt.subplots()
            ax.axhline(0.5, linestyle="--")
            for col in df_probs.columns:
                ax.plot(df_probs.index, df_probs[col], marker="o", linestyle="-", label=col)

            # request_str = made_time.strftime("%Y-%m-%d %H:%M UTC")
            # delay_str = f"{int(hours)}h {int(minutes)}m"
            # ax.text(
            #     0.99, 0.99,
            #     f"Request Time: {request_str}\nLead: {delay_str}",
            #     transform=ax.transAxes,
            #     fontsize=8,
            #     # verticalalignment="top",
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7)
            # )

            ax.set_xticklabels(df_probs.index, rotation=45, ha="right", fontsize=8)
            # ax.set_title(f"Predicted Launch Probability at {st.session_state.selected_site}")
            ax.set_title(
                f"Predicted Launch Prob. – {st.session_state.selected_site}, {st.session_state.selected_country}",
                fontsize=14,
                pad=20
            )
            request_str = made_time.strftime("%Y-%m-%d %H:%M UTC")
            delay_str = f"{int(hours)}h {int(minutes)}m"
            ax.text(
                0.5, 1.02,  # just under the main title
                f"Requested at: {request_str}   |   Time til 1st prediction: {delay_str}",
                transform=ax.transAxes,
                ha="center", va="bottom",
                fontsize=9, color="dimgray"
            )
            ax.set_xlabel("Time (UTC)")
            ax.set_ylabel("Probability")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            plt.tight_layout()


    # Display the figure in Streamlit
    st.pyplot(fig)





    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
