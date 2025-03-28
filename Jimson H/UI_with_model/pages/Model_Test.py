'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import numpy as np
import io
import os

from keras.models import load_model
from datetime import datetime, timezone

from utils import data_processor
from utils.data_processor import angle_transform

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Model Test", page_icon="🗺", layout="centered")
st.title("Model Test")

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

# Find all model files
models_folder = "./models"
model_files = [f for f in os.listdir(models_folder) if f.endswith(".keras") or f.endswith(".h5") or f.endswith(".pkl")]

if not model_files:
    st.warning("No model files found in the models folder.")
else:
    # Create a dropdown menu for selecting a model
    selected_model = st.selectbox("Select a model", model_files)

    # Button to load the selected model
    if st.button("Load selected model"):
        model_path = os.path.join(models_folder, selected_model)
        try:
            st.session_state.loaded_model = load_model(model_path)
            st.session_state.model_message = f"Model Loaded: {selected_model}"

            # Capture the model summary in a string
            # stream = io.StringIO()
            # st.session_state.loaded_model.summary(print_fn=lambda x: stream.write(x + "\n"))
            # model_summary = stream.getvalue()
            # Optionally display the model summary
            # st.text_area("Model Summary", model_summary, height=400)
        except Exception as e:
            st.error(f"Error loading model: {e}")

    # Display the model loaded message if it exists
    if st.session_state.model_message:
        st.success(st.session_state.model_message)

        st.subheader("Enter Time and Location for Prediction")
        st.session_state.datetime_val = st.text_input("Prediction Time (utc):", value=st.session_state.datetime_val)

        # Check if the time passed in is a valid datetime
        try:
            datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            st.session_state.datetime_val = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            st.rerun()

        selected_location = st.selectbox("Select a location", ["KVBG", "KXMR"])

        get_data_pressed = st.button("Get Data")
        data_placeholder = st.empty()

        # Button to trigger data retrieval or processing
        if get_data_pressed:
            data_placeholder.text("Fetching prediction data...")
            prediction_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
            st.session_state.predict_data = data_processor.get_prediction_data(prediction_time, data_processor.LaunchSite[selected_location])

        # Display prediction data if it exists
        if st.session_state.predict_data is not None:
            with st.container():
                data_placeholder.text("Prediction data:")
                st.dataframe(st.session_state.predict_data)
                st.session_state.predict_data_processed = data_processor.process_prediction_data(st.session_state.predict_data.copy())

            if st.button("Predict"):
                if st.session_state.loaded_model is None:
                    st.error("No model loaded. Please load a model first.")
                elif st.session_state.predict_data is None:
                    st.error("No prediction data. Please get data first.")
                else:
                    prediction = st.session_state.loaded_model.predict(st.session_state.predict_data_processed)
                    st.write("Predicted probability: " + str(prediction[0][0]))
                    if prediction[0][0] > 0.5:
                        st.success("Model predicts that conditions are good for launch")
                    else:
                        st.error("Model predicts that conditions are not good for launch")


            if st.button("Reset"):
                st.session_state.clear()
                st.rerun()


    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
