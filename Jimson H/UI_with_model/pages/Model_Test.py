'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import datetime
import random
import io

import tensorflow as tf
from keras.models import load_model
import os
# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Model Test", page_icon="🗺", layout="centered")
st.title("Model Test")

# Find all model files
models_folder = "./models"
model_files = [f for f in os.listdir(models_folder) if f.endswith(".keras") or f.endswith(".h5")]

if not model_files:
    st.warning("No model files found in the models folder.")
else:
    # Create a dropdown menu for selecting a model
    selected_model = st.selectbox("Select a model", model_files)

    # Button to load the selected model
    if st.button("Load selected model"):
        model_path = os.path.join(models_folder, selected_model)
        try:
            loaded_model = load_model(model_path)
            st.success(f"Model Loaded: {selected_model}")

            # Capture the model summary in a string
            stream = io.StringIO()
            loaded_model.summary(print_fn=lambda x: stream.write(x + "\n"))
            model_summary = stream.getvalue()

            # Display the model summary in a text area
            st.text_area("Model Summary", model_summary, height=400)
        except Exception as e:
            st.error(f"Error loading model: {e}")




    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
