# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import pickle
import sklearn
import math

from keras.models import load_model
from datetime import datetime, timezone, timedelta

from utils import launch_scraper

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Upcoming Launches", page_icon="🗺", layout="wide")
st.title("Upcoming Launches")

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
upcoming_launches = launch_scraper.scrape()

st.write("Upcoming Launches from *spacelaunchschedule.com*:")
# st.dataframe(upcoming_launches)

h1, h2, h3, h4, h5, h6, h7 = st.columns([2, 1, 1, 1, 1, 1, 1])
h1.markdown("**Site**")
h2.markdown("**Country**")
h3.markdown("**Mission**")
h4.markdown("**Rocket**")
h5.markdown("**Launch Time (UTC)**")
h6.markdown("**Window End (UTC)**")

# One line per row, with a button
for idx, row in upcoming_launches.iterrows():
    c1, c2, c3, c4, c5, c6, c7 = st.columns([2, 1, 1, 1, 1, 1, 1])
    c1.write(row["Location"])
    c2.write(row["Country"])
    c3.write(row["Mission"])
    c4.write(row["Rocket"])
    c5.write(row["Launch Time UTC"])
    c6.write(row["Window End UTC"])
    if c7.button("Predict", key=f"predict_{idx}"):
        st.session_state.selected_country = row["Country"]
        st.session_state.selected_site = row["Location"]
        st.session_state.date_time = row["Launch Time UTC"]

        launch_dt = pd.to_datetime(row["Launch Time UTC"], utc=True)
        end_dt = pd.to_datetime(row["Window End UTC"], utc=True)
        hours_diff = (end_dt - launch_dt) / pd.Timedelta(hours=1)
        print("hours diff: ", math.ceil(hours_diff))
        st.session_state.prediction_range = math.ceil(hours_diff)

        st.toast('Launch site and prediction time has been set.', icon='😍')





    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
