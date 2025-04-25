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

friendly_sites_df = pd.read_csv("data/friendly_sites.csv")
adversary_sites_df = pd.read_csv("data/adversary_sites.csv")
valid_sites = set(friendly_sites_df["Site"]).union(adversary_sites_df["Site"])

# Initialize session state variables if not already set
upcoming_launches = launch_scraper.scrape()
# st.dataframe(upcoming_launches)

now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
st.markdown(
    f"""
    <span style="
        display: inline-block;
        background-color: #CFB991;
        color: white;
        border-radius: 0.25rem;
        padding: 0.25rem 0.6rem;
        font-weight: bold;
        font-family: monospace;
    ">
    {f"⏰ Current Time (utc): {now_utc}"}
    </span>
    """,
    unsafe_allow_html=True,
)

st.write("Upcoming Launches from *spacelaunchschedule.com*:")

h1, h2, h3, h4, h5, h6, h7, h8 = st.columns([2, 1, 1, 1, 1, 1, 1, 1])
h1.markdown("**Site**")
h2.markdown("**Country**")
h3.markdown("**Mission**")
h4.markdown("**Rocket**")
h5.markdown("**Window Start (UTC)**")
h6.markdown("**Window End (UTC)**")
h7.markdown("**Time Until Window**")

# One line per row, with a button
for idx, row in upcoming_launches.iterrows():
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([2, 1, 1, 1, 1, 1, 1, 1])
    c1.write(row["Location"])
    c2.write(row["Country"])
    c3.write(row["Mission"])
    c4.write(row["Rocket"])
    c5.write(row["Launch Time UTC"].strftime("%Y-%m-%d %H:%M"))
    c6.write(row["Window End UTC"].strftime("%Y-%m-%d %H:%M"))

    launch_dt = pd.to_datetime(row["Launch Time UTC"], utc=True)
    now_dt = datetime.now(timezone.utc)
    delta = launch_dt - now_dt

    if delta.total_seconds() >= 0:
        days = delta.days
        hours, rem = divmod(delta.seconds, 3600)
        minutes, _ = divmod(rem, 60)
        time_to_launch = f"{days}d {hours}h {minutes}m"
    else:
        time_to_launch = "Launched"
    c7.write(time_to_launch)

    # Check if the launch site is in our list
    site = row["Location"]
    is_valid = site in valid_sites

    if c8.button("Predict", key=f"predict_{idx}", disabled=not is_valid or delta.total_seconds() < 0):
        st.session_state.selected_country = row["Country"]
        st.session_state.selected_site = row["Location"]
        st.session_state.date_time = row["Launch Time UTC"]

        launch_dt = pd.to_datetime(row["Launch Time UTC"], utc=True)
        end_dt = pd.to_datetime(row["Window End UTC"], utc=True)
        hours_diff = (end_dt - launch_dt) / pd.Timedelta(hours=1)
        print("hours diff: ", math.ceil(hours_diff))
        st.session_state.prediction_range = math.ceil(hours_diff)

        st.toast('Launch site and prediction time has been set. Go to the launch tab to make a prediction.', icon="🚀")





    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
