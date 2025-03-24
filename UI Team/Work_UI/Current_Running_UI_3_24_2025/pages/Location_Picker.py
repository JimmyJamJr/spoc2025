'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import os  # Make sure to import os


# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Step 1: Check if a page switch was requested and switch
if "current_page" in st.session_state:
    target_page = st.session_state["current_page"]
    st.switch_page(target_page)  # Ensures correct path (no "pages/" prefix needed)

# Set page layout
st.set_page_config(page_title="Launch Sites", layout="wide")

# Define local image folder path
image_folder = r"C:\Users\wjhoo\OneDrive\school\college\Data Mines\For github\UI infomation\assets"

# Define country names, images, and button labels
countries = ["USA", "China", "Russia"]
image_files = ["USA_Flag.jpg", "China_Flag.jpg", "Russia_Flag.jpg"]
button_labels = ["USA_Launch_Site", "China_Launch_Site", "Russia_Launch_Site"]

# **Ensure correct page filenames**
page_mapping = {
    "USA": "USA_Launch_Sites",
    "China": "China_Launch_Sites",
    "Russia": "Russia_Launch_Sites",
}

# Generate full image paths
image_paths = [os.path.join(image_folder, img) for img in image_files]

# Create three centered columns
col1, col2, col3 = st.columns(3)

# ✅ Buttons for navigation under each column
with col1:
    st.header("USA")
    st.image(image_paths[0], use_container_width=True)
    if st.button("Go to USA Launch Site"):
        st.switch_page("pages/USA_Launch_Sites.py")  #Correct relative path

with col2:
    st.header("China")
    st.image(image_paths[1], use_container_width=True)
    if st.button("Go to China Launch Site"):
        st.switch_page("pages/China_Launch_Sites.py")  #Correct relative path

with col3:
    st.header("Russia")
    st.image(image_paths[2], use_container_width=True)
    if st.button("Go to Russia Launch Site"):
        st.switch_page("pages/Russia_Launch_Sites.py")  #Correct relative path


            
# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Background color
# Use st.html to inject CSS (works in latest Streamlit)
st.html("""
    <style>
    .stApp {
        background-color: lightblue; /* Change background color */
    }
    </style>
""")


# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
