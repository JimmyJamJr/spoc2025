import streamlit as st

st.set_page_config(page_title="Start", page_icon="📑")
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

st.title("🚀 Rocket Launch Weather Predictor")

st.header("Overview", divider="gray")
st.write("The Rocket Launch Weather Predictor is a Streamlit-based web application that provides weather forecasts for various rocket launch sites worldwide. "
         "Users can select a country (USA, Russia, China, or Iran), choose a launch site, and receive detailed weather predictions for a specified launch date and lead time. "
         "The app integrates Open-Meteo API for fetching historical weather forecasts and displays launch sites interactively on a Folium-powered map. Using these detailed weather predictions, "
         "the site will determine the probability of a projectile launching from that specified location using a predictive model.")

st.header("Prediction Instruction", divider="gray")
st.subheader("Get Predictions For a Site at a Time")
st.markdown(
    """
    1. Go to the *Launch Sites* tab
    2. Select a country 
    """
)

st.subheader("Get Predictions For an Upcoming Launch")
st.markdown(
    """
    1.
    2.
    """
)

st.image("Delta2.jpg", width=40)



