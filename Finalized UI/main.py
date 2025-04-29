import streamlit as st
from PIL import Image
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
st.write(
    "The Rocket Launch Weather Predictor is a Streamlit-based web application that provides weather forecasts for various rocket launch sites worldwide. "
    "Users can select a country (USA, Russia, China, or Iran), choose a launch site, and receive detailed weather predictions for a specified launch date and lead time. "
    "The app integrates Open-Meteo API for fetching historical weather forecasts and displays launch sites interactively on a Folium-powered map. Using these detailed weather predictions, "
    "the site will determine the probability of a projectile launching from that specified location using a predictive model.")

st.header("Mission", divider="gray")
st.write("Use all available data analytics tools and publicly-available weather data to autonomously predict if forecasted weather conditions will satisfy space launch commit criteria for specific locations and times.")

st.header("Prediction Instructions", divider="gray")
st.subheader("Get Predictions For a Site at a Time")
st.markdown(
    """
    1. Go to the *Launch Sites* tab
    2. Select a country 
    3. Click on a marker on the map to select a launch site
    4. Go to the *Prediction* tab
    6. Enter the models, prediction time, and prediction range
    7. Click predict
    """
)

st.subheader("Get Predictions For an Upcoming Launch")
st.markdown(
    """
    1. Go to the *Upcoming Launch* tab
    2. Click the *Predict* button (greyed out button means launch has passed or the launch site is not in our list)
    3. Go to the *Prediction* tab
    4. Enter the models, prediction time, and prediction range
    5. Click predict
    """
)

st.subheader("Disclaimer", divider="gray")
st.markdown(
    """
    (2) Acknowledgment of Government support will appear in any publication of any material based on or developed under this Agreement, using the following acknowledgement terms:
    “Effort sponsored by the U.S. Government under the Tradewind Online Platform Project Agreement. The U.S. Government is authorized to reproduce and distribute reprints for Governmental purposes notwithstanding any copyright notation thereon.”
    \n(3) Every publication of material based on or developed under this Agreement must contain the following disclaimer:
    
    “The views and conclusions contained herein are those of the authors and should not be interpreted as necessarily representing the official policies or endorsements, either expressed or implied, of the U.S. Government.”
    """
)


def normalize_image(path: str, size: tuple[int,int] = (40, 40), bg_color=(255,255,255,0)):
    """
    Load an image, resize it (up or down) so it fits within `size` preserving aspect ratio,
    then paste it onto a new `size` canvas (centering it), padding with bg_color.
    """
    img = Image.open(path)

    # pick high-quality resampling filter
    if hasattr(Image, "Resampling"):
        resample = Image.Resampling.LANCZOS
    else:
        resample = Image.LANCZOS

    # compute scale ratio (this will be >1 if the image is smaller than target)
    ow, oh = img.size
    ratio = min(size[0] / ow, size[1] / oh)
    nw, nh = int(ow * ratio), int(oh * ratio)

    # resize (up or down)
    img = img.resize((nw, nh), resample=resample)

    # create canvas and paste centered
    mode = "RGBA" if img.mode == "RGBA" else "RGB"
    canvas = Image.new(mode, size, bg_color)
    x = (size[0] - nw) // 2
    y = (size[1] - nh) // 2
    canvas.paste(img, (x, y), img if img.mode == "RGBA" else None)
    return canvas

# then in your Streamlit app:
cols = st.columns(5)
paths = [
    "Delta2.jpg",
    "Purdue-University-logo.png",
    "CO_msud-1.png",
    "uccslogo.jpg",
    "colorado-mesa-university-vector-logo.png"
]

for col, p in zip(cols, paths):
    norm = normalize_image(p, size=(180, 180))
    col.image(norm)  # now every logo is exactly 40×40



