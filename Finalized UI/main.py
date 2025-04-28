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
st.title("Mission")
st.write("Use all available data analytics tools and publicly-available weather data to autonomously predict if forecasted weather conditions will satisfy space launch commit criteria for specific locations and times.")
st.write("Use the sidebar to navigate between pages.")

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



