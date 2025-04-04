'''
# Name: Wyatt Houchin
# Date: #/#/##
# Project: Streamlit UI with folium for Data Mines of the Rockies templat:

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import folium
from streamlit_folium import folium_static

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv


# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="All Launch Sites", layout="centered")

st.title("All Launch Sites")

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

sites = [
    # USA
    {"name": "Cape Canaveral Launch Site", "lat": 28.396837, "lon": -80.605659, "code": "KXMR"},
    {"name": "Vandenberg Launch Site", "lat": 34.7483, "lon": -120.5182, "code": "KVBG"},
    # Russia
    {"name": "Vologda-20 Missile Base",         "lat": 59.222340,   "lon": 39.882431},
    {"name": "Plesetsk Cosmodrome",             "lat": 62.9279,     "lon": 40.5748},
    {"name": "Gorodomlya Island",               "lat": 57.2022,     "lon": 33.0658},
    {
        "name": "Svobodny Cosmodrome",
        # 51° 42' N => 51 + 42/60 = 51.7000
        # 128° 00' E => 128.0000
        "lat": 51.7000,
        "lon": 128.0000
    },
    {
        "name": "Kapustin Yar",
        # 48°23'60.00" N => 48° 24' N => 48 + 24/60 = 48.4000
        # 46°19'48.00" E => 46 + 19/60 + 48/3600 = ~46.3300
        "lat": 48.4000,
        "lon": 46.3300
    },
    {
        "name": "Vostochny Cosmodrome Site 1A",
        # 51°52′10″N => 51 + 52/60 + 10/3600 ≈ 51.8694
        # 128°21′26″E => 128 + 21/60 + 26/3600 ≈ 128.3572
        "lat": 51.8694,
        "lon": 128.3572
    },
    {
        "name": "Vostochny Cosmodrome Site 1S",
        # 51°52′58″N => 51 + 52/60 + 58/3600 ≈ 51.8828
        # 128°19′58″E => 128 + 19/60 + 58/3600 ≈ 128.3328
        "lat": 51.8828,
        "lon": 128.3328
    },

    # China
    {"name": "Xichang Satellite Launch Center",  "lat": 28.24576155, "lon": 102.027937998443},
    {
        "name": "Jiuquan Satellite Launch Center",
        # 40°57'16.79" N => 40 + 57/60 + 16.79/3600 ≈ 40.9547
        # 100°17'18.00" E => 100 + 17/60 + 18/3600 ≈ 100.2883
        "lat": 40.9547,
        "lon": 100.2883
    },
    {"name": "Taiyuan Satellite Launch Center",  "lat": 38.8486,     "lon": 111.6080},
    {
        "name": "Hainan Island Launch Site",
        # 19°36′52.17″N => 19 + 36/60 + 52.17/3600 ≈ 19.6145
        # 110°57′4.08″E => 110 + 57/60 + 4.08/3600 ≈ 110.9511
        "lat": 19.6145,
        "lon": 110.9511
    },
    {"name": "Jilantai Missile Test Range",      "lat": 39.76470,    "lon": 105.53952},

    # Iran
    {
        "name": "Imam Khomeini Space Center",
        # 35°41'5.05" N => 35 + 41/60 + 5.05/3600 ≈ 35.6847
        # 51°25'6.47" E => 51 + 25/60 + 6.47/3600 ≈ 51.4185
        "lat": 35.6847,
        "lon": 51.4185
    },
    {"name": "Qom Space Center",                 "lat": 34.6416,     "lon": 50.8746},
    {
        "name": "Semnan Launch Pad",
        # 35°14'16.8"N => 35 + 14/60 + 16.8/3600 ≈ 35.2379999999
        # 53°57'02.8"E => 53 + 57/60 + 2.8/3600 ≈ 53.9508
        "lat": 35.2380,
        "lon": 53.9508
    },
    {
        "name": "Mahdasht Space Center",
        # Lat given last: 35°45'47.34" N => 35 + 45/60 + 47.34/3600 ≈ 35.7632
        # Lon given first: 50°47'8.58"E => 50 + 47/60 + 8.58/3600 ≈ 50.7857
        "lat": 35.7632,
        "lon": 50.7857
    },
    {"name": "Kenesht Canyon Missile Site",      "lat": 34.72,       "lon": 46.30},
    {"name": "Khorramabad Underground Base",     "lat": 33.4646833,  "lon": 48.3389644},

    # Note: The user-provided coordinates for “Kenesht Canyon Underground Base North”
    # appeared reversed (46.67053400 N, 34.45762330 E).
    # Since it is near Kermanshah (~34.x N, 46.x E), we flip them to lat=34.4576233, lon=46.670534.
    {
        "name": "Kenesht Canyon Underground Base North",
        "lat": 34.4576233,
        "lon": 46.670534
    },
    {"name": "Panj Pelleh Underground Missile Base", "lat": None, "lon": None},
]



# Create a folium map
m = folium.Map(location=[0, 0], zoom_start=1)

# Add markers to the map
for site in sites:
    if site["lat"] is None or site["lon"] is None:
        continue

    folium.Marker(
        location=[site["lat"], site["lon"]],
        popup=f"{site['name']}" if "code" not in site else f"{site['name']}\n{site['code']}",
        icon=folium.Icon(color="red")
    ).add_to(m)

# Display the map
folium_static(m)

# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
