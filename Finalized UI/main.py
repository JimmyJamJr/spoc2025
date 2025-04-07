import streamlit as st

st.set_page_config(page_title="Start", page_icon="📑")

st.title("Launch Predictions Project WIP UI")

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

st.write("Use the sidebar to navigate between pages.")

st.image("Delta2.jpg" width=40)

st.sidebar.success("Start with Location Picker!")

