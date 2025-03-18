import streamlit as st

st.set_page_config(page_title="My Multi-Page Streamlit App", page_icon="📑")

st.title("Welcome to My Streamlit App!")
st.write("Use the sidebar to navigate between pages.")

st.sidebar.success("Select a page above 👆")
