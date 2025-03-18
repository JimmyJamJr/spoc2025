'''
# Name: Wyatt Houchin
# Date: 12/8/2024
# Project: Streamlit UI with folium for Data Mines of the Rockies;

           Code for UI for Streamlit.
'''

# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import pandas as pd
import numpy as np
# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
df = pd.DataFrame({
  'first column': [1, 2, 3, 4],
  'second column': [10, 20, 30, 40]
})

X = st.text_input("Favourite Guy")

is_click = st.button("Click Me")

W = st.slider('W')  #

sentiment_mapping = ["one", "two", "three", "four", "five"]
selected = st.feedback("stars")

data = pd.read_csv(r"C:\Users\wjhoo\OneDrive\school\college\Data Mines\For github\UI infomation\data\ER_After_2016.csv")

chart_data = pd.DataFrame(np.random.rand(20, 3),columns=["a", "b", "c"])


                          

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
st.title("Page 1 - Overview")
st.write("This is the first additional page.")

df

st.write("Hello Worlds")

st.write(f"Your Favourite Guy is: {X}")

st.write("## This is a H2 Title!")

st.write(W, 'squared is', 2 * 2)

if selected is not None:
    st.markdown(f"You selected {sentiment_mapping[selected]} star(s).")

st.write(data)

st.bar_chart(chart_data)
st.line_chart(chart_data)
    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
