# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import pickle
import sklearn

from keras.models import load_model
from datetime import datetime, timezone, timedelta

from utils import data_processor
from utils.data_processor import angle_transform

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# Set Streamlit page configuration
st.set_page_config(page_title="Prediction", page_icon="🗺", layout="centered")
st.title("Prediction")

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
if "loaded_model" not in st.session_state:
    st.session_state.loaded_model = None
if "predict_data" not in st.session_state:
    st.session_state.predict_data = None
if "predict_data_processed" not in st.session_state:
    st.session_state.predict_data_processed = None
if "model_message" not in st.session_state:
    st.session_state.model_message = ""
if "datetime_val" not in st.session_state:
    st.session_state.datetime_val = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
if "prediction_range" not in st.session_state:
    st.session_state.prediction_range = None

# Find all model files
models_folder = st.session_state.model_dir if "model_dir" in st.session_state else "./models"
model_files = [f for f in os.listdir(models_folder) if f.endswith(".keras") or f.endswith(".h5") or f.endswith(".pkl")]

if not model_files:
    st.warning("No model files found in the models folder.")
else:
    selected_location = st.selectbox("Select a launch site", ["KVBG", "KXMR"])

    # # Button to load the selected model
    # if st.button("Load selected model"):
    #     model_path = os.path.join(models_folder, selected_model)
    #     try:
    #         if selected_model.endswith(".keras") or selected_model.endswith(".h5"):
    #             # Load Keras model
    #             st.session_state.loaded_model = load_model(model_path)
    #         elif selected_model.endswith(".pkl"):
    #             # Load scikit-learn model
    #             with open(model_path, "rb") as f:
    #                 st.session_state.loaded_model = pickle.load(f)
    #
    #         st.session_state.model_message = f"Model Loaded: {selected_model}"
    #
    #         # Optionally display a Keras model summary if it's a Keras file
    #         # if selected_model.endswith(".keras") or selected_model.endswith(".h5"):
    #         #     stream = io.StringIO()
    #         #     st.session_state.loaded_model.summary(print_fn=lambda x: stream.write(x + "\n"))
    #         #     model_summary = stream.getvalue()
    #         #     st.text_area("Model Summary", model_summary, height=400)
    #
    #     except Exception as e:
    #         st.error(f"Error loading model: {e}")
    #
    # # Display the model loaded message if it exists
    # if st.session_state.model_message:
    #     st.success(st.session_state.model_message)
    #
    #     st.subheader("Enter Time and Location for Prediction")
    #     st.session_state.datetime_val = st.text_input("Prediction Time (utc):", value=st.session_state.datetime_val)
    #
    #     # Check if the time passed in is a valid datetime
    #     try:
    #         datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
    #     except ValueError:
    #         st.session_state.datetime_val = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    #         st.rerun()
    #
    #     selected_location = st.selectbox("Select a location", ["KVBG", "KXMR"])
    #
    #     st.session_state.prediction_range = st.text_input("Enter Prediction Range:", value=1)
    #     get_data_pressed = st.button("Get Data")
    #     data_placeholder = st.empty()
    #
    #     # Button to trigger data retrieval or processing
    #     if get_data_pressed:
    #         data_list = []
    #         processed_data_list = []
    #
    #         data_placeholder.text("Fetching prediction data...")
    #         initial_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
    #         request_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    #
    #         # Iterate through all the hours starting from the initial prediction time
    #         for hour_offset in range(int(st.session_state.prediction_range)):
    #             current_time = initial_time + timedelta(hours = hour_offset)
    #
    #             data_placeholder.text(f"Fetching prediction data for hour {hour_offset}...")
    #
    #             # Fetch data for each hour
    #             predict_data = data_processor.get_prediction_data(
    #                 current_time, data_processor.LaunchSite[selected_location]
    #             )
    #
    #             # Process the prediction data
    #             predict_data_processed = data_processor.process_prediction_data(predict_data.copy())
    #             # Add the prediction data for that hour into the list
    #             processed_data_list.append(predict_data_processed)
    #
    #             # Add original data df to data_list for printing (add time)
    #             predict_data.insert(0, "datetime", current_time)
    #             data_list.append(predict_data)
    #
    #         st.write(f"Using UA data from: {request_time} (utc)")
    #         st.session_state.predict_data = pd.concat(data_list, ignore_index=True)
    #         st.session_state.predict_data_processed = np.vstack(processed_data_list)
    #
    #     # Display prediction data if it exists
    #     if st.session_state.predict_data is not None:
    #         with st.container():
    #             data_placeholder.text("Prediction data:")
    #             st.dataframe(st.session_state.predict_data)
    #             st.session_state.predict_data_processed = data_processor.process_prediction_data(st.session_state.predict_data.copy())
    #
    #         if st.button("Predict"):
    #             if st.session_state.loaded_model is None:
    #                 st.error("No model loaded. Please load a model first.")
    #             elif st.session_state.predict_data is None:
    #                 st.error("No prediction data. Please get data first.")
    #             else:
    #                 # Decide how to make predictions based on model type
    #                 if selected_model.endswith(".keras") or selected_model.endswith(".h5"):
    #                     # Keras model predicts probability with .predict()
    #                     prediction = st.session_state.loaded_model.predict(
    #                         st.session_state.predict_data_processed
    #                     )
    #                     probs = [float(prediction[i][0]) for i in range(len(prediction))]
    #                 else:
    #                     # scikit-learn model
    #                     model = st.session_state.loaded_model
    #                     # If it is a classifier that supports predict_proba:
    #                     if hasattr(model, "predict_proba"):
    #                         prediction_proba = model.predict_proba(st.session_state.predict_data_processed)
    #                         # Probability of the positive class is usually the second column
    #                         probs = [float(prediction_proba[i][1]) for i in range(len(prediction_proba))]
    #                     else:
    #                         # Fallback to predict() - but note this might return classes if it's a classifier
    #                         # or numeric values if it's a regression. Adjust as needed for your use case.
    #                         pred = model.predict(st.session_state.predict_data_processed)
    #                         probs = [float(pred[i]) for i in range(len(pred))]
    #
    #
    #                 st.write("Predicted probabilities:")
    #                 initial_time = datetime.strptime(st.session_state.datetime_val, "%Y-%m-%d %H:%M:%S")
    #                 pred_times = []
    #                 pred_probs = []
    #                 for i, prob in enumerate(probs):
    #                     current_time = (initial_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
    #                     pred_times.append(current_time)
    #                     pred_probs.append(prob)
    #
    #                     # st.write(f"{prob:.4f}")
    #                     if prob > 0.5:
    #                         st.success(f"Launch prob: {prob:.4f}. Model predicts that conditions are good for launch at {current_time}")
    #                     else:
    #                         st.error(f"Launch prob: {prob:.4f}. Model predicts that conditions are not good for launch at {current_time}")
    #
    #                 # Plot the predicted launch prob over time in a line plot
    #                 df = pd.DataFrame({"Time": pred_times, "Predicted Prob": pred_probs})
    #                 df.set_index("Time", inplace=True)
    #
    #                 # Create figure
    #                 fig, ax = plt.subplots()
    #                 ax.plot(pred_times, pred_probs, marker="o", linestyle="-", color="#CFB991")
    #                 plt.xticks(rotation=45, ha="right", fontsize=8)
    #                 ax.set_title(f"Predicted Launch Probability at {selected_location}")
    #                 ax.set_xlabel("Time")
    #                 ax.set_ylabel("Probability")
    #                 plt.tight_layout()
    #                 ax.set_ylim(bottom=0, top=1)
    #
    #                 # Display the figure in Streamlit
    #                 st.pyplot(fig)
    #
    #                 st.button("Preemptive Nuclear Strike", disabled=True)
    #
    #         if st.button("Reset"):
    #             st.session_state.clear()
    #             st.rerun()


    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
