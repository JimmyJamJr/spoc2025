# Put import statements below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import pickle
import sklearn
from tensorflow.keras.models import load_model
import streamlit as st
import tempfile
import pandas as pd
import plotly.express as px

# Put import statements above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put function definitions below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

# Put function definitions above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# Put main execution below this line. vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb
import lightgbm as lgb
from tensorflow.keras.models import load_model

st.set_page_config(layout="wide")
st.title("Model Explorer")

# ─── Model‐loading helpers ───────────────────────────────────────────

@st.cache_resource
def load_xgb(path):
    return joblib.load(path)

@st.cache_resource
def load_lgb(path):
    return joblib.load(path)

@st.cache_resource
def load_dnn(path):
    m = load_model(path, compile=False)
    return m.export_model() if hasattr(m, "export_model") else m

# ─── Paths ────────────────────────────────────────────────────────────

XGB_PATH = "models/xgboost_smote_gridsearch.pkl"
LGB_PATH = "models/lgbm_smote_gridsearch.pkl"
DNN_PATH = "models/dnn_autokeras_1.h5"

# ─── Create the tabs ─────────────────────────────────────────────────

tab_xgb, tab_lgb, tab_dnn = st.tabs(["XGBoost", "LightGBM", "DNN with auto tuning"])

# ─── Features ─────────────────────────────────────────────────
FEATURE_ORDER = [
    'temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
    'precipitation', 'snowfall', 'snow_depth',
    'pressure_msl', 'surface_pressure',
    'cloud_cover', 'cloud_cover_low', 'cloud_cover_mid', 'cloud_cover_high',
    'wind_speed_10m', 'wind_speed_100m', 'wind_gusts_10m',
    'TEMP_AIR_0K_to_10K', 'TEMP_AIR_10K_to_20K', 'TEMP_AIR_20K_to_35K',
    'MAX_WIND_SPD', 'MAX_WIND_SHEAR',
    'wind_direction_10m_sin', 'wind_direction_10m_cos',
    'wind_direction_100m_sin', 'wind_direction_100m_cos',
    'WIND_DIR_0K_to_10K_sin', 'WIND_DIR_0K_to_10K_cos',
    'WIND_DIR_10K_to_20K_sin', 'WIND_DIR_10K_to_20K_cos',
    'WIND_DIR_20K_to_35K_sin', 'WIND_DIR_20K_to_35K_cos',
    'weather_code_0.0', 'weather_code_1.0', 'weather_code_2.0',
    'weather_code_3.0', 'weather_code_51.0', 'weather_code_53.0',
    'weather_code_55.0', 'weather_code_61.0', 'weather_code_63.0',
    'weather_code_65.0'
]


# ─── Tab 1: XGBoost ──────────────────────────────────────────────────
with tab_xgb:
    st.header("XGBoost Classifier")
    xgb_model: xgb.XGBClassifier = load_xgb(XGB_PATH)

    st.text("XGBoost or extreme gradient boost is a machine learning library that uses gradient boosted decision trees to solve classification problems.  This library uses a decision tree ensemble learning algorithm for classification.  GBDTs (gradiant boost decision trees) iteratively train an ensemble of shallow decision trees, with each iteration using the error residuals of the previous model to fit the next model. The final prediction is a weighted sum of all of the tree predictions.  XGBoost had lower accuracy, especially on the no_launch data but was more adaptable to noise.")

    st.subheader("Model Parameters")
    params_df = (
        pd.DataFrame.from_dict(xgb_model.get_params(), orient="index", columns=["Value"])
        .dropna(subset=["Value"])
        .loc[lambda df: df["Value"].astype(str).str.strip().ne("")]
    )
    st.table(params_df)

    st.subheader("Feature Importance")
    booster = xgb_model.get_booster()
    # inject your names so get_score() uses them:
    booster.feature_names = FEATURE_ORDER

    imp_dict = booster.get_score(importance_type="weight")
    imp_series = pd.Series(imp_dict).reindex(FEATURE_ORDER, fill_value=0)
    fi_df = imp_series.rename_axis("Feature").reset_index(name="Importance")
    fig = px.bar(fi_df, x="Feature", y="Importance")

    # 2. Lock axes so user can’t pan/zoom
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)

    # 3. Render it without toolbar or scroll‑zoom
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,  # hides the little toolbar
            "scrollZoom": False  # disables mouse‐wheel zoom
        }
    )

# ─── Tab 2: LightGBM ─────────────────────────────────────────────────
with tab_lgb:
    st.header("LightGBM Classifier")
    lgb_model: lgb.LGBMClassifier = load_lgb(LGB_PATH)

    # ─── Description ──────────────────────────────────────────────
    st.text(
        "LightGBM (Light Gradient Boosting Machine) is a fast, "
        "distributed, high‑performance gradient boosting framework "
        "based on decision tree algorithms. It uses histogram‑based "
        "methods to speed up training and reduce memory usage. Unlike "
        "XGBoost, LightGBM grows trees leaf‑wise (best-first), which "
        "can achieve lower loss but may overfit on small datasets. "
        "On your data, LightGBM achieved higher overall accuracy and "
        "handled class imbalance more gracefully with its built‑in "
        "categorical handling and efficient sampling techniques."
    )

    # ─── Model Parameters ────────────────────────────────────────
    st.subheader("Model Parameters")
    lgb_params_df = (
        pd.DataFrame.from_dict(lgb_model.get_params(), orient="index", columns=["Value"])
          .dropna(subset=["Value"])                                     # drop NaNs
          .loc[lambda df: df["Value"].astype(str).str.strip().ne("")]   # drop empty strings
    )
    st.table(lgb_params_df)

    # ─── Feature Importance ───────────────────────────────────────
    st.subheader("Feature Importance")
    booster = lgb_model.booster_
    # inject your names so feature_importance() lines up with FEATURE_ORDER
    booster.feature_name = FEATURE_ORDER

    # now feature_importance() returns an array in the same order as FEATURE_ORDER
    imp_array = booster.feature_importance()
    imp_series = pd.Series(imp_array, index=FEATURE_ORDER)
    fi_df2 = imp_series.rename_axis("Feature").reset_index(name="Importance")

    fig2 = px.bar(fi_df2, x="Feature", y="Importance")
    fig2.update_xaxes(fixedrange=True)
    fig2.update_yaxes(fixedrange=True)

    st.plotly_chart(
        fig2,
        use_container_width=True,
        config={
            "displayModeBar": False,  # hide toolbar
            "scrollZoom": False       # disable scroll‑zoom
        }
    )


# ─── Tab 3: AutoKeras DNN ────────────────────────────────────────────
with tab_dnn:
    st.header("AutoKeras‑tuned DNN")
    dnn = load_dnn(DNN_PATH)

    # ─── Description ──────────────────────────────────────────────
    st.text("A DNN consists of multiple layers, including an input layer, hidden layers, and finally an output layer.  The input layer receives raw data, which is then processed through multiple hidden layers where neurons apply weights, biases, and activation functions to extract and refine patterns. Each hidden layer learns progressively more abstract features, enabling the network to recognize complex relationships in the data. Finally, the output layer produces a prediction or classification based on the learned features.  In our case the last layer will produce either a go or no go launch.  DNN had the highest accuracy but is more susceptible to noise.")

    # layer table
    st.subheader("Layers")
    rows = []
    for idx, layer in enumerate(dnn.layers):
        outputs = layer.output
        if isinstance(outputs, (list, tuple)):
            out_shape = [tuple(o.shape) for o in outputs]
        else:
            out_shape = tuple(outputs.shape)
        rows.append({
            "Index": idx,
            "Name": layer.name,
            "Type": layer.__class__.__name__,
            "Output Shape": out_shape,
            "Params": layer.count_params(),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)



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
    
# Put main execution above this line. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
