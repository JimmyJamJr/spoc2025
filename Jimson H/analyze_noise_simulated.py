import argparse
import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from utils import data_processor

forecast_error_std = {
    'temperature_2m': [0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    'relative_humidity_2m': [5, 7, 8, 10, 12, 15, 18, 22, 25, 28, 30],
    'dew_point_2m': [0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    'precipitation': [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0, 12.0, 15.0],
    'snowfall': [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0, 12.0, 15.0],
    'snow_depth': [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.28, 0.30, 0.30],
    'pressure_msl': [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    'surface_pressure': [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    'cloud_cover': [10, 12, 15, 18, 20, 25, 30, 323, 35, 38, 40],
    'cloud_cover_low': [10, 12, 15, 18, 20, 25, 30, 33, 35, 38, 40],
    'cloud_cover_mid': [10, 12, 15, 18, 20, 25, 30, 33, 35, 38, 40],
    'cloud_cover_high': [10, 12, 15, 18, 20, 25, 30, 33, 35, 38, 40],
    'wind_speed_10m': [1.8, 2.9, 3.6, 4.3, 5.4, 7.2, 9.0, 10.8, 11.9, 13.0, 14.4],
    'wind_speed_100m': [2.2, 3.2, 4.0, 4.7, 6.1, 7.9, 10.1, 11.9, 13.0, 14.4, 16.2],
    'wind_direction_10m': [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
    'wind_direction_100m': [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
    'wind_gusts_10m': [3.6, 5.4, 7.2, 9.0, 10.8, 14.4, 18.0, 19.8, 21.6, 25.2, 28.8]
}

# temperature: https://www.e-education.psu.edu/meteo3/node/2285#:~:text=Assessing%20Forecast%20Accuracy%20,of%20days%20into%20the%20future
# relative humidity: https://gmd.copernicus.org/articles/17/3617/2024/gmd-17-3617-2024.pdf#:~:text=,In
# dew point: same as temperature
# Precipitation: https://www.nature.com/articles/s41612-024-00834-8 (truncate at 0)
# Snowfall: Evaluation of Ensemble Snowfall Forecasts Using Operationally Used Snow-to-Liquid Ratios in Five Winter Storms (noaa.gov) (truncate at 0)
# Cloud cover: https://academic.oup.com/mnras/article/428/4/3288/1000251?login=false
# Wind speed: https://scispace.com/pdf/simulation-of-short-term-wind-speed-forecast-errors-using-a-3hxkqqhni8.pdf#:~:text=%5BPDF%5D%20Simulation%20of%20Short,The%20simulation%20error

# Lead times corresponding to the lists above (hours)
lead_times = [1, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]

# Function to convert wind direction in degrees to sine and cosine components.
def angle_transform(X):
    # X is assumed to be a 2D numpy array with shape (n_samples, 1)
    radians = np.deg2rad(X.astype(float))
    sin_component = np.sin(radians)
    cos_component = np.cos(radians)
    # Concatenate the sine and cosine features along the second axis.
    return np.hstack([sin_component, cos_component])

def load_model(model_path):
    """
    Loads a model from file. If the model file has a .h5 extension,
    it is treated as a Keras model. Otherwise, it is assumed to be a
    pickle file for a scikit-learn model.
    """
    if model_path.endswith('.h5') or model_path.endswith('.keras') :
        from tensorflow.keras.models import load_model as keras_load_model
        print(f"Loading Keras model {model_path}")
        model = keras_load_model(model_path)
    else:
        print(f"Loading sklearn model {model_path}")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the provided model on the test data with advanced metrics:
    - Balanced accuracy score
    - Confusion matrix
    - Per-class accuracy (calculated from the confusion matrix)
    - F1 score (binary or weighted, depending on the situation)
    """
    # Obtain predictions.
    # For Keras models (assumed by the presence of an 'evaluate' method),
    # predictions might be probabilities that need conversion to class labels.
    if hasattr(model, 'evaluate'):
        y_pred_probs = model.predict(X_test, verbose=0)
        # If the output is of shape (n_samples, 1), use a threshold to decide classes.
        if y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 1:
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()
        # For multi-class classification, use argmax.
        elif y_pred_probs.ndim == 2 and y_pred_probs.shape[1] > 1:
            y_pred = np.argmax(y_pred_probs, axis=1)
        else:
            y_pred = y_pred_probs
    else:
        y_pred = model.predict(X_test)

    # Compute standard accuracy (normal accuracy)
    acc = accuracy_score(y_test, y_pred)

    # Compute Balanced Accuracy
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    # Compute Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    # Calculate per-class accuracy from the confusion matrix:
    # For each class, accuracy = (# correct predictions for the class) / (total true instances)
    # This is done by dividing the diagonal elements by the sum over the corresponding rows.
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    class0_acc = per_class_acc[0]
    class1_acc = per_class_acc[1]

    # Compute F1 Score
    # For binary classification, average="binary" is applicable.
    # If that fails (for example, if more than 2 classes are present), fall back to weighted.
    try:
        f1 = f1_score(y_test, y_pred, average='binary')
    except ValueError as e:
        f1 = f1_score(y_test, y_pred, average='weighted')

    return acc, bal_acc, class0_acc, class1_acc, f1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Load a model and test CSV data, process the data, and evaluate the model accuracy.'
    )
    parser.add_argument(
        '--model',
        required=True,
        help='Path to the model file (Keras h5 or scikit-learn pickle).'
    )
    parser.add_argument(
        '--test',
        required=True,
        help='Path to the CSV file containing the test data.'
    )
    args = parser.parse_args()

    # Read in the test CSV as a pandas DataFrame
    try:
        df_test = pd.read_csv(args.test)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        sys.exit(1)

    # Load the model from file
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        sys.exit(1)
    model = load_model(args.model)

    # Process the test data

    # If noise injection is requested, add Gaussian noise to each numeric column in the forecast data.
    forecast_cols = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
                    'precipitation', 'snowfall', 'snow_depth', 'pressure_msl', 'surface_pressure', 'cloud_cover', 'cloud_cover_low',
                    'cloud_cover_mid', 'cloud_cover_high', 'wind_speed_10m',
                    'wind_speed_100m', 'wind_direction_10m', 'wind_direction_100m',
                    'wind_gusts_10m']

    acc_list = []
    bal_acc_list = []
    class0_acc_list = []
    class1_acc_list = []
    f1_list = []

    for i, lead in enumerate(lead_times):
        # numeric_cols = df_test.select_dtypes(include=["number"]).columns
        for col in forecast_cols:
            noise_scale = forecast_error_std[col][i]
            df_test[col] = df_test[col] + np.random.normal(loc=0, scale=noise_scale, size=df_test.shape[0])
            # Make sure everything aside from temperature measurements cannot go below 0
            if col not in ["temperature_2m", "dew_point_2m"]:
                df_test[col] = np.clip(df_test[col], a_min=0, a_max=None)

        # Drop rows that have missing launch results
        df_test.dropna(subset=["result_num"], inplace=True)
        df_test['datetime'] = pd.to_datetime(df_test['datetime'], errors='coerce')

        # Split test data into X and y
        y_test = df_test["result_num"]

        # Temporary solution: if the wind info at 100m not available (openMeteo historical forecast) then use
        # the values from 10m
        if "wind_direction_100m" not in df_test.columns:
            df_test['wind_speed_100m'] = df_test['wind_speed_10m'].copy()
            df_test['wind_direction_100m'] = df_test['wind_direction_10m'].copy()

        cols_to_keep = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
                        'precipitation', 'snowfall', 'snow_depth', 'weather_code',
                        'pressure_msl', 'surface_pressure', 'cloud_cover', 'cloud_cover_low',
                        'cloud_cover_mid', 'cloud_cover_high', 'wind_speed_10m',
                        'wind_speed_100m', 'wind_direction_10m', 'wind_direction_100m',
                        'wind_gusts_10m', 'TEMP_AIR_0K_to_10K', 'TEMP_AIR_10K_to_20K',
                        'TEMP_AIR_20K_to_35K', 'WIND_DIR_0K_to_10K', 'WIND_DIR_10K_to_20K',
                        'WIND_DIR_20K_to_35K', 'MAX_WIND_SPD', 'MAX_WIND_SHEAR']

        X_test = df_test[cols_to_keep]

        # Process X_test using the util function
        X_test = data_processor.process_prediction_data(X_test)

        # Evaluate the model on the processed test data
        acc, bal_acc, class0_acc, class1_acc, f1 = evaluate_model(model, X_test, y_test)

        print(f"noise={lead}: acc={acc:.4f}, bal_acc={bal_acc:.4f}, class0_acc={class0_acc:.4f}, class1_acc={class1_acc:.4f}, f1={f1:.4f}")

        acc_list.append(acc)
        bal_acc_list.append(bal_acc)
        class0_acc_list.append(class0_acc)
        class1_acc_list.append(class1_acc)
        f1_list.append(f1)

    # Plot all the metrics on the same graph.
    plt.figure(figsize=(10, 6))

    plt.plot(lead_times, acc_list, marker='o', label='Accuracy', color="#8E6F3E")
    plt.plot(lead_times, bal_acc_list, marker='o', label='Balanced Accuracy', color="#DAAA00")
    plt.plot(lead_times, class0_acc_list, marker='o', label='Class 0 Accuracy', color="#555960")
    plt.plot(lead_times, class1_acc_list, marker='o', label='Class 1 Accuracy', color="#9D9795")
    plt.plot(lead_times, f1_list, marker='o', label='F1 Score', color="#8B0000")

    plt.xscale('log')
    ax = plt.gca()

    # Force tick marks at each of your lead_times.
    ax.xaxis.set_major_locator(mticker.FixedLocator(lead_times))
    # Additionally, set the tick labels explicitly.
    plt.xticks(lead_times, lead_times)

    formatter = mticker.ScalarFormatter()
    formatter.set_scientific(False)  # Disable scientific notation.
    formatter.set_useOffset(False)  # Disable offsets.
    ax.xaxis.set_major_formatter(formatter)

    plt.xlabel('Forecast Noise Estimated at Lead Time (hr)', color="#8E6F3E", fontweight='bold')
    # plt.title(f'Evaluation Metrics vs. Noise Level for {args.model.split("/")[-1]}', color="#8E6F3E", fontweight='bold', fontsize=16)
    plt.title(f'Evaluation Metrics vs. Noise (Using Lead Time Estimation) for LGBM', color="#8E6F3E", fontweight='bold',
              fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()