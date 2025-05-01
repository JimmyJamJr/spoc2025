import argparse
import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from utils import data_processor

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
        print("Evaluating using Keras model...")
        y_pred_probs = model.predict(X_test)
        # If the output is of shape (n_samples, 1), use a threshold to decide classes.
        if y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 1:
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()
        # For multi-class classification, use argmax.
        elif y_pred_probs.ndim == 2 and y_pred_probs.shape[1] > 1:
            y_pred = np.argmax(y_pred_probs, axis=1)
        else:
            y_pred = y_pred_probs
    else:
        print("Evaluating using scikit-learn model...")
        y_pred = model.predict(X_test)

    # Compute standard accuracy (normal accuracy)
    acc = accuracy_score(y_test, y_pred)
    print(f"Standard Accuracy: {acc:.4f}")

    # Compute Balanced Accuracy
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Balanced Accuracy: {bal_acc:.4f}")

    # Compute Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(6, 4))
    custom_cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["#C4BFC0", "#8E6F3E"])
    sns.heatmap(cm, annot=True, fmt="d", cmap=custom_cmap, xticklabels=[0, 1], yticklabels=[0, 1])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    # plt.title("DNN Confusion Matrix")
    plt.title(f'XGB CM on Test Set', color="#8E6F3E", fontweight='bold',
              fontsize=16)
    plt.show()

    # Calculate per-class accuracy from the confusion matrix:
    # For each class, accuracy = (# correct predictions for the class) / (total true instances)
    # This is done by dividing the diagonal elements by the sum over the corresponding rows.
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print("Per Class Accuracy:")
    for cls_index, acc in enumerate(per_class_acc):
        print(f"Class {cls_index}: {acc:.4f}")

    # Compute F1 Score
    # For binary classification, average="binary" is applicable.
    # If that fails (for example, if more than 2 classes are present), fall back to weighted.
    try:
        f1 = f1_score(y_test, y_pred, average='binary')
        print(f"F1 Score (binary): {f1:.4f}")
    except ValueError as e:
        f1 = f1_score(y_test, y_pred, average='weighted')
        print(f"F1 Score (weighted): {f1:.4f}")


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
    parser.add_argument(
        '--noise',
        type=float,
        default=0.0,
        help='Amount (standard deviation) of random Gaussian noise to inject into each numeric column of the test data. Default is 0 (no noise).'
    )
    args = parser.parse_args()

    # Read in the test CSV as a pandas DataFrame
    try:
        df_test = pd.read_csv(args.test)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        sys.exit(1)

    # Process the test data
    # Use a time-based split for splitting the train and test sets
    train_cutoff_date = pd.Timestamp('2023-06-01')
    df_test['datetime'] = pd.to_datetime(df_test['datetime'], errors='coerce')
    df_test = df_test[df_test['datetime'] >= train_cutoff_date].copy()

    # If noise injection is requested, add Gaussian noise to each numeric column in the forecast data.
    forecast_cols = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
                    'precipitation', 'snowfall', 'snow_depth', 'pressure_msl', 'surface_pressure', 'cloud_cover', 'cloud_cover_low',
                    'cloud_cover_mid', 'cloud_cover_high', 'wind_speed_10m',
                    'wind_speed_100m', 'wind_direction_10m', 'wind_direction_100m',
                    'wind_gusts_10m']

    if args.noise > 0:
        # numeric_cols = df_test.select_dtypes(include=["number"]).columns
        print(f"Injecting noise (std={args.noise}) into forecast columns: {list(forecast_cols)}")
        for col in forecast_cols:
            std_dev = df_test[col].std()
            noise_scale = args.noise * std_dev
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

    # Load the model from file
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        sys.exit(1)
    model = load_model(args.model)

    # Evaluate the model on the processed test data
    evaluate_model(model, X_test, y_test)