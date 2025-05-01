import argparse
import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
        '--ua_lead',
        required=True,
        type=int,
        default=0,
        help='Max amount of lead in the upper air data in the test set (in days).'
    )
    args = parser.parse_args()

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

    for ua_lead in range(args.ua_lead + 1):
        _, df_test = data_processor.create_training_data(
            ua_csv_paths=["../Datasets/SAR_14171_UA_KVBG.csv", "../Datasets/SAR_14171_UA_KXMR.csv"],
            weather_csv_paths=["../Datasets/allparams_vandenburg_1988-2024.csv", "../Datasets/allparams_cape_canaveral_1988-2024.csv"],
            forecast_csv_paths=["../Datasets/meteo_forecast_vanden.csv", "../Datasets/meteo_forecast_cape.csv"],
            launch_csv="../Datasets/attempts_launch_combined.csv",
            verbose=False,
            train_ua_lead=ua_lead,
            test_ua_lead=ua_lead,
            out_file_prefix=""
        )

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

        print(f"ua_lead={ua_lead}: acc={acc:.4f}, bal_acc={bal_acc:.4f}, class0_acc={class0_acc:.4f}, class1_acc={class1_acc:.4f}, f1={f1:.4f}")

        acc_list.append(acc)
        bal_acc_list.append(bal_acc)
        class0_acc_list.append(class0_acc)
        class1_acc_list.append(class1_acc)
        f1_list.append(f1)

    # Plot all the metrics on the same graph.
    plt.figure(figsize=(10, 6))

    # ax = plt.gca()
    # ax.set_facecolor('#CFB991')

    plt.plot(range(args.ua_lead + 1), acc_list, marker='o', label='Accuracy', color="#8E6F3E")
    plt.plot(range(args.ua_lead + 1), bal_acc_list, marker='o', label='Balanced Accuracy', color="#DAAA00")
    plt.plot(range(args.ua_lead + 1), class0_acc_list, marker='o', label='Class 0 Accuracy', color="#555960")
    plt.plot(range(args.ua_lead + 1), class1_acc_list, marker='o', label='Class 1 Accuracy', color="#9D9795")
    plt.plot(range(args.ua_lead + 1), f1_list, marker='o', label='F1 Score', color="#8B0000")

    plt.xlabel('Lead in UA Data (days)', color="#8E6F3E", fontweight='bold')
    # plt.title(f'Evaluation Metrics vs. Noise Level for {args.model.split("/")[-1]}', color="#8E6F3E", fontweight='bold', fontsize=16)
    plt.title(f'Evaluation Metrics vs. UA Data Lead for LGBM', color="#8E6F3E", fontweight='bold',
              fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()