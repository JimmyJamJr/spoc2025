import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn.metrics
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import learning_curve, train_test_split
from sklearn import utils

# TensorFlow/Keras
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras import regularizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# AutoGluon
from autogluon.tabular import TabularDataset, TabularPredictor

# XGBoost
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score

# LightGBM
from lightgbm import LGBMClassifier

# CatBoost
from catboost import CatBoostClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate machine learning models")

    # Arguments for dataset paths
    parser.add_argument("--train", type=str, required=True, help="Path to training dataset")
    parser.add_argument("--test", type=str, required=True, help="Path to testing dataset")

    # Model selection
    parser.add_argument("--model", type=str, choices=["xgboost", "lightgbm", "catboost"], required=True,
                        help="Choose which model to run (xgboost, lightgbm, catboost)")

    # Use ct_gan?
    parser.add_argument("--CTGAN", type=str, required=True, help="T/F add synthetic data into the train set?")

    #Use Smote or ADA
    return parser.parse_args()


def read_train_test_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    print(f"Reading training data from {train_path} and testing data from {test_path}")
    return df_train, df_test


def preprocess_data(df_train, df_test):
    df_train.dropna(subset=["result_num"], inplace=True)
    df_test.dropna(subset=["result_num"], inplace=True)

    y_train = df_train["result_num"]
    y_test = df_test["result_num"]
    X_train = df_train.iloc[:, 21:-1]
    X_test = df_test.iloc[:, 21:-1]

    X_train = X_train[X_train.columns.intersection(X_test.columns)]

    # Detect categorical and numerical columns
    cat_cols = X_train.select_dtypes(include=['object', 'category', 'bool', 'string']).columns.tolist()
    num_cols = X_train.select_dtypes(include=['number']).columns.tolist()

    # Special cases for specific columns
    if "weather_code" in num_cols:
        cat_cols.append("weather_code")
        num_cols.remove("weather_code")

    if "wind_direction_10m" in num_cols:
        num_cols.remove("wind_direction_10m")
        angle_cols = ["wind_direction_10m"]
    else:
        angle_cols = []

    print("Categorical columns:", cat_cols)
    print("Numeric columns:", num_cols)
    print("Angular columns:", angle_cols)

    # Function to convert wind direction in degrees to sine and cosine components.
    def angle_transform(X):
        radians = np.deg2rad(X.astype(float))
        return np.hstack([np.sin(radians), np.cos(radians)])

    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    angular_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('wind_angle', FunctionTransformer(angle_transform)),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, num_cols),
        ('wind_dir', angular_pipeline, angle_cols),
        ('cat', categorical_pipeline, cat_cols)
    ])

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test


def plot_learning_curve(model, X, y, title=None, cv=5):
    train_sizes, train_scores, val_scores = learning_curve(
        estimator=model, X=X, y=y, cv=cv, scoring="accuracy",
        train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1
    )

    plt.figure(figsize=(8, 5))
    plt.title(title or f"Learning Curve: {model.__class__.__name__}")

    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color='blue', label='Training score')
    plt.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                     np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='blue')

    plt.plot(train_sizes, np.mean(val_scores, axis=1), 'o-', color='red', label='Validation score')
    plt.fill_between(train_sizes, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                     np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1, color='red')

    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.legend(loc='best')
    plt.grid(True)
    plt.show()


def train_model(model_name, X_train, X_test, y_train, y_test):
    if model_name == "xgboost":
        model = XGBClassifier(n_estimators=100, max_depth=10, learning_rate=0.06, gamma=0,
                              min_child_weight=1, subsample=0.75, colsample_bytree=0.75,
                              reg_alpha=0.05, objective='binary:logistic', n_jobs=-1)
    elif model_name == "lightgbm":
        model = LGBMClassifier(n_estimators=100, max_depth=15, learning_rate=0.07,
                               boosting_type="gbdt", num_leaves=30)
    elif model_name == "catboost":
        model = CatBoostClassifier(iterations=500, learning_rate=0.01, depth=10, l2_leaf_reg=1,
                                   loss_function='Logloss', random_seed=42, verbose=0)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    print(f"Model: {model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    plot_learning_curve(model, X_train, y_train, title=f"{model_name.upper()} Learning Curve", cv=5)

def use_ctgan(ct_gan, X_train, y_train):
    ctgan_samples = 300
    if ct_gan:
        from sdv.metadata import Metadata
        from sdv.single_table import CTGANSynthesizer

        print(f"Generating {ctgan_samples} CTGAN synthetic samples")

        df_recombined = pd.concat([X_train, y_train], axis=1)
        metadata = Metadata.detect_from_dataframe(data=df_recombined, table_name="weather_launch")
        synthesizer = CTGANSynthesizer(metadata)
        synthesizer.fit(df_recombined)
        synthetic_data = synthesizer.sample(num_rows=ctgan_samples)

        df_recombined = pd.concat([df_recombined, synthetic_data], axis=0)

        y_train = df_recombined["result_num"]
        X_train = df_recombined.drop(columns=["result_num"])

        return X_train, y_train

def main():
    args = parse_args()

    # Read and preprocess data
    df_train, df_test = read_train_test_data(args.train, args.test)
    X_train, X_test, y_train, y_test = preprocess_data(X_train, y_train)
    use_ctgan(args.ctgan, X_train, y_train)

    # Train and evaluate the selected model
    train_model(args.model, X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
