import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# TensorFlow/Keras
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras import regularizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.metrics import Metric
import keras_tuner as kt

# XGBoost
from xgboost import XGBClassifier

# LightGBM
from lightgbm import LGBMClassifier

# SKLearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score, confusion_matrix, \
    make_scorer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import learning_curve, train_test_split, StratifiedKFold, GridSearchCV
from sklearn import utils
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif

#ctgan
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer

def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate machine learning models")

    # Arguments for dataset paths
    parser.add_argument("--train", type=str, required=True, help="Path to training dataset")
    parser.add_argument("--test", type=str, required=True, help="Path to testing dataset")

    # Model selection
    parser.add_argument("--model", type=str, required=True,
                        help="Choose which model to run (xgboost, lightgbm, catboost)")

    # Use ct_gan?
    parser.add_argument("--ctgan", type=bool, required=False, default=False, help="T/F add synthetic data into the train set?")

    #Use Smote or ADA
    parser.add_argument("--rebalancer", type=str, default="None",
                        choices=["None", "SMOTE", "BORDERLINE_SMOTE", "ADASYN"],
                        help="Select a rebalancing method to overrepresent the minority class: 'None', 'SMOTE', 'BORDERLINE_SMOTE', or 'ADASYN'")

    # New option to use KerasTuner for tuning the DNN model. Only applicable when model=='dnn'
    parser.add_argument("--tuner", action='store_true',
                        help="If set, run KerasTuner to find the best DNN hyperparameters")

    return parser.parse_args()


def read_train_test_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    print(f"Reading training data from {train_path} and testing data from {test_path}")

    # drop the rows where result_num is missing
    df_train.dropna(subset=["result_num"], inplace=True)
    df_test.dropna(subset=["result_num"], inplace=True)

    # Use a time-based split for splitting the train and test sets
    train_cutoff_date = pd.Timestamp('2023-06-01')
    df_train['datetime'] = pd.to_datetime(df_train['datetime'], errors='coerce')
    df_test['datetime'] = pd.to_datetime(df_test['datetime'], errors='coerce')
    df_train = df_train[df_train['datetime'] < train_cutoff_date].copy()
    df_test = df_test[df_test['datetime'] >= train_cutoff_date].copy()

    # Set up the X and y dataframes
    y_train = df_train["result_num"]
    y_test = df_test["result_num"]
    X_train = df_train.iloc[:, 11:]
    X_test = df_test.iloc[:, 11:]

    # Only use the attributes that appear in both the train and test sets
    X_train = X_train[X_train.columns.intersection(X_test.columns)]

    # Detect whether there are identical rows between the train and test sets
    common_rows = pd.merge(X_train, X_test)
    if not common_rows.empty:
        print(f"WARNING: {len(common_rows)} identical rows between train and test data")

    print("Before any preprocessing:")
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print("Training data sample:")

    return X_train, X_test, y_train, y_test

def preprocess_data(X_train, X_test, y_train, y_test):
    # Feature selection
    # Remove columns unrelated to rocket launches
    cols_to_remove = [col for col in X_train.columns if "soil" in col]
    cols_to_remove.extend(["et0_fao_evapotranspiration", "vapour_pressure_deficit"])
    # cols_to_remove.extend(
    #     [col for col in X_train.columns if "_to_" in col and ("WIND_SPD" in col or "WIND_SHEAR" in col)])
    X_train.drop(cols_to_remove, axis=1, inplace=True)
    X_test.drop(cols_to_remove, axis=1, inplace=True)
    print(f"Dropped columns that are unrelated to launches: {cols_to_remove}")

    # Plot corr matrix
    corr_matrix = X_train.corr()
    print(corr_matrix)
    # plt.figure(figsize=(10, 8))
    # sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
    # plt.title("Correlation Matrix")
    # plt.show()

    # Drop features that have over a certain correlation with another feature
    corr_threshold = 0.95
    # Assume df is your pandas DataFrame with your features
    corr_matrix = X_train.corr().abs()
    # Select the upper triangle of the correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    # Find features with a correlation greater than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > corr_threshold)]
    # Drop those features from the DataFrame
    # X_train = X_train.drop(to_drop, axis=1)
    # X_test = X_test.drop(to_drop, axis=1)
    # print(f"Dropped columns with over {corr_threshold} correlation:", to_drop)
    # print(f"Remaining cols: {X_train.columns}")

    # Detect categorical columns and numerical columns
    cat_cols = X_train.select_dtypes(include=['object', 'category', 'bool', 'string']).columns.tolist()
    num_cols = X_train.select_dtypes(include=['number']).columns.tolist()

    # Weather code should be in categorical columns
    cat_cols.append("weather_code")
    num_cols.remove("weather_code")

    # Wind direction needs to be treated separately as an angle
    angle_cols = [col for col in X_train.columns if "dir" in col.lower()]

    for col in angle_cols:
        num_cols.remove(col)

    print("Categorical columns:", cat_cols)
    print("Numeric columns:", num_cols)
    print("Angular columns:", angle_cols)

    # Function to convert wind direction in degrees to sine and cosine components.
    def angle_transform(X):
        # X is assumed to be a 2D numpy array with shape (n_samples, 1)
        radians = np.deg2rad(X.astype(float))
        sin_component = np.sin(radians)
        cos_component = np.cos(radians)
        # Concatenate the sine and cosine features along the second axis.
        return np.hstack([sin_component, cos_component])

    angle_transformer = FunctionTransformer(angle_transform)

    # Define numeric and categorical columns (assuming num_cols and cat_cols are defined)
    # For numeric features, we use median imputation.
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # For categorical features, we use most frequent imputation followed by one-hot encoding.
    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),  # or strategy='constant', fill_value='Missing'
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # For angular fatures, convert it to sin and cos components
    angular_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('wind_angle', angle_transformer),
        ('scaler', StandardScaler())
    ])

    # Combine the pipelines using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipeline, num_cols),
            ('wind_dir', angular_pipeline, angle_cols),
            ('cat', categorical_pipeline, cat_cols)
        ]
    )

    # Fit and transform the train and test data
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    # X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)

    print("After preprocessing pipeline:")
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    final_feature_names = []
    final_feature_names.extend(num_cols)
    for col in angle_cols:
        final_feature_names.append(f"{col}_sin")
        final_feature_names.append(f"{col}_cos")
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(cat_cols)
    final_feature_names.extend(cat_feature_names)
    print("Final feature names:", final_feature_names)

    X_train_df = pd.DataFrame(X_train, columns=final_feature_names)
    X_test_df = pd.DataFrame(X_test, columns=final_feature_names)

    # find constant columns
    nunique = X_train_df.nunique()
    const_cols = nunique[nunique == 1].index.tolist()
    # drop them
    X_train_df.drop(columns=const_cols, inplace=True)
    X_test_df.drop(columns=const_cols, inplace=True)
    print("Dropped constant features:", const_cols)

    # (optionally update your feature‐name list if you use it later)
    final_feature_names = X_train_df.columns.tolist()

    # return NumPy arrays (plus y’s)
    return X_train_df.values, X_test_df.values, y_train, y_test

    # return X_train, X_test, y_train, y_test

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

def compute_class_weights(y_train):
    # Compute class weights so the classes can be weighted equally
    classes = np.unique(y_train)
    # Compute the class weights
    weights = utils.class_weight.compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )
    # Create a dictionary of the form {class_label: weight}
    class_weight_dict = dict(zip(classes, weights))
    return class_weight_dict

def build_tf_model(input_dim: int):
    """Build and compile a TensorFlow DNN model with the specified hyperparameters."""
    model = Sequential()
    model.add(Input(shape=(input_dim,)))
    model.add(Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01)))
    model.add(Dropout(0.5))
    model.add(Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01)))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01)))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01)))
    model.add(Dropout(0.5))
    model.add(Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

from keras import backend as K

# Custom Balanced Accuracy Metric for binary classification
class BalancedAccuracy(Metric):
    def __init__(self, name='balanced_accuracy', **kwargs):
        super(BalancedAccuracy, self).__init__(name=name, **kwargs)
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.true_negatives = self.add_weight(name='tn', initializer='zeros')
        self.false_positives = self.add_weight(name='fp', initializer='zeros')
        self.false_negatives = self.add_weight(name='fn', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert predictions to binary values
        y_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        self.true_positives.assign_add(tf.reduce_sum(y_true * y_pred))
        self.true_negatives.assign_add(tf.reduce_sum((1-y_true) * (1-y_pred)))
        self.false_positives.assign_add(tf.reduce_sum((1-y_true) * y_pred))
        self.false_negatives.assign_add(tf.reduce_sum(y_true * (1-y_pred)))

    def result(self):
        # Compute recall for each class
        recall_pos = self.true_positives / (self.true_positives + self.false_negatives + K.epsilon())
        recall_neg = self.true_negatives / (self.true_negatives + self.false_positives + K.epsilon())
        return (recall_pos + recall_neg) / 2.0

    def reset_states(self):
        self.true_positives.assign(0)
        self.true_negatives.assign(0)
        self.false_positives.assign(0)
        self.false_negatives.assign(0)


def tune_dnn_model(X_train, y_train, X_val, y_val):
    """
    Use KerasTuner to search for the best DNN architecture and hyperparameters.
    Returns the best model.
    """
    input_dim = X_train.shape[1]

    def build_model_hp(hp):
        model = Sequential()
        model.add(Input(shape=(input_dim,)))
        # Tune the number of layers (2 to 4 layers)
        for i in range(hp.Int("num_layers", 2, 7)):
            # Tune number of units in each layer (e.g., 32 to 256 in steps of 32)
            units = hp.Int(f"units_{i}", min_value=32, max_value=256, step=16)
            # Tune L2 regularization factor
            l2_reg = hp.Float("l2_reg", min_value=1e-4, max_value=2e-2, sampling="LOG")
            model.add(Dense(units, activation='relu', kernel_regularizer=regularizers.l2(l2_reg)))
            # Tune dropout rate in each layer
            dropout_rate = hp.Float(f"dropout_{i}", min_value=0.1, max_value=0.6, step=0.1)
            model.add(Dropout(dropout_rate))
        model.add(Dense(1, activation='sigmoid'))
        # Tune the learning rate for Adam optimizer
        learning_rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss='binary_crossentropy',
                      metrics=[BalancedAccuracy()])
        hp.Choice("batch_size", values=[16, 32, 64, 128])
        return model

    tuner = kt.Hyperband(
        build_model_hp,
        objective=kt.Objective("val_balanced_accuracy", direction="max"),
        max_epochs=100,
        factor=3,
        directory='kt_tuner_dir',
        project_name='dnn_tuning'
    )

    class_weight_dict = compute_class_weights(y_train)
    tuner.search(X_train, y_train, epochs=100, validation_data=(X_val, y_val), class_weight=class_weight_dict,
                 callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
                            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)])

    # Retrieve the best model and its hyperparameters.
    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]
    best_batch_size = best_hp.get("batch_size")

    print("Best hyperparameters:")
    print(best_hp.values)
    return best_model

# -------------------------------
# Custom Balanced Accuracy Scorer for GridSearchCV
# -------------------------------
def custom_balanced_accuracy(y_true, y_pred):
    return balanced_accuracy_score(y_true, y_pred)

balanced_acc_scorer = make_scorer(custom_balanced_accuracy)

# -------------------------------
# Nested Cross‑Validation for XGBoost
# -------------------------------
def nested_cv_xgboost(X, y, param_grid, scoring, outer_splits=5, inner_splits=5):
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=42)
    outer_scores = []
    best_params_list = []
    for train_idx, valid_idx in outer_cv.split(X, y):
        X_train_fold, X_valid_fold = X[train_idx], X[valid_idx]
        y_train_fold, y_valid_fold = y[train_idx], y[valid_idx]
        inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=42)
        scale_pw = sum(y_train_fold==0) / sum(y_train_fold==1)
        xgb_model = XGBClassifier(random_state=0, objective='binary:logistic', n_jobs=-1,
                                   scale_pos_weight=scale_pw)
        gs = GridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=inner_cv,
                          scoring=scoring, n_jobs=-1, verbose=1)
        gs.fit(X_train_fold, y_train_fold)
        best_params_list.append(gs.best_params_)
        best_model = gs.best_estimator_
        fold_score = balanced_accuracy_score(y_valid_fold, best_model.predict(X_valid_fold))
        outer_scores.append(fold_score)
    print("Nested CV Balanced Accuracy per fold:", outer_scores)
    print("Mean Nested CV Balanced Accuracy:", np.mean(outer_scores))
    return best_params_list, outer_scores

def nested_cv_lgbm(X, y, param_grid, scoring, outer_splits=5, inner_splits=5):
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=42)
    outer_scores = []
    best_params_list = []
    for train_idx, valid_idx in outer_cv.split(X, y):
        X_train_fold, X_valid_fold = X[train_idx], X[valid_idx]
        y_train_fold, y_valid_fold = y[train_idx], y[valid_idx]
        inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=42)
        scale_pw = sum(y_train_fold==0) / sum(y_train_fold==1)
        lgbm_model = LGBMClassifier(subsample_for_bin=200000,
                                    class_weight='balanced',
                                    min_child_weight=1,
                                    min_split_gain=0,
                                    random_state=0)
        gs = GridSearchCV(estimator=lgbm_model, param_grid=param_grid, cv=inner_cv,
                          scoring=scoring, n_jobs=-1, verbose=1)
        gs.fit(X_train_fold, y_train_fold)
        best_params_list.append(gs.best_params_)
        best_model = gs.best_estimator_
        fold_score = balanced_accuracy_score(y_valid_fold, best_model.predict(X_valid_fold))
        outer_scores.append(fold_score)
    print("Nested CV Balanced Accuracy per fold:", outer_scores)
    print("Mean Nested CV Balanced Accuracy:", np.mean(outer_scores))
    return best_params_list, outer_scores

def train_model(model_name, X_train, X_test, y_train, y_test, use_tuner, X_val = None, y_val = None):
    if model_name == "xgb" or model_name == "xgboost":
        model_type = "sklearn"
        scale_pos_weight = sum(y_train == 0) / sum(y_train == 1)
        if use_tuner:
            from sklearn.preprocessing import LabelEncoder
            from sklearn.feature_selection import SelectFromModel

            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_val = le.transform(y_val)
            xgb_clf = XGBClassifier(
                random_state=0,
                objective='binary:logistic',
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight
            )

            # First feature select then train classifier
            pipeline = Pipeline([
                ('select', selector),
                ('clf', xgb_clf)
            ])

            # param_grid = {
            #     "n_estimators": [50, 75, 100, 125],
            #     "learning_rate": [0.05, 0.1, 0.15, 0.2],
            #     "max_depth": [9, 11, 13],
            #     "min_child_weight": [0, 1],
            #     "subsample": [0.9, 1.0],
            #     "colsample_bytree": [0.4, 0.5, 0.6],
            #     "reg_alpha": [0, 0.01, 0.1, 0.3],
            #     "reg_lambda": [0, 0.01, 0.02]
            # }
            param_grid = {
                'select__k': [10, 20, 30, 40, X_train.shape[1]],  # pick top‐10,20,50 or all features
                'clf__n_estimators': [50, 75, 100, 125],
                'clf__learning_rate': [0.05, 0.1, 0.15, 0.2],
                'clf__max_depth': [9, 11, 13],
                'clf__subsample': [0.8, 0.9, 1.0],
                'clf__colsample_bytree': [0.4, 0.5, 0.6],
                'clf__reg_alpha': [0, 0.01, 0.1],
                'clf__reg_lambda': [0, 0.01, 0.02]
            }

            X_combined = np.concatenate([X_train, X_val], axis=0)
            y_combined = np.concatenate([y_train, y_val], axis=0)
            test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
            from sklearn.model_selection import PredefinedSplit
            ps = PredefinedSplit(test_fold)
            # skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=ps,
                scoring=balanced_acc_scorer,
                n_jobs=-1,
                verbose=2
            )
            print("Starting XGBoost GridSearchCV ...")
            grid_search.fit(X_combined, y_combined)
            print("Best XGBoost Balanced Accuracy (CV):", grid_search.best_score_)
            print("Best XGBoost Parameters:", grid_search.best_params_)
            best_model = grid_search.best_estimator_

            # # Ensure X_train and y_train are numpy arrays for indexing
            # # X_train_np = np.array(X_train)
            # # y_train_np = np.array(y_train)
            # best_params_list, outer_scores = nested_cv_xgboost(X_train, y_train, param_grid, balanced_acc_scorer)
            # # Choose the hyperparameters from the fold with the highest outer score
            # best_index = np.argmax(outer_scores)
            # final_params = best_params_list[best_index]
            # final_params.update({
            #     "random_state": 0,
            #     "n_jobs": -1,
            #     "objective": 'binary:logistic',
            #     "scale_pos_weight": scale_pos_weight
            # })
            # print("Final selected hyperparameters from nested CV:", final_params)
            # best_model = XGBClassifier(**final_params)
            # best_model.fit(X_train, y_train)

            with open("xgb_best.pkl", "wb") as f:
                pickle.dump(best_model, f)
            y_pred = best_model.predict(X_test)
            plot_learning_curve(best_model, X_train, y_train, title="XGBoost Learning Curve", cv=5)
        else:
            xgb_parameters = {'objective': 'binary:logistic', 'base_score': None, 'booster': None, 'callbacks': None, 'colsample_bylevel': None, 'colsample_bynode': None, 'colsample_bytree': 0.5, 'device': None, 'early_stopping_rounds': None, 'enable_categorical': False, 'eval_metric': None, 'feature_types': None, 'feature_weights': None, 'gamma': None, 'grow_policy': None, 'importance_type': None, 'interaction_constraints': None, 'learning_rate': 0.05, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 15, 'max_leaves': None, 'min_child_weight': 1, 'missing': "nan", 'monotone_constraints': None, 'multi_strategy': None, 'n_estimators': 50, 'n_jobs': -1, 'num_parallel_tree': None, 'random_state': 0, 'reg_alpha': 0, 'reg_lambda': 0, 'sampling_method': None, 'scale_pos_weight': 1.0, 'subsample': 0.9, 'tree_method': None, 'validate_parameters': None, 'verbosity': None}

            # model = XGBClassifier(**xgb_parameters)
            model = XGBClassifier(colsample_bytree=0.5, learning_rate=0.05, max_depth=15,
                          min_child_weight=1, n_estimators=50, reg_alpha=0, reg_lambda=0,
                          subsample=0.9, objective='binary:logistic', n_jobs=-1, scale_pos_weight=scale_pos_weight)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            plot_learning_curve(model, X_train, y_train, title=f"{model_name.upper()} Learning Curve", cv=5)

    elif model_name == "lgbm" or model_name == "lightgbm":
        model_type = "sklearn"
        if use_tuner:
            lgbm_model = LGBMClassifier(
                subsample_for_bin=200000,
                class_weight='balanced',
                min_child_weight=1,
                min_split_gain=0,
                random_state=0
            )

            param_grid = {
                "n_estimators": [25, 50, 75, 100, 125, 150],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7, 9],
                "min_child_weight": [1, 3, 5],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.5, 0.6, 0.7],
                "reg_alpha": [0, 0.01, 0.1, 1],
                "reg_lambda": [0, 0.01, 0.1, 1]
            }

            best_params_list, outer_scores = nested_cv_lgbm(X_train, y_train, param_grid, balanced_acc_scorer)
            # Choose the hyperparameters from the fold with the highest outer score
            best_index = np.argmax(outer_scores)
            final_params = best_params_list[best_index]
            final_params.update({
                "random_state": 0,
                "n_jobs": -1,
            })
            print("Final selected hyperparameters from nested CV:", final_params)
            best_model = LGBMClassifier(**final_params)
            best_model.fit(X_train, y_train)

            with open("lgbm_best.pkl", "wb") as f:
                pickle.dump(best_model, f)
            y_pred = best_model.predict(X_test)
            plot_learning_curve(best_model, X_train, y_train, title="LGBM Learning Curve", cv=5)
        else:
            model = LGBMClassifier(boosting_type='gbdt', colsample_bytree=0.6, learning_rate=0.02,
                   max_depth=15, n_estimators=750, num_leaves=30, reg_alpha=0.05,
                   reg_lambda=0.1, subsample=0.6)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            plot_learning_curve(model, X_train, y_train, title=f"{model_name.upper()} Learning Curve", cv=5)

    elif model_name == "dnn":
        model_type = "keras"
        if use_tuner:
            print("Running KerasTuner search for the best DNN model...")
            best_model = tune_dnn_model(X_train, y_train, X_val, y_val)
            # Optionally, fine-tune further on the full training set
            class_weight_dict = compute_class_weights(y_train)
            best_model.fit(X_train, y_train, epochs=50, batch_size=16,
                           class_weight=class_weight_dict,
                           callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
                           validation_split=0.2, verbose=1)
            # Save the best model
            best_model.save("best_dnn_model.h5")
            print("Best DNN model saved as best_dnn_model.h5")
            y_pred_probs = best_model.predict(X_test)
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()
            model = best_model
        else:
            input_dim = X_train.shape[1]
            model = build_tf_model(input_dim)
            early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
            class_weight_dict = compute_class_weights(y_train)
            history = model.fit(X_train, y_train,
                                epochs=500,
                                batch_size=16,
                                class_weight=class_weight_dict,
                                callbacks=[early_stopping, reduce_lr],
                                verbose=1,
                                validation_split=0.2)
            # Predict probabilities and convert to binary predictions using a 0.5 threshold
            y_pred_probs = model.predict(X_test)
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()

            # Plot DNN training history as a learning curve equivalent
            plt.figure(figsize=(8, 5))
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('DNN Learning Curve')
            plt.legend()
            plt.show()

    else:
        raise ValueError("Invalid model name")

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print(f"Model: {model_name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC Score: {auc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Per class acc: {per_class_acc}")


def use_ctgan(ct_gan, X_train, y_train, ctgan_samples = 300):
    if ct_gan:
        print(f"Generating {ctgan_samples} CTGAN synthetic samples")

        df_recombined = pd.concat([X_train, y_train], axis=1)
        metadata = Metadata.detect_from_dataframe(data=df_recombined, table_name="weather_launch")
        synthesizer = CTGANSynthesizer(metadata, epochs=300, batch_size=20, verbose=True)
        synthesizer.fit(df_recombined)
        synthetic_data = synthesizer.sample(num_rows=ctgan_samples)

        df_recombined = pd.concat([df_recombined, synthetic_data], axis=0)

        y_train = df_recombined["result_num"]
        X_train = df_recombined.drop(columns=["result_num"])

        return X_train, y_train


def apply_rebalancer(rebalancer, X_train, y_train):
    """
    Applies rebalancing using the specified method to oversample the minority class.
    Valid options are "None", "SMOTE", "BORDERLINE_SMOTE", or "ADASYN".
    """
    if rebalancer != "None":
        from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
        from collections import Counter

        print(f"Using {rebalancer} to over-represent the minority class")
        print("Original y shape:", Counter(y_train))
        if rebalancer == "SMOTE":
            rebalance_model = SMOTE(random_state=0)
        elif rebalancer == "ADASYN":
            rebalance_model = ADASYN(random_state=0)
        elif rebalancer == "BORDERLINE_SMOTE":
            rebalance_model = BorderlineSMOTE(random_state=0)
        X_train, y_train = rebalance_model.fit_resample(X_train, y_train)
        print("Rebalanced y shape:", Counter(y_train))
    return X_train, y_train

def main():
    args = parse_args()

    # Read and preprocess data
    X_train, X_test, y_train, y_test = read_train_test_data(args.train, args.test)
    use_ctgan(args.ctgan, X_train, y_train, 150)
    X_train, X_test, y_train, y_test = preprocess_data(X_train, X_test, y_train, y_test)

    X_val, y_val = None, None
    if args.model in ["dnn", "xgb"] and args.tuner:
        # Reserve a part of training data for validation during tuning (e.g., 20%)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )

    # Apply rebalancer if provided
    X_train, y_train = apply_rebalancer(args.rebalancer, X_train, y_train)


    # Train and evaluate the selected model
    train_model(args.model, X_train, X_test, y_train, y_test, use_tuner=args.tuner, X_val=X_val, y_val=y_val)


if __name__ == "__main__":
    main()
