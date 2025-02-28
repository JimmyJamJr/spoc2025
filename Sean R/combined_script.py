import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn.metrics

#scikit-learn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import learning_curve
from sklearn.model_selection import train_test_split
from sklearn import utils

# TensorFlow/Keras
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras import regularizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

#auto-gluon
from autogluon.tabular import TabularDataset, TabularPredictor

# Using sklearn pipelines for data processing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# XGBoost Imports
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import f1_score

# lightgbm Imports
from lightgbm import LGBMClassifier

# CatBoost Imports
from catboost import CatBoostClassifier

# Read in the train and test sets
def read_train_test_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    print(f"Reading training data from {train_path} and testing data from {test_path}")
    return df_train, df_test

df_train, df_test = read_train_test_data(train_path="../Datasets/jacob_train_set2.csv", test_path="../Datasets/jacob_test_set2.csv")
# drop the rows where result_num is missing
df_train.dropna(subset=["result_num"], inplace=True)
df_test.dropna(subset=["result_num"], inplace=True)

# Set up the X and y dataframes
y_train = df_train["result_num"]
y_test = df_test["result_num"]
X_train = df_train.iloc[:, 21:-1]
X_test = df_test.iloc[:, 21:-1]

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
X_train.head(5)
X_test.head(5)

# Using sklearn pipelines for data processing
# Detect categorical columns and numerical columns
cat_cols = X_train.select_dtypes(include=['object', 'category', 'bool', 'string']).columns.tolist()
num_cols = X_train.select_dtypes(include=['number']).columns.tolist()

# Weather code should be in categorical columns
cat_cols.append("weather_code")
num_cols.remove("weather_code")

# Wind direction needs to be treated separately as an angle
num_cols.remove("wind_direction_10m")
angle_cols = ["wind_direction_10m"]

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

print("After preprocessing pipeline:")
print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# Compute class weights so the classes can be weighted equally
classes = np.unique(y_train)
# Compute the sample weights
sample_weights = utils.class_weight.compute_sample_weight(
    class_weight='balanced',
    y=y_train
)
# Create a dictionary of the form {class_label: weight}
class_weight_dict = dict(zip(classes, sample_weights))
print("Computed class weights:", class_weight_dict)

# Function for plotting the training/test accuracy curve of scikit models
def plot_learning_curve(model, X, y, title=None, cv=5, scoring="accuracy", random_state=0):

    # Generate the learning curve data
    train_sizes_arr, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 5),
        random_state=random_state,
        n_jobs=-1
    )

    # Calculate means and standard deviations
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std  = np.std(train_scores, axis=1)
    val_scores_mean   = np.mean(val_scores, axis=1)
    val_scores_std    = np.std(val_scores, axis=1)

    # Create the plot
    plt.figure(figsize=(8, 5))

    if title is None:
        title = f"Learning Curve: {model.__class__.__name__}"
    plt.title(title)

    # Plot the training score
    plt.plot(train_sizes_arr, train_scores_mean, 'o-', color='blue', label='Training score')
    plt.fill_between(train_sizes_arr,
                     train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std,
                     alpha=0.1, color='blue')

    # Plot the validation score
    plt.plot(train_sizes_arr, val_scores_mean, 'o-', color='red', label='Validation score')
    plt.fill_between(train_sizes_arr,
                     val_scores_mean - val_scores_std,
                     val_scores_mean + val_scores_std,
                     alpha=0.1, color='red')

    plt.xlabel("Training Set Size")
    plt.ylabel(f"Score ({scoring})")
    plt.grid(True)
    plt.legend(loc='best')
    plt.show()

# Initialize the XGBoost classifier
xgb_model = XGBClassifier(random_state=0,
                          n_estimators=100,
                          max_depth=3,
                          learning_rate=0.06,
                          gamma=1,
                          min_child_weight=15,
                          subsample=0.5,
                          colsample_bytree=0.5,
                          reg_alpha=0.05,
                          reg_lambda=0.05,
                          objective='binary:logistic',
                          n_jobs=-1,
                          scale_pos_weight=1,
                          use_label_encoder=False,
                          class_weight='balanced'
)

best_params = {'n_estimators': 100, 'max_depth': 10, 'learning_rate': 0.06, 'gamma': 0, 'min_child_weight': 1, 'subsample': 0.75, 'colsample_bytree': 0.75, 'reg_alpha': 0.05}
xgb_model.set_params(**best_params)
xgb_model.fit(X_train, y_train)
plot_learning_curve(xgb_model, X_train, y_train, title="XGBoost Learning Curve", cv=5)
xgb_accuracy = accuracy_score(y_test, xgb_model.predict(X_test))
xgb_auc_score = roc_auc_score(y_test, xgb_model.predict(X_test))
xgb_f1_score = f1_score(y_test, xgb_model.predict(X_test))
print("XGBoost Accuracy:", xgb_accuracy)
print("XGBoost AUC score:", xgb_auc_score)
print("XGBoost F1 score:", xgb_f1_score)

# LGBM Model
model = LGBMClassifier(n_estimators=100,
                       learning_rate=0.1,
                       max_depth=-1,
                       boosting_type="gbdt",
                       num_leaves=31,
                       subsample_for_bin=200000,
                       class_weight='balanced',
                       min_child_weight=1,
                       min_split_gain=0,
                       subsample=1,
                       subsample_freq=0,
                       colsample_bytree=1,
                       reg_alpha=0,
                       reg_lambda=0,
                       )

# Balanced accuracy and Graph
best_params = {'n_estimators': 100, 'max_depth': 15, 'learning_rate': 0.07, 'boosting_type': 'gbdt', 'num_leaves': 30}
model.set_params(**best_params)
model.fit(X_train, y_train)
LGBM_accuracy = accuracy_score(y_test, model.predict(X_test))
LGBM_auc_score = roc_auc_score(y_test, model.predict(X_test))
LGBM_f1_score = f1_score(y_test, model.predict(X_test))
max_accuracy = balanced_accuracy_score(y_test, model.predict(X_test))
print("LGBM Accuracy:", LGBM_accuracy)
print("LGBM AUC score:", LGBM_auc_score)
print("LGBM F1 score:", LGBM_f1_score)
print("Max Balanced Accuracy:", max_accuracy)
print("Best Parameters:", best_params)
plot_learning_curve(model, X_train, y_train, title="LGBM Learning Curve", cv=5)

# CatBoost Model
model = CatBoostClassifier(
    iterations=500,            # Number of boosting iterations
    learning_rate=0.05,        # Learning rate (step size)
    depth=6,                   # Tree depth
    l2_leaf_reg=3,             # L2 regularization
    loss_function='Logloss',   # Loss function for classification
    random_seed=42,            # Set a random seed for reproducibility
)
model.fit(X_train, y_train)

best_params = {'learning_rate': 0.01, 'depth': 10, 'l2_leaf_reg': 1, 'iterations': 500}

# Predictions and Accuracy
catboost_y_pred = model.predict(X_test)
catboost_accuracy = accuracy_score(y_test, model.predict(X_test))
catboost_auc_score = roc_auc_score(y_test, model.predict(X_test))
catboost_f1_score = f1_score(y_test, model.predict(X_test))
balanced_accuracy = balanced_accuracy_score(y_test, model.predict(X_test))
print("CatBoost Accuracy:", catboost_accuracy)
print("Balanced Accuracy:", balanced_accuracy)
print("catboost AUC score:", catboost_auc_score)
print("catboost F1 score:", catboost_f1_score)
print("CatBoost best_params:", best_params)
plot_learning_curve(model, X_train, y_train, title="CatBoost Learning Curve", cv=5)
