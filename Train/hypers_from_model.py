import pickle

# Load the model from a pickle file
with open('UI_with_model/models/xgboost_smote_gridsearch.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

    xgb_hyperparams = xgb_model.get_params()
    print("XGBoost Hyperparameters:")
    print(xgb_hyperparams)