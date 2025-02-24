# Work in progress utility script for code used by other scripts

import pandas as pd


def get_train_test_sets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def read_train_test_data(train_path, test_path):
        df_train = pd.read_csv(train_path)
        df_test = pd.read_csv(test_path)
        print(f"Reading training data from {train_path} and testing data from {test_path}")
        return df_train, df_test

    df_train, df_test = read_train_test_data(train_path="../Datasets/henry_train_set1.csv",
                                             test_path="../Datasets/henry_test_set1.csv")

    # Set up the X and y dataframes
    y_train = df_train["result_num"]
    y_test = df_test["result_num"]
    X_train = df_train.iloc[:, 2:19]
    X_test = df_test.iloc[:, 2:20]
    X_test = X_test.drop(["showers"], axis=1)

    return X_train, X_test, y_train, y_test