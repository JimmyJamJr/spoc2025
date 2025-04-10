import pandas as pd
import numpy as np

import joblib

from utils import ua_scrapper
from utils import forecast_requester
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from datetime import datetime, timezone
from enum import Enum

class LaunchSite(Enum):
    # Add additional launch sites to this list
    KVBG = (72393, 34.7483, -120.5182)
    KXMR = (74794, 28.396837, -80.605659)

    def __init__(self, station_id, latitude, longitude):
        self.station_id = station_id
        self.latitude = latitude
        self.longitude = longitude


# Function to convert wind direction in degrees to sine and cosine components.
def angle_transform(X):
    # X is assumed to be a 2D numpy array with shape (n_samples, 1)
    radians = np.deg2rad(X.astype(float))
    sin_component = np.sin(radians)
    cos_component = np.cos(radians)
    # Concatenate the sine and cosine features along the second axis.
    return np.hstack([sin_component, cos_component])


''' 
Function which takes in raw upper air data in the form of a dataframe (either from military source or wyoming)
and creates a dataframe which contains binned UA data.
'''
def process_ua_data(data: pd.DataFrame, location_name: str = "", fill_missing_days = True, verbose = False) -> pd.DataFrame:
    bins = [0, 10000, 20000, np.inf]
    bin_names = ['0K_to_10K', '10K_to_20K', '20K_to_35K']

    if verbose:
        print(f"Processing UA data for: {location_name}")

    # Keep only the columns we need from the data
    to_keep = ['DATETIME', 'HGT', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']
    data = data[to_keep]

    if verbose:
        print(f"UA starting shape: {data.shape}")

    # First try to parse with the full format
    data['DATE'] = pd.to_datetime(
        data['DATETIME'],
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

    # For rows that didn't match the first format (and are now NaT), try parsing with just the date
    mask = data['DATE'].isna()
    data.loc[mask, 'DATE'] = pd.to_datetime(
        data.loc[mask, 'DATETIME'],
        format='%Y-%m-%d',
        errors='coerce'
    )
    data = data.loc[data['DATE'].notna()]

    if verbose:
        print(f"After parsing datetime: {data.shape}")

    # Create a new df that has one row for each day from the first observation to the last
    start_date = data['DATE'].min().normalize()
    end_date = data['DATE'].max().normalize()
    date_range = pd.date_range(start=start_date, end=end_date)
    if verbose:
        print(f"UA data go from {start_date} to {end_date}")

    date_df = pd.DataFrame(np.array(date_range).T, columns=['DATE'])
    date_df['YEAR'] = date_df['DATE'].dt.year
    date_df['MONTH'] = date_df['DATE'].dt.month
    date_df['DAY'] = date_df['DATE'].dt.day
    date_df.drop(['DATE'], axis=1, inplace=True)

    dfs = []

    for name in bin_names:
        new_df = date_df.copy()
        new_df['HGT'] = name
        dfs.append(new_df)

    date_df = pd.concat(dfs).reset_index(drop=True)

    data['YEAR'] = data['DATE'].dt.year
    data['MONTH'] = data['DATE'].dt.month
    data['DAY'] = data['DATE'].dt.day

    # Assign each row a height bin based on the HGT column
    data['HGT_BIN'] = np.clip(data['HGT'], 0, 40000)
    data['HGT_BIN'] = pd.cut(data['HGT'], bins, labels=bin_names)

    # Remove all rows with invalid height (negative, missing, etc)
    data = data.loc[data['HGT_BIN'].notna()]
    if verbose:
        print(f"After assigning height bin: {data.shape}")

    data.drop(['DATETIME', 'DATE', 'HGT'], axis=1, inplace=True)
    data = data[['HGT_BIN', 'YEAR', 'MONTH', 'DAY', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']]
    data.columns = ['HGT', 'YEAR', 'MONTH', 'DAY', 'TEMP_AIR', 'WIND_DIR', 'WIND_SPD']

    # Using a left join ensures every day will exist in the final data
    # If we only want to keep days that have observations change to right join
    data = pd.merge(date_df, data, on=['HGT', 'YEAR', 'MONTH', 'DAY'], how="left" if fill_missing_days else "right")

    if verbose:
        print(f"After merge by date and height: {data.shape}")

    # Discard the time information in the case that there are multiple observations in each day
    data = data.groupby(['HGT', 'YEAR', 'MONTH', 'DAY'], observed=True).mean()
    data = data.reset_index(drop=False)
    data = data.sort_values(['HGT', 'YEAR', 'MONTH', 'DAY']).reset_index(drop=True)

    # Iterate through each variable for each height bin
    for hgt in data['HGT'].unique():
        for col in ["TEMP_AIR", 'WIND_DIR', 'WIND_SPD']:
            # Count missing values before interpolation
            missing_before_interp = data.loc[data['HGT'] == hgt, col].isna().sum()

            # First try filling missing values by using linear interpolation using values from other days at the same height
            data.loc[data['HGT'] == hgt, col] = data.loc[data['HGT'] == hgt, col].interpolate(method='linear')

            # Count missing values after interpolation
            missing_after_interp = data.loc[data['HGT'] == hgt, col].isna().sum()
            filled_by_interp = missing_before_interp - missing_after_interp

            # If values are still missing, use the average of data collected on the same day from other years
            data.loc[data['HGT'] == hgt, col] = \
            data.loc[data['HGT'] == hgt].groupby(['HGT', 'MONTH', 'DAY'], observed=True)[col].transform(
                lambda x: x.fillna(x.mean()))

            # Count missing values after mean imputation
            missing_after_mean_fill = data.loc[data['HGT'] == hgt, col].isna().sum()
            filled_by_mean_fill = missing_after_interp - missing_after_mean_fill

            # Print number of values filled at each step
            if verbose:
                print(f"Height: {hgt}, Column: {col}")
                print(f" - Filled by interpolation: {filled_by_interp}")
                print(f" - Filled by mean of other years: {filled_by_mean_fill}")
                print(f" - Remaining missing: {missing_after_mean_fill}\n")

    data = data.sort_values(['YEAR', 'MONTH', 'DAY', 'HGT']).reset_index(drop=True)

    # Combine day, month, year back into datetime
    data['datetime'] = pd.to_datetime(data[['YEAR', 'MONTH', 'DAY']])
    data.drop(['YEAR', 'MONTH', 'DAY'], axis=1, inplace=True)

    table = data.pivot_table(data, index=['datetime'], columns='HGT', aggfunc="mean")

    new_col_names = []
    col_names = table.columns.values
    for col_name in col_names:
        first = col_name[0]
        second = col_name[1]

        new_col_names.append(f'{first}_{second}')

    table.columns = new_col_names
    table = table.reset_index(drop=False)

    return table


'''
Function which takes in preprocessed upper air dataframe and calculates extra properties
such as wind shear, max wind speed, and max wind shear (in place)
'''
def add_upper_air_conditions(ua_data: pd.DataFrame, verbose = False) -> None:
    wind_cols = ['0K_to_10K', '10K_to_20K', '20K_to_35K']

    # Wind shear calculation taken from Captain Bordeau's script
    if verbose:
        print("Adding wind shear to UA dataset")

    for bottom_col, top_col in zip(wind_cols, wind_cols[1:]):
        mag_top = ua_data['WIND_SPD_'+top_col]
        mag_bottom = ua_data['WIND_SPD_'+bottom_col]

        angle_top = np.radians(ua_data['WIND_DIR_'+top_col])
        angle_bottom = np.radians(ua_data['WIND_DIR_'+bottom_col])

        wind_top_x = mag_top * np.cos(angle_top)
        wind_top_y = mag_top * np.sin(angle_top)

        wind_bottom_x = mag_bottom * np.cos(angle_bottom)
        wind_bottom_y = mag_bottom * np.sin(angle_bottom)

        change_x = wind_top_x - wind_bottom_x
        change_y = wind_top_y - wind_bottom_y

        shear = np.sqrt(change_x**2 + change_y**2)

        ua_data['WIND_SHEAR_'+ top_col] = shear

    # Compute maximum wind speed across all altitude bins
    ua_data['MAX_WIND_SPD'] = ua_data[[f'WIND_SPD_{col}' for col in wind_cols]].max(axis=1)

    # Compute maximum wind shear across all altitude bins
    shear_cols = [f'WIND_SHEAR_{col}' for col in wind_cols[1:]]  # Skip the first layer since shear is calculated for pairs
    ua_data['MAX_WIND_SHEAR'] = ua_data[shear_cols].max(axis=1)

    if verbose:
        print("Added MAX_WIND_SPD and MAX_WIND_SHEAR to UA dataset")


'''
Given a time and location, return a dataframe with the attributes needed for getting a prediction
by getting the latest upper air data and combining it with the Open-Meteo forecast weather data.
'''
def get_prediction_data(prediction_time: datetime, launch_site: LaunchSite, verbose = False) -> pd.DataFrame:
    request_time = datetime.now(timezone.utc)
    predict_ua, _ = ua_scrapper.scrape_UA_data(request_time, launch_site.station_id)
    ua_table = process_ua_data(predict_ua, launch_site.name)

    add_upper_air_conditions(ua_table)

    predict_forecast = forecast_requester.request_forecast(prediction_time, launch_site.latitude, launch_site.longitude)

    df = pd.DataFrame([predict_forecast])
    for col, value in ua_table.items():
        df[col] = value
    df = df.drop(columns=["date", "datetime"], axis=1)
    if verbose:
        print(f"Created prediction data for {prediction_time}")
    return df


def process_prediction_data(df: pd.DataFrame, verbose = False) -> pd.DataFrame:
    cols_to_keep = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
       'precipitation', 'snowfall', 'snow_depth', 'weather_code',
       'pressure_msl', 'surface_pressure', 'cloud_cover', 'cloud_cover_low',
       'cloud_cover_mid', 'cloud_cover_high', 'wind_speed_10m',
       'wind_speed_100m', 'wind_direction_10m', 'wind_direction_100m',
       'wind_gusts_10m', 'TEMP_AIR_0K_to_10K', 'TEMP_AIR_10K_to_20K',
       'TEMP_AIR_20K_to_35K', 'WIND_DIR_0K_to_10K', 'WIND_DIR_10K_to_20K',
       'WIND_DIR_20K_to_35K', 'MAX_WIND_SPD', 'MAX_WIND_SHEAR']

    df = df[cols_to_keep]

    # Detect categorical columns and numerical columns
    cat_cols = df.select_dtypes(include=['object', 'category', 'bool', 'string']).columns.tolist()
    num_cols = df.select_dtypes(include=['number']).columns.tolist()

    # Weather code should be in categorical columns
    cat_cols.append("weather_code")
    num_cols.remove("weather_code")

    # Wind direction needs to be treated separately as an angle
    angle_cols = [col for col in df.columns if "dir" in col.lower()]

    for col in angle_cols:
        num_cols.remove(col)

    if verbose:
        print("Categorical columns:", cat_cols)
        print("Numeric columns:", num_cols)
        print("Angular columns:", angle_cols)

    preprocessor = joblib.load("utils/preprocessor.pkl")

    # Fit and transform the train and test data
    df = preprocessor.transform(df)
    if verbose:
        print("After preprocessing pipeline:")
        print(f"Training data shape: {df.shape}")

    final_feature_names = []
    final_feature_names.extend(num_cols)
    for col in angle_cols:
        final_feature_names.append(f"{col}_sin")
        final_feature_names.append(f"{col}_cos")
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(cat_cols)
    final_feature_names.extend(cat_feature_names)
    if verbose:
        print("Final feature names:", final_feature_names)
    return df


'''
Function for opening UA data from a csv file provided by the weather squadron. 
Used to create the UA dataset for training. Returns a pandas database with all data in the file.
'''
def create_training_data(ua_csv_paths: list, weather_csv_paths) -> pd.DataFrame:
    pass

if __name__ == "__main__":
    prediction_data = get_prediction_data(datetime(2025, 3, 28, 12, 30), LaunchSite.KVBG)
    print(prediction_data.columns)