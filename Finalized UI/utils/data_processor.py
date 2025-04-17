import pandas as pd
import numpy as np

import joblib
from ray import state

from utils import ua_scrapper, forecast_requester, transformer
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


# # Function to convert wind direction in degrees to sine and cosine components.
# def angle_transform(X):
#     # X is assumed to be a 2D numpy array with shape (n_samples, 1)
#     radians = np.deg2rad(X.astype(float))
#     sin_component = np.sin(radians)
#     cos_component = np.cos(radians)
#     # Concatenate the sine and cosine features along the second axis.
#     return np.hstack([sin_component, cos_component])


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
    data = data[to_keep].copy()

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
def get_prediction_data(prediction_time: datetime, station_name, station_num, lat, lon, verbose = False, adversary = False) -> pd.DataFrame:
    request_time = datetime.now(timezone.utc)
    if not adversary:
        predict_ua, _ = ua_scrapper.scrape_UA_data(request_time, station_num)
        ua_table = process_ua_data(predict_ua, station_name)
    else:
        predict_ua = ua_scrapper.estimate_UA_data(request_time, station_num)
        ua_table = predict_ua[0]

    add_upper_air_conditions(ua_table)

    predict_forecast = forecast_requester.request_forecast(prediction_time, lat, lon)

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


def process_launch_data(launch_file, expand_delay_and_scrub=True, verbose=False):
    launch_df = pd.read_csv(launch_file)

    if verbose:
        print(f"Launches before processing: {launch_df.shape}")

    # Remove unneeded columns
    launch_df = launch_df[["Range", "windowOpen", "scheduledT0", "adjustedT0", "actualT0", "actualScrub", "windowClose", "result", "resultCause"]]
    # Remove rows with missing results
    launch_df = launch_df[launch_df["result"].notna()]
    # Remove landings
    launch_df = launch_df[launch_df['result'] != 'LANDING ON TIME']
    # Remove scrubs due to non-weather factors
    launch_df = launch_df[~((launch_df['result'] == "SCRUB") & (launch_df['resultCause'] != "WEATHER"))]
    launch_df = launch_df.reset_index(drop=True)
    if verbose:
        print(f"Launches after removals: {launch_df.shape}")

    # Add result_num
    def result_num(row):
        if row['result'] == 'LAUNCH ON TIME':
            return 1
        elif row['result'] == 'LAUNCH FOLLOWING DELAY':
            if row['resultCause'] != 'WEATHER':
                return 1
            else:
                return 0
        elif row['result'] == 'SCRUB':
            return 0
        else:
            return None

    launch_df['result_num'] = launch_df.apply(result_num, axis = 1)

    # Convert all datetime cols into datetime objects
    for col in ["windowOpen", "scheduledT0", "adjustedT0", "actualT0", "actualScrub", "windowClose"]:
        launch_df[col] = pd.to_datetime(launch_df[col], format='%Y-%m-%dT%H:%M:%S', errors='coerce')

    # If expand delay and scrubs options enabled, add hourly no-go launches
    if expand_delay_and_scrub:
        if verbose:
            print("Before expansion: ", launch_df.shape)
        value_counts = launch_df["result"].value_counts()
        scrub_cnt = value_counts.get("SCRUB", 0)
        delay_cnt = value_counts.get("LAUNCH FOLLOWING DELAY", 0)
        if verbose:
            print(f"scrub count: {scrub_cnt}, delay count: {delay_cnt}")

        expanded_rows = []

        for i, row in launch_df.iterrows():

            if pd.isna(row['windowClose']):
                new_row = row.copy()
                new_row['datetime'] = row['scheduledT0']
                expanded_rows.append(new_row)

            elif row['result'] == 'SCRUB':
                times = pd.date_range(start=row['scheduledT0'], end=row['windowClose'], freq='h')
                for hour in times:
                    new_row = row.copy()
                    new_row['datetime'] = hour
                    new_row['result_num'] = 0
                    expanded_rows.append(new_row)

            elif row['result'] == 'LAUNCH FOLLOWING DELAY' and row['resultCause'] == 'WEATHER':
                launch_time = row['scheduledT0'] if pd.isna(row['actualT0']) else row['actualT0']

                times = pd.date_range(start=row['scheduledT0'], end=launch_time, freq='h')[:-1]

                for hour in times:
                    new_row = row.copy()
                    new_row['datetime'] = hour
                    new_row['result_num'] = 0
                    expanded_rows.append(new_row)
                last_row = row.copy()
                last_row['datetime'] = launch_time
                last_row['result_num'] = 1
                expanded_rows.append(last_row)

            else:
                new_row = row.copy()
                new_row['datetime'] = row['scheduledT0']
                expanded_rows.append(new_row)


        expanded_df = pd.DataFrame(expanded_rows)
        expanded_df = expanded_df.reset_index(drop=True)
        if verbose:
            print("After expansion: ", expanded_df.shape)

        # Make sure all launches in the original df are in the expanded
        missing = launch_df[~launch_df['scheduledT0'].isin(expanded_df['scheduledT0'])]
        if verbose:
            print("Missing: ", len(missing))

        launch_df = expanded_df

    start_date = launch_df['datetime'].min().normalize()
    end_date = launch_df['datetime'].max().normalize()
    if verbose:
        print(f"Launch data go from {start_date} to {end_date}")

    # Move datetime to the left of the columns
    cols = launch_df.columns.tolist()
    launch_df = launch_df[[cols[-1]] + cols[:-1]]
    return launch_df

def process_weather_data(historical_file, forecast_file, verbose = False):
    # Read in the historical weather and forecast data
    weather_df = pd.read_csv(historical_file)
    forecast_df = pd.read_csv(forecast_file)

    # Combine date and time into datetime for both datasets
    weather_df.insert(0, "datetime", pd.to_datetime(weather_df['date_only'] + ' ' + weather_df['time_only'], format='%Y-%m-%d %H:%M:%S'))
    weather_df.drop(['date_only', 'time_only'], axis=1, inplace=True)
    # forecast_df.insert(0, "datetime", pd.to_datetime(forecast_df["date"], format='%Y-%m-%dT%H:%M'))

    if "date" in forecast_df.columns:
        forecast_df.insert(0, "datetime", pd.to_datetime(forecast_df["date"]))
        forecast_df.drop(['date'], axis=1, inplace=True)
    elif "time" in forecast_df.columns:
        forecast_df.insert(0, "datetime", pd.to_datetime(forecast_df["time"]))
        forecast_df.drop(['time'], axis=1, inplace=True)
    else:
        print("ERROR: No time column in forecast data")


    # Sort forecast df by datetime
    forecast_df.sort_values(by='datetime', inplace=True)

    # Remove units for the forecasted data column names
    forecast_df.columns = [col_name.split(" ")[0] for col_name in forecast_df.columns]

    # # to keep
    # to_keep = ["datetime", "temperature_2m", "wind_gusts_10m", "cloud_cover", "cloud_cover_low", "cloud_cover_high", "cloud_cover_mid", "relative_humidity_2m", "weather_code", "pressure_msl"]

    # Only keep the weather columns that exist in both the forecasted and historical data
    common_cols = forecast_df.columns.intersection(weather_df.columns)
    if verbose:
        print(f"Cols that exist in weather and historical data: {common_cols}")
    weather_df = weather_df[common_cols]
    forecast_df = forecast_df[common_cols]

    # weather_df = weather_df[to_keep]
    # forecast_df = forecast_df[to_keep]

    # Check the start and end date of both the weather and launch data
    start_date = weather_df['datetime'].min().normalize()
    end_date = weather_df['datetime'].max().normalize()
    if verbose:
        print(f"Weather data go from {start_date} to {end_date}")
    start_date = forecast_df['datetime'].min().normalize()
    end_date = forecast_df['datetime'].max().normalize()
    if verbose:
        print(f"Forecast data go from {start_date} to {end_date}")

    return weather_df, forecast_df


'''
Function for opening UA data from a csv file provided by the weather squadron. 
Used to create the UA dataset for training. Returns a pandas database with all data in the file.
'''
def create_training_data(ua_csv_paths: list,
                         weather_csv_paths: list,
                         forecast_csv_paths: list,
                         launch_csv: str,
                         verbose = False,
                         train_ua_lead = 1,
                         test_ua_lead = 1,
                         out_file_prefix = ""):
    # Read launch csv
    launch_df = process_launch_data(launch_csv)

    # Separate eastern and western launches
    launch_er_df = launch_df[launch_df['Range'] == 'ER'].copy()
    launch_wr_df = launch_df[launch_df['Range'] == 'WR'].copy()
    launch_er_df.reset_index(drop=True, inplace=True)
    launch_wr_df.reset_index(drop=True, inplace=True)

    start_date = launch_er_df['datetime'].min().normalize()
    end_date = launch_er_df['datetime'].max().normalize()
    if verbose:
        print(f"West launch data go from {start_date} to {end_date}")

    start_date = launch_er_df['datetime'].min().normalize()
    end_date = launch_er_df['datetime'].max().normalize()
    if verbose:
        print(f"East launch data go from {start_date} to {end_date}")

    # Read weather historical and forecast data
    # Read in open-medio weather data
    if verbose:
        print(f"Process weather and historical weather data for ER")
    weather_er_df, forecast_er_df = process_weather_data(
        historical_file=weather_csv_paths[1],
        forecast_file=forecast_csv_paths[1])
    if verbose:
        print(f"Process weather and historical weather data for WR")
    weather_wr_df, forecast_wr_df = process_weather_data(
        historical_file=weather_csv_paths[0],
        forecast_file=forecast_csv_paths[0])

    # Read in ua data
    ua_er_df = pd.read_csv(ua_csv_paths[1], skiprows=7)
    ua_wr_df = pd.read_csv(ua_csv_paths[0], skiprows=7)

    ua_er_df = process_ua_data(ua_er_df, fill_missing_days=True)
    ua_wr_df = process_ua_data(ua_wr_df, fill_missing_days=True)

    # Calculate additional attributes such as wind shear from UA data (in place)
    add_upper_air_conditions(ua_er_df)
    add_upper_air_conditions(ua_wr_df)

    # Remove all launches outside of ua time range
    er_ua_start = ua_er_df['datetime'].min().normalize()
    er_ua_end = ua_er_df['datetime'].max().normalize()
    mask = (launch_er_df['datetime'] >= er_ua_start) & (launch_er_df['datetime'] <= er_ua_end)
    launch_er_df = launch_er_df.loc[mask]
    wr_ua_start = ua_wr_df['datetime'].min().normalize()
    wr_ua_end = ua_wr_df['datetime'].max().normalize()
    mask = (launch_wr_df['datetime'] >= wr_ua_start) & (launch_wr_df['datetime'] <= wr_ua_end)
    launch_wr_df = launch_wr_df.loc[mask]

    # Sort all dfs by datetime
    for df in [launch_er_df, launch_wr_df, weather_er_df, weather_wr_df, ua_er_df, ua_wr_df]:
        df.sort_values("datetime", inplace=True)
        df.reset_index(drop=True, inplace=True)

    # Merge launch with weather data to form the training set
    wr_train_df = pd.merge_asof(launch_wr_df, weather_wr_df, on="datetime", by=None, direction="nearest")
    er_train_df = pd.merge_asof(launch_er_df, weather_er_df, on="datetime", by=None, direction="nearest")

    # For test set, first remove all launches outside of forecast data range, then merge with launch
    er_forecast_start = forecast_er_df['datetime'].min()
    er_forecast_end = forecast_er_df['datetime'].max()
    mask = (launch_er_df['datetime'] >= er_forecast_start) & (launch_er_df['datetime'] <= er_forecast_end)
    launch_er_df = launch_er_df.loc[mask]

    wr_forecast_start = forecast_wr_df['datetime'].min()
    wr_forecast_end = forecast_wr_df['datetime'].max()
    mask = (launch_wr_df['datetime'] >= wr_forecast_start) & (launch_wr_df['datetime'] <= wr_forecast_end)
    launch_wr_df = launch_wr_df.loc[mask]

    wr_test_df = pd.merge_asof(launch_wr_df, forecast_wr_df, on="datetime", by=None, direction="nearest")
    er_test_df = pd.merge_asof(launch_er_df, forecast_er_df, on="datetime", by=None, direction="nearest")

    # Merge launch with ua data with a certain forecast lead time to create the test set
    wr_train_df['prev_date'] = wr_train_df['datetime'] - pd.Timedelta(days=train_ua_lead)
    er_train_df['prev_date'] = er_train_df['datetime'] - pd.Timedelta(days=train_ua_lead)
    wr_train_df = pd.merge_asof(wr_train_df, ua_wr_df, left_on='prev_date', right_on='datetime', direction='backward',
                                suffixes=('', '_ua'))
    er_train_df = pd.merge_asof(er_train_df, ua_er_df, left_on='prev_date', right_on='datetime', direction='backward',
                                suffixes=('', '_ua'))
    train_df = pd.concat([wr_train_df, er_train_df]).sort_values(["Range", "datetime"], ignore_index=True)
    train_df.drop(["prev_date", "datetime_ua"], axis=1, inplace=True)
    if verbose:
        print(f"After merge between launch and ua: {train_df.shape}")

    wr_test_df['prev_date'] = wr_test_df['datetime'] - pd.Timedelta(days=test_ua_lead)
    er_test_df['prev_date'] = er_test_df['datetime'] - pd.Timedelta(days=test_ua_lead)
    er_test_df = pd.merge_asof(er_test_df, ua_er_df, left_on='prev_date', right_on='datetime', direction='backward',
                               suffixes=('', '_ua'))
    wr_test_df = pd.merge_asof(wr_test_df, ua_wr_df, left_on='prev_date', right_on='datetime', direction='backward',
                               suffixes=('', '_ua'))
    test_df = pd.concat([wr_test_df, er_test_df]).sort_values(["Range", "datetime"], ignore_index=True)
    test_df.drop(["prev_date", "datetime_ua"], axis=1, inplace=True)

    if out_file_prefix != "":
        # Save the combined train/test dfs to file
        train_df.to_csv(f'{out_file_prefix}_train.csv', index=False)
        test_df.to_csv(f'{out_file_prefix}_test.csv', index=False)

    # Print out some info about the final combined df
    if verbose:
        print(f"Final combined cols: {train_df.columns.values}")
        train_nogo_count = (train_df['result_num'] == 0).sum()
        print(f"no-go count in train set: {train_nogo_count}")
        test_nogo_count = (test_df['result_num'] == 0).sum()
        print(f"no-go count in test set: {test_nogo_count}")

        print(f"Final train set shape: {train_df.shape}")
        print(f"Final test set shape: {test_df.shape}")

    return train_df, test_df


if __name__ == "__main__":
    train, test = create_training_data(
        ua_csv_paths=["../../Datasets/SAR_14171_UA_KVBG.csv", "../../Datasets/SAR_14171_UA_KXMR.csv"],
        weather_csv_paths=["../../Datasets/allparams_vandenburg_1988-2024.csv", "../../Datasets/allparams_cape_canaveral_1988-2024.csv"],
        forecast_csv_paths=["../../Datasets/meteo_forecast_vanden.csv", "../../Datasets/meteo_forecast_cape.csv"],
        launch_csv="../../Datasets/attempts_launch_combined.csv",
        verbose=False,
        train_ua_lead=1,
        test_ua_lead=1,
        out_file_prefix=""
    )

    print(train.head(10))