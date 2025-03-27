import pandas as pd
import numpy as np

import ua_scrapper
import forecast_requester

from datetime import datetime
from enum import Enum

class LaunchSite(Enum):
    KVBG = (72393, 34.7483, -120.5182)
    KXMR = (74794, 28.396837, -80.605659)

    def __init__(self, station_id, latitude, longitude):
        self.station_id = station_id
        self.latitude = latitude
        self.longitude = longitude


''' 
Function which takes in raw upper air data in the form of a dataframe (either from military source or wyoming)
and creates a dataframe which contains binned UA data.
'''
def process_ua_data(data: pd.DataFrame, location_name: str = "", fill_missing_days = True, verbose = False) -> pd.DataFrame:
    bins = [0, 10000, 20000, np.inf]
    bin_names = ['0K_to_10K', '10K_to_20K', '20K_to_35K']

    print(f"Processing UA data for: {location_name}")

    # Keep only the columns we need from the data
    to_keep = ['DATETIME', 'HGT', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']
    data = data[to_keep]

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

    print(f"After parsing datetime: {data.shape}")

    # Create a new df that has one row for each day from the first observation to the last
    start_date = data['DATE'].min().normalize()
    end_date = data['DATE'].max().normalize()
    date_range = pd.date_range(start=start_date, end=end_date)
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
    print(f"After assigning height bin: {data.shape}")

    data.drop(['DATETIME', 'DATE', 'HGT'], axis=1, inplace=True)
    data = data[['HGT_BIN', 'YEAR', 'MONTH', 'DAY', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']]
    data.columns = ['HGT', 'YEAR', 'MONTH', 'DAY', 'TEMP_AIR', 'WIND_DIR', 'WIND_SPD']

    # Using a left join ensures every day will exist in the final data
    # If we only want to keep days that have observations change to right join
    data = pd.merge(date_df, data, on=['HGT', 'YEAR', 'MONTH', 'DAY'], how="left" if fill_missing_days else "right")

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
def add_upper_air_conditions(ua_data: pd.DataFrame) -> None:
    wind_cols = ['0K_to_10K', '10K_to_20K', '20K_to_35K']

    # Wind shear calculation taken from Captain Bordeau's script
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

    print("Added MAX_WIND_SPD and MAX_WIND_SHEAR to UA dataset")


'''
Given a time and location, return a dataframe with the attributes needed for getting a prediction
by getting the latest upper air data and combining it with the Open-Meteo forecast weather data.
'''
def get_prediction_data(prediction_time: datetime, launch_site: LaunchSite) -> pd.DataFrame:
    request_time = datetime.now()
    predict_ua, _ = ua_scrapper.scrape_UA_data(request_time, launch_site.station_id)
    ua_table = process_ua_data(predict_ua, launch_site.name)

    print(ua_table.head(10))

    add_upper_air_conditions(ua_table)

    predict_forecast = forecast_requester.request_forecast(prediction_time, launch_site.latitude, launch_site.longitude)

    df = pd.DataFrame([predict_forecast])
    for col, value in ua_table.items():
        df[col] = value
    df = df.drop(columns=["date", "datetime"], axis=1)
    print(f"Created prediction data for {prediction_time}")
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