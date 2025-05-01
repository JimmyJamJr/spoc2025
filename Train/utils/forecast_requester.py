from datetime import datetime
from retry_requests import retry
import openmeteo_requests
import requests_cache
import pandas as pd


def request_forecast(forecast_time, latitude, longitude):
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    print(f"Getting Open-Meteo weather forecast at lat={latitude}, lon={longitude} for {forecast_time}")

    date_str = forecast_time.strftime("%Y-%m-%d")

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m',
                   'apparent_temperature', 'precipitation', 'rain', 'snowfall',
                   'snow_depth', 'weather_code', 'pressure_msl', 'surface_pressure',
                   'cloud_cover', 'cloud_cover_low', 'cloud_cover_mid', 'cloud_cover_high',
                   'et0_fao_evapotranspiration', 'vapour_pressure_deficit',
                   'wind_speed_10m', 'wind_speed_100m', 'wind_direction_10m',
                   'wind_direction_100m', 'wind_gusts_10m', 'soil_temperature_0_to_7cm',
                   'soil_temperature_7_to_28cm', 'soil_temperature_28_to_100cm',
                   'soil_temperature_100_to_255cm', 'soil_moisture_0_to_7cm',
                   'soil_moisture_7_to_28cm', 'soil_moisture_28_to_100cm',
                   'soil_moisture_100_to_255cm'],
        "start_date": date_str,
        "end_date": date_str
    }

    try:
        responses = openmeteo.weather_api(url, params=params)
    except Exception as e:
        raise Exception(f"Error receiving forecast from server: {e}")

    if not responses or len(responses) == 0:
        raise Exception("No response received from the server.")

    response = responses[0]
    print(f"Received forecast for lat={response.Latitude()}, lon={response.Longitude()}")

    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    hourly_relative_humidity_2m = hourly.Variables(1).ValuesAsNumpy()
    hourly_dew_point_2m = hourly.Variables(2).ValuesAsNumpy()
    hourly_apparent_temperature = hourly.Variables(3).ValuesAsNumpy()
    hourly_precipitation = hourly.Variables(4).ValuesAsNumpy()
    hourly_rain = hourly.Variables(5).ValuesAsNumpy()
    hourly_snowfall = hourly.Variables(6).ValuesAsNumpy()
    hourly_snow_depth = hourly.Variables(7).ValuesAsNumpy()
    hourly_weather_code = hourly.Variables(8).ValuesAsNumpy()
    hourly_pressure_msl = hourly.Variables(9).ValuesAsNumpy()
    hourly_surface_pressure = hourly.Variables(10).ValuesAsNumpy()
    hourly_cloud_cover = hourly.Variables(11).ValuesAsNumpy()
    hourly_cloud_cover_low = hourly.Variables(12).ValuesAsNumpy()
    hourly_cloud_cover_mid = hourly.Variables(13).ValuesAsNumpy()
    hourly_cloud_cover_high = hourly.Variables(14).ValuesAsNumpy()
    hourly_et0_fao_evapotranspiration = hourly.Variables(15).ValuesAsNumpy()
    hourly_vapour_pressure_deficit = hourly.Variables(16).ValuesAsNumpy()
    hourly_wind_speed_10m = hourly.Variables(17).ValuesAsNumpy()
    hourly_wind_speed_100m = hourly.Variables(18).ValuesAsNumpy()
    hourly_wind_direction_10m = hourly.Variables(19).ValuesAsNumpy()
    hourly_wind_direction_100m = hourly.Variables(20).ValuesAsNumpy()
    hourly_wind_gusts_10m = hourly.Variables(21).ValuesAsNumpy()
    hourly_soil_temperature_0_to_7cm = hourly.Variables(22).ValuesAsNumpy()
    hourly_soil_temperature_7_to_28cm = hourly.Variables(23).ValuesAsNumpy()
    hourly_soil_temperature_28_to_100cm = hourly.Variables(24).ValuesAsNumpy()
    hourly_soil_temperature_100_to_255cm = hourly.Variables(25).ValuesAsNumpy()
    hourly_soil_moisture_0_to_7cm = hourly.Variables(26).ValuesAsNumpy()
    hourly_soil_moisture_7_to_28cm = hourly.Variables(27).ValuesAsNumpy()
    hourly_soil_moisture_28_to_100cm = hourly.Variables(28).ValuesAsNumpy()
    hourly_soil_moisture_100_to_255cm = hourly.Variables(29).ValuesAsNumpy()

    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "temperature_2m": hourly_temperature_2m,
        "relative_humidity_2m": hourly_relative_humidity_2m,
        "dew_point_2m": hourly_dew_point_2m,
        "apparent_temperature": hourly_apparent_temperature,
        "precipitation": hourly_precipitation,
        "rain": hourly_rain,
        "snowfall": hourly_snowfall,
        "snow_depth": hourly_snow_depth,
        "weather_code": hourly_weather_code,
        "pressure_msl": hourly_pressure_msl,
        "surface_pressure": hourly_surface_pressure,
        "cloud_cover": hourly_cloud_cover,
        "cloud_cover_low": hourly_cloud_cover_low,
        "cloud_cover_mid": hourly_cloud_cover_mid,
        "cloud_cover_high": hourly_cloud_cover_high,
        "et0_fao_evapotranspiration": hourly_et0_fao_evapotranspiration,
        "vapour_pressure_deficit": hourly_vapour_pressure_deficit,
        "wind_speed_10m": hourly_wind_speed_10m,
        "wind_speed_100m": hourly_wind_speed_100m,
        "wind_direction_10m": hourly_wind_direction_10m,
        "wind_direction_100m": hourly_wind_direction_100m,
        "wind_gusts_10m": hourly_wind_gusts_10m,
        "soil_temperature_0_to_7cm": hourly_soil_temperature_0_to_7cm,
        "soil_temperature_7_to_28cm": hourly_soil_temperature_7_to_28cm,
        "soil_temperature_28_to_100cm": hourly_soil_temperature_28_to_100cm,
        "soil_temperature_100_to_255cm": hourly_soil_temperature_100_to_255cm,
        "soil_moisture_0_to_7cm": hourly_soil_moisture_0_to_7cm,
        "soil_moisture_7_to_28cm": hourly_soil_moisture_7_to_28cm,
        "soil_moisture_28_to_100cm": hourly_soil_moisture_28_to_100cm,
        "soil_moisture_100_to_255cm": hourly_soil_moisture_100_to_255cm
    }

    # Create the DataFrame and display it
    df = pd.DataFrame(data=hourly_data)
    # pd.set_option('display.max_columns', None)
    # print(hourly_dataframe.head(10))

    target_time = pd.Timestamp(forecast_time)
    if target_time.tzinfo is None:
        target_time = target_time.tz_localize('UTC')
    else:
        target_time = target_time.tz_convert('UTC')

    # # Find the row whose date is closest to the target time
    # closest_index = (hourly_dataframe['date'] - target_time).abs().idxmin()
    # closest_row = hourly_dataframe.loc[closest_index]

    # Convert the date column to integer timestamps (nanoseconds since epoch)
    df = df.copy()
    df['ts'] = df['date'].astype('int64')
    target_ts = target_time.value

    # Find the lower and upper bounds
    lower_df = df[df['ts'] <= target_ts]
    upper_df = df[df['ts'] >= target_ts]

    # If target_time is outside the range, return the closest available row
    if lower_df.empty:
        return df.iloc[0]
    if upper_df.empty:
        return df.iloc[-1]

    # Get the row right before and right after the forecast time
    lower_row = lower_df.iloc[-1]
    upper_row = upper_df.iloc[0]

    # If the forecast time exactly matches a row, return it
    if lower_row['ts'] == upper_row['ts']:
        print("Forecast for the exact time request is found")
        return lower_row.drop('ts')
    else:
        print("No forecast for the exact time requested, using interpolation")

    # Calculate interpolation fraction between the two timestamps
    fraction = (target_ts - lower_row['ts']) / (upper_row['ts'] - lower_row['ts'])

    # Interpolate each numeric value
    interpolated = {}
    interpolated['date'] = target_time
    for col in df.columns:
        if col in ['date', 'ts']:
            continue
        # Linear interpolation: value = lower + fraction*(upper - lower)
        if col == 'weather_code':
            if fraction < 0.5:
                interpolated[col] = lower_row[col]
            else:
                interpolated[col] = upper_row[col]
        else:
            interpolated[col] = lower_row[col] + fraction * (upper_row[col] - lower_row[col])

    return pd.Series(interpolated)


if __name__ == "__main__":
    forecast = request_forecast(datetime(2025, 3, 30, 11, 00), 42.8339, -10.8214)
    print(forecast)