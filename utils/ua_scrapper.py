import requests
import re
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta, timezone
import time

from utils import data_processor

"""
Given a <pre> block containing UA data, extract the data and return a DataFrame.
"""
def parse_data_block(pre_block):
    text_data = pre_block.get_text()
    # Split into lines and remove empty lines or lines that are just dashes
    lines = text_data.splitlines()
    cleaned_lines = [line.strip() for line in lines if line.strip() and set(line.strip()) != {"-"}]

    # Separate data rows (those that start with a digit) from header rows
    data_rows = [line for line in cleaned_lines if re.match(r'^\d', line)]
    non_data_rows = [line for line in cleaned_lines if not re.match(r'^\d', line)]

    # Assume the first non-data row holds the column headers (e.g., "PRES HGHT TEMP ...")
    columns = non_data_rows[0].split()

    # Split each data row into individual values
    data = [row.split() for row in data_rows]

    # Create DataFrame and convert columns to numeric (non-convertible become NaN)
    df = pd.DataFrame(data, columns=columns)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    return df


def scrape_UA_data(request_time, station):
    # Round the datetime to the nearest hour
    def round_to_nearest_hour(dt):
        dt_truncated = dt.replace(minute=0, second=0, microsecond=0)
        if dt.minute >= 30:
            return dt_truncated + timedelta(hours=1)
        return dt_truncated

    # Round request time to nearest hour
    request_time = round_to_nearest_hour(request_time)
    prev_day = request_time - timedelta(days=1)

    if prev_day.month != request_time.month:
        # Month boundary: only pull today's sounding
        from_param = f"{request_time.day:02d}00"
        to_param = f"{request_time.day:02d}{request_time.hour:02d}"
        year = request_time.year
        month = request_time.month
    else:
        # Same month: full 24 h window
        from_param = f"{prev_day.day:02d}00"
        to_param = f"{request_time.day:02d}{request_time.hour:02d}"
        year = request_time.year
        month = request_time.month

    url = (
        "https://weather.uwyo.edu/cgi-bin/sounding"
        f"?region=naconf&TYPE=TEXT%3ALIST"
        f"&YEAR={year}&MONTH={month:02d}"
        f"&FROM={from_param}&TO={to_param}"
        f"&STNM={station}"
    )
    print(f"URL: {url}")

    busy_message = "Sorry, the server is too busy to process your request."
    retry_delay = 1
    while True:
        response = requests.get(url, verify=False)
        if busy_message in response.text:
            print(f"UA server busy. Retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)
        else:
            break

    # response = requests.get(url, verify=False)
    #
    # # Check if the server is busy
    # if busy_message in response.text:
    #     raise Exception("[UA Scrapper] Server busy.")

    soup = BeautifulSoup(response.text, 'html.parser')

    # Response should have pairs of "pre" blocks where each pair is (UA data, metadata)
    pre_blocks = soup.find_all("pre")
    # Error out if format incorrect
    if len(pre_blocks) % 2 != 0:
        raise Exception("[UA Scrapper] Invalid website format, data or metadata block missing")

    # Use the last pre block (latest observation)
    last_data_block = pre_blocks[-2]
    candidate_df = parse_data_block(last_data_block)

    # Check if the candidate has any HGHT values > 20000.
    if candidate_df['HGHT'].max() < 20000:
        if len(pre_blocks) >= 4:
            print("Using previous observation because HGHT values are too low in the latest observation.")
            chosen_data_block = pre_blocks[-4]
            chosen_meta_block = pre_blocks[-3]
            candidate_df = parse_data_block(chosen_data_block)
            # If even the previous block doesn't have valid HGHT values, then error out.
            if candidate_df['HGHT'].max() < 20000:
                raise Exception("[UA Scrapper] No valid data block found with HGHT values over 20000.")
        else:
            raise Exception("[UA Scrapper] Not enough observations with valid data.")
    else:
        # Otherwise, use the latest pair.
        chosen_data_block = pre_blocks[-2]
        chosen_meta_block = pre_blocks[-1]

    df = candidate_df

    # Get the observation time
    text_meta = chosen_meta_block.get_text()
    match = re.search(r'Observation time:\s*(.+)', text_meta)
    if match:
        observation_time_str = match.group(1).strip().split()[0]  # Grabs the first token if there are extra words
        observation_time = datetime.strptime(observation_time_str, "%d%m%y/%H%M")
    else:
        raise Exception("[UA Scrapper] Observation time not found in the station information block.")

    df.columns = ["PRESS", "HGT", "TEMP_AIR", "TEMP_DEWPT", "RELH", "MIXR", "WIND_LVL_DIR", "WIND_LVL_SPD", "THTA", "THTE", "THTV"]
    df = df[['HGT', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']]
    df.insert(0, "DATETIME", observation_time)

    return df, observation_time


def estimate_UA_data(request_time, historical_csv):
    ua_df = pd.read_csv(historical_csv, skiprows=7)
    print("UA: ", ua_df.head(10))
    ua_df.rename(columns={'YYYYMMDDHHmmss': 'DATETIME'}, inplace=True)
    columns_to_keep = ['DATETIME', 'HGT', 'TEMP_AIR', 'WIND_LVL_DIR', 'WIND_LVL_SPD']
    ua_df = ua_df[columns_to_keep]
    ua_df = data_processor.process_ua_data(ua_df, historical_csv, True, True)

    data_processor.add_upper_air_conditions(ua_df, True)

    # Extract month and day from the request_time
    target_month = request_time.month
    target_day = request_time.day

    # Filter historical ua for the same day of the month
    matching_rows = ua_df[(ua_df['datetime'].dt.month == target_month) & (ua_df['datetime'].dt.day == target_day)]

    if matching_rows.empty:
        print(f"No data available for {request_time.strftime('%Y-%m-%d')}")
        return None

    # Calculate the mean for all numeric columns.
    averages = matching_rows.mean(numeric_only=True)
    variances = matching_rows.var(numeric_only=True)

    # Create a new DataFrame row that uses the request_time for the datetime column.
    result = averages.to_frame().T
    result.insert(0, 'datetime', request_time.strftime('%Y-%m-%d %H:%M:%S'))

    variance_row = variances.to_frame().T
    return result, variance_row


if __name__ == "__main__":
    request_time = datetime.now(timezone.utc)
    # df, observation_time = scrape_UA_data(request_time, 74794)
    # print(f"Observation time: {observation_time}")
    # print(df.head(10))
    estimated, var = estimate_UA_data(request_time, "../../Datasets/ICAO_ZLJQ_UA_Data.csv")
    print(estimated)
    print(var)