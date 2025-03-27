import requests
import re
import pandas as pd
from bs4 import BeautifulSoup
from enum import Enum
from datetime import datetime, timedelta
import time


class StationID(Enum):
    KVBG = 72393
    KXMR = 74794


def scrape_UA_data(request_time, station_id):
    # Round the datetime to the nearest hour
    def round_to_nearest_hour(dt):
        dt_truncated = dt.replace(minute=0, second=0, microsecond=0)
        if dt.minute >= 30:
            return dt_truncated + timedelta(hours=1)
        return dt_truncated

    # Round request time to nearest hour
    request_time = round_to_nearest_hour(request_time)

    # Extract the time components from request_time
    year = request_time.strftime("%Y")   # 4-digit year
    month = request_time.strftime("%m")  # 2-digit month
    day = request_time.strftime("%d")    # 2-digit day
    hour = request_time.strftime("%H")   # 2-digit hour

    station = station_id.value
    url = f"https://weather.uwyo.edu/cgi-bin/sounding?region=naconf&TYPE=TEXT%3ALIST&YEAR={year}&MONTH={month}&FROM={day}00&TO={day}{hour}&STNM={station}"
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
    data_block = pre_blocks[-2]
    meta_block = pre_blocks[-1]

    if data_block and meta_block:
        text_data = data_block.get_text()

        # Split the text into individual lines, remove the --- lines,
        # Gather the data lines and non-data lines
        lines = text_data.splitlines()
        cleaned_lines = [line.strip() for line in lines if line.strip() and set(line.strip()) != {"-"}]
        data_rows = [line for line in cleaned_lines if re.match(r'^\d', line)]
        non_data_rows = [line for line in cleaned_lines if not re.match(r'^\d', line)]

        # Get column names from first row
        columns = non_data_rows[0].split()
        # Get data from data rows
        data = [row.split() for row in data_rows]

        # Create the DataFrame and convert numeric values from str to numeric
        df = pd.DataFrame(data, columns=columns)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna().reset_index(drop=True)

        # Get the observation time
        text_meta = meta_block.get_text()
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
    else:
        raise Exception("Data not found on the website")

if __name__ == "__main__":
    request_time = datetime.now()
    df, observation_time = scrape_UA_data(request_time, StationID.KVBG)
    print(f"Observation time: {observation_time}")
    print(df.head(10))