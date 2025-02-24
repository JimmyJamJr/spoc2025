import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import tkinter as tk
from tkinter import ttk

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Define API endpoint and query parameters
url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude": 42.8339,
    "longitude": -10.8214,
    "hourly": [
        "weather_code", "wind_direction_10m", "wind_speed_10m", "wind_gusts_10m",
        "visibility", "temperature_2m", "cloud_cover"
    ],
    "daily": ["weather_code"],
    "timezone": "auto"
}

# Fetch data from Open-Meteo API
try:
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
except Exception as e:
    print(f"API request failed: {e}")
    exit()

# Process hourly data
hourly = response.Hourly()
hourly_data = {
    "date": pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    )
}

for i, variable in enumerate(params["hourly"]):
    hourly_data[variable] = hourly.Variables(i).ValuesAsNumpy()

hourly_dataframe = pd.DataFrame(data=hourly_data)

# Process daily data
daily = response.Daily()
daily_data = {
    "date": pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s", utc=True),
        end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
        freq="D",
        inclusive="left"
    )
}

daily_data["weather_code"] = daily.Variables(0).ValuesAsNumpy()
daily_dataframe = pd.DataFrame(data=daily_data)

# --- Tkinter GUI for Displaying Data ---

def populate_treeview(treeview, dataframe):
    treeview.delete(*treeview.get_children())  # Clear existing data
    treeview["columns"] = list(dataframe.columns)
    treeview["show"] = "headings"

    for column in dataframe.columns:
        treeview.heading(column, text=column)
        treeview.column(column, width=150)

    for _, row in dataframe.iterrows():
        treeview.insert("", "end", values=list(row))

root = tk.Tk()
root.title("Weather Forecast Widget")

# Create a Frame for the Treeview with a Scrollbar
frame = ttk.Frame(root)
frame.pack(fill="both", expand=True, padx=10, pady=10)

# Add a vertical scrollbar
scrollbar = ttk.Scrollbar(frame, orient="vertical")
scrollbar.pack(side="right", fill="y")

# Create Treeview widget
treeview = ttk.Treeview(frame, height=15, yscrollcommand=scrollbar.set)
treeview.pack(fill="both", expand=True)

scrollbar.config(command=treeview.yview)

# Populate Treeview with selected columns
filtered_columns = [
    "date", "weather_code", "wind_direction_10m", "wind_speed_10m",
    "wind_gusts_10m", "visibility", "temperature_2m", "cloud_cover"
]
filtered_dataframe = hourly_dataframe[filtered_columns]
populate_treeview(treeview, filtered_dataframe)

# Exit Button
exit_button = ttk.Button(root, text="Exit", command=root.destroy)
exit_button.pack(pady=10)

root.mainloop()

