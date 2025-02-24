#This script will convert open-meteo csv files to the units and titles used in 
#the merged1 and launch_weather_combined_actual datasets





import csv

# Define the mapping of old titles to new titles
title_mapping = {
    "time": "Time (UTC+3)",
    "temperature_2m (°C)": "Air Temp (C)",
    "dew_point_2m (°C)": "Dew Point (C)",
    "precipitation (mm)": "Precip (in)",
    "rain (mm)": "Rain (in)",
    "showers (mm)": "Showers (in)",
    "snowfall (mm)": "Snowfall (in)",
    "cloud_cover (%)": "Cloud Cover",
    "cloud_cover_low (%)": "Cloud Cover1",
    "cloud_cover_mid (%)": "Cloud Cover2",
    "cloud_cover_high (%)": "Cloud Cover3",
    "wind_direction_10m (°)": "Wind Direction 10m",
    "wind_direction_80m (°)": "Wind Direction 80m",
    "wind_direction_120m (°)": "Wind Direction 120m",
    "wind_direction_180m (°)": "Wind Direction 180m",
    "wind_speed_10m (km/h)": "Wind Speed 10m (Knots)",
    "wind_speed_80m (km/h)": "Wind Speed 80m (Knots)",
    "wind_speed_120m (km/h)": "Wind Speed 120m (Knots)",
    "wind_speed_180m (km/h)": "Wind Speed 180m (Knots)",
    "wind_gusts_10m (km/h)": "Wind Gust Speed 10m (Knots)",
    "temperature_80m (°C)": "Air Temp 80m (C)",
    "temperature_120m (°C)": "Air Temp 120m (C)",
    "temperature_180m (°C)": "Air Temp 180m (C)"
}

# Define conversion functions for specific columns
def convert_kmh_to_knots(kmh):
    """Convert km/h to knots"""
    return float(kmh) * 0.539957 if kmh else ""
def convert_percentage_to_oktas(percentage):
    """Convert cloud cover percentage to oktas (0-8 scale)"""
    return round(float(percentage) * 8 / 100) if percentage else ""
def convert_mm_to_inches(mm):
    """Convert mm to inches"""
    return float(mm) * 0.0393701 if mm else ""

# Define columns that need conversion (using new titles)
unit_conversion = {
    "Wind Speed 10m (Knots)": convert_kmh_to_knots,
    "Wind Speed 80m (Knots)": convert_kmh_to_knots,
    "Wind Speed 120m (Knots)": convert_kmh_to_knots,
    "Wind Speed 180m (Knots)": convert_kmh_to_knots,
    "wind_gust_10m (km/h)": convert_kmh_to_knots,
    "cloud_cover (%)": convert_percentage_to_oktas,
    "cloud_cover_low (%)": convert_percentage_to_oktas,
    "cloud_cover_mid (%)": convert_percentage_to_oktas,
    "cloud_cover_high (%)": convert_percentage_to_oktas,
    "precipitation (mm)": convert_mm_to_inches,
    "rain (mm)": convert_mm_to_inches,
    "showers (mm)": convert_mm_to_inches,
    "snowfall (mm)": convert_mm_to_inches,
}

# Read the CSV, modify the 4th row, apply conversions, and save to a new file
def modify_csv_and_convert(input_file, output_file):
    with open(input_file, mode='r', newline='', encoding='utf-8') as infile:
        reader = list(csv.reader(infile))  # Read entire file into a list

        if len(reader) < 4:  # Ensure there are at least 4 rows
            print("Error: CSV file does not have at least 4 rows.")
            return

        # Modify the 4th row (index 3)
        reader[3] = [title_mapping.get(title, title) for title in reader[3]]

        # Find indices of columns that need conversion
        column_indices = {i: unit_conversion[new_title] for i, new_title in enumerate(reader[3]) if new_title in unit_conversion}

        # Convert values in columns below row 4 (starting from index 4)
        for row in reader[4:]:
            for col_index, convert_func in column_indices.items():
                if col_index < len(row):  # Avoid index errors
                    try:
                        row[col_index] = str(convert_func(row[col_index]))  # Apply conversion
                    except ValueError:
                        pass  # Ignore conversion errors for non-numeric values

    # Write the modified data to a new CSV file
    with open(output_file, mode='w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerows(reader)

    print(f"Modified CSV saved as: {output_file}")

import os

script_dir = os.path.dirname(os.path.abspath(__file__))  # Get script directory
file_path = os.path.join(script_dir, "unmatched_historical_forecast_cape_canaveral_may2020.csv")

modify_csv_and_convert(file_path, "matched_historical_forecast_cape_canaveral_may2020.csv")

