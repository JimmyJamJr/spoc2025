import pandas as pd

# Define file names
dates_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/Separate Data Sets Code/ER_data.csv"  # File containing the valid dates
data_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/cape_canaveral_2002-2024.csv"    # File containing the dataset to filter
output_file = "training_cape_canaveral.csv"  # Output file after filtering

# Read the dates file
dates_df = pd.read_csv(dates_file, parse_dates=["Date"])  # Ensure "date" column is in datetime format

# Read the data file
data_df = pd.read_csv(data_file, parse_dates=["date"])  # Ensure "date" column is in datetime format

# Split the "date" column into separate "date" and "time" columns
data_df["time"] = data_df["date"].dt.time  # Extract time
data_df["date"] = data_df["date"].dt.date  # Extract date

# Filter data file to include only rows where the "date" column matches the dates in dates_df
filtered_df = data_df[data_df["date"].isin(dates_df["date"])]

# Save the filtered data to a new CSV file
filtered_df.to_csv(output_file, index=False, encoding="utf-8")

print(f"Filtered data saved to: {output_file}")