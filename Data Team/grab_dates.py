import pandas as pd

# List of (data file, corresponding dates file) pairs
file_pairs = [
    ("/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/cape_canaveral_2002-2024.csv",
     "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/Separate Data Sets Code/ER_data.csv"),
    
    ("/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/vandenburg_2002-2024.csv",
     "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/Separate Data Sets Code/WR_data.csv"),
    
    ("/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/hf_cape_canaveral_2018plus.csv",
     "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/Separate Data Sets Code/ER_After_2016.csv"),
    
    ("/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/hf_vandenburg_2018plus.csv",
     "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/spring2025/Data Team/Separate Data Sets Code/WR_After_2016.csv")
]

# Process each pair of (data file, dates file)
for data_file, dates_file in file_pairs:
    # Read the dates file
    dates_df = pd.read_csv(dates_file, parse_dates=["Date"])  # Ensure "Date" column is in datetime format
    dates_df["Date"] = pd.to_datetime(dates_df["Date"])  # Convert explicitly to datetime

    # Read the data file
    data_df = pd.read_csv(data_file, parse_dates=["date_only"])  # Ensure "date_only" column is in datetime format
    data_df["date_only"] = pd.to_datetime(data_df["date_only"])  # Convert explicitly to datetime

    # Filter data file to include only rows where "date_only" matches "Date"
    filtered_df = data_df[data_df["date_only"].isin(dates_df["Date"])]

    # Generate output file name dynamically
    output_file = f"filtered_{data_file.split('/')[-1]}"  # Prefix "filtered_" to the original filename

    # Save the filtered data to a new CSV file
    filtered_df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"Filtered data saved to: {output_file}")
