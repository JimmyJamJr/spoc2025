import pandas as pd
from datetime import datetime, time

# File paths (update if needed)
merged_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/training_set.csv"  # Previously merged dataset
extra_data_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/merged1.csv"  # The third dataset to integrate
output_file = "training_set1.csv"

# Define column names (update these if necessary)
merged_date_col = "date_only"        # Date column in merged dataset
extra_date_col = "Date"          # Date column in extra dataset
time_col_merged = "time_only"          # Time column in merged dataset
time_x_col = "Time (UTC)_x"            # Time to round up (extra dataset)
time_y_col = "Time (UTC)_y"            # Time to round down (extra dataset)
range_col = "Range"                    # Column to be repeated per date
result_num_col = "result_num"          # Column to be included once per date

# Read datasets
merged_df = pd.read_csv(merged_file)
extra_df = pd.read_csv(extra_data_file)

# Convert date columns to datetime.date format
merged_df[merged_date_col] = pd.to_datetime(merged_df[merged_date_col]).dt.date
extra_df[extra_date_col] = pd.to_datetime(extra_df[extra_date_col]).dt.date

# Convert time columns to datetime.time format
merged_df[time_col_merged] = pd.to_datetime(merged_df[time_col_merged], format="%H:%M:%S").dt.time
extra_df[time_x_col] = pd.to_datetime(extra_df[time_x_col], format="%H:%M").dt.time
extra_df[time_y_col] = pd.to_datetime(extra_df[time_y_col], format="%H:%M").dt.time

# Function to find closest rounded up/down times within the same date
def find_closest_times(target_date, target_time, merged_df, round_up=True):
    """Find the closest rounded up or down time for a given date in merged_df."""
    filtered_df = merged_df[merged_df[merged_date_col] == target_date]  # Match the date
    sorted_times = sorted(filtered_df[time_col_merged].unique())
    
    if not sorted_times:  # No times found for this date
        return None

    if round_up:
        return min((t for t in sorted_times if t >= target_time), default=None)
    else:
        return max((t for t in sorted_times if t <= target_time), default=None)

# List to collect filtered rows
filtered_rows = []

# Iterate through extra dataset and filter merged dataset based on time range per date
for _, row in extra_df.iterrows():
    target_date = row[extra_date_col]
    closest_time_down = find_closest_times(target_date, row[time_y_col], merged_df, round_up=False)
    closest_time_up = find_closest_times(target_date, row[time_x_col], merged_df, round_up=True)

    if closest_time_down and closest_time_up:
        # Select rows within the range [closest_time_down, closest_time_up] and matching date
        condition = (
            (merged_df[merged_date_col] == target_date) &  # Ensure same date
            (merged_df[time_col_merged] >= closest_time_down) & 
            (merged_df[time_col_merged] <= closest_time_up)
        )
        filtered_subset = merged_df[condition].copy()

        # Add "Range" column (repeated for each row)
        filtered_subset[range_col] = row[range_col]

        # Add "result_num" column (only once per date)
        if not filtered_subset.empty:
            filtered_subset[result_num_col] = row[result_num_col]  # Assign to all rows
            filtered_subset[result_num_col] = filtered_subset[result_num_col].where(
                filtered_subset.index == filtered_subset.index.min(), None
            )  # Keep only the first instance, set others to None

        filtered_rows.append(filtered_subset)

# Combine filtered rows into a single DataFrame
filtered_df = pd.concat(filtered_rows, ignore_index=True) if filtered_rows else pd.DataFrame()

# Sort final dataset by date and time
filtered_df = filtered_df.sort_values(by=[merged_date_col, time_col_merged])

# Save the filtered dataset
filtered_df.to_csv(output_file, index=False)

print(f"Filtered dataset saved as: {output_file}")