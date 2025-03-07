import pandas as pd
from datetime import datetime, time

# File paths (update if needed)
merged_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/Datasets/local_datasets/test_set_wLeadtimes_ER.csv"  # Previously merged dataset
extra_data_file = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/Datasets/attempts_launch_combined.csv"  # The third dataset to integrate
output_file = "test_set_wLeadtimes_ER.csv"

# Read CSV files
merged_df = pd.read_csv(merged_file)
extra_df = pd.read_csv(extra_data_file)

# Convert time columns to datetime objects, rounding to the nearest hour
merged_df['time'] = pd.to_datetime(merged_df['time'], format='%Y-%m-%d %H:%M', errors='coerce').dt.round('H')

# Convert actualT0 and actualScrub to datetime objects, rounding to the nearest hour
extra_df['actualT0'] = pd.to_datetime(extra_df['actualT0'], format='%Y-%m-%dT%H:%M:%S', errors='coerce').dt.round('H')
extra_df['actualScrub'] = pd.to_datetime(extra_df['actualScrub'], format='%Y-%m-%dT%H:%M:%S', errors='coerce').dt.round('H')

# Function to find the closest time from the merged dataframe
def find_closest_time(target_time, merged_times):
    """Find the closest time in merged_times to the target_time, rounded to the nearest hour."""
    
    # Ensure merged_times is not empty
    if not merged_times:
        return None, None

    # Find closest rounded times up and down
    closest_time_up = min(merged_times, key=lambda x: abs(x - target_time) if x >= target_time else timedelta.max)
    closest_time_down = min(merged_times, key=lambda x: abs(x - target_time) if x <= target_time else timedelta.max)
    
    return closest_time_up, closest_time_down

# Prepare lists to collect merged rows
merged_rows = []

# Debugging: print initial dataset shapes
print(f"Initial merged_df rows: {len(merged_df)}")
print(f"Initial extra_df rows: {len(extra_df)}")

# Loop through each row in the extra dataset
for _, extra_row in extra_df.iterrows():
    actualT0 = extra_row['actualT0']
    actualScrub = extra_row['actualScrub']
    range_value = str(extra_row['Range'])  # Convert to string to avoid TypeError
    resultCause = str(extra_row['resultCause'])  # Convert to string to avoid TypeError
    
    # Debugging: print current extra_row and values of important columns
    print(f"Processing extra_row with actualT0: {actualT0}, actualScrub: {actualScrub}, Range: {range_value}, resultCause: {resultCause}")

    # Skip rows with 'WR' in Range or 'RANGE CUSTOMER' in resultCause
    if 'WR' in range_value or 'RANGE CUSTOMER' in resultCause:
        print("Skipping row due to 'WR' in Range or 'RANGE CUSTOMER' in resultCause")
        continue

    # Skip rows with NaT for both actualT0 and actualScrub
    if pd.isna(actualT0) and pd.isna(actualScrub):
        print("Skipping row due to NaT in both actualT0 and actualScrub")
        continue

    # Find the closest rounded time match in merged_df for actualT0 or actualScrub
    merged_times = merged_df['time'].dropna().tolist()  # Remove NaT values
    
    # Debugging: print merged_times length
    print(f"Found {len(merged_times)} valid times in merged_df")

    # Skip if merged_times is empty
    if not merged_times:
        print("Skipping row due to empty merged_times")
        continue

    # Determine which time to use (actualT0 first, then actualScrub)
    if pd.notna(actualT0):
        closest_time_up, closest_time_down = find_closest_time(actualT0, merged_times)
    elif pd.notna(actualScrub):
        closest_time_up, closest_time_down = find_closest_time(actualScrub, merged_times)
    
    # Debugging: print closest times found
    print(f"Closest time up: {closest_time_up}, closest time down: {closest_time_down}")

    # Filter rows where time is within the closest rounded range (up or down)
    matched_rows = merged_df[(merged_df['time'] == closest_time_up) | (merged_df['time'] == closest_time_down)]
    
    # Debugging: print matched rows found
    print(f"Found {len(matched_rows)} matched rows")

    # Skip if no match found
    if matched_rows.empty:
        print("No matched rows found, skipping this extra_row")
        continue

    # Merge the extra_data_file row with the matched rows
    for _, matched_row in matched_rows.iterrows():
        merged_row = matched_row.copy()  # Create a copy to avoid modifying original

        # Add columns from extra_df
        merged_row['Range'] = range_value
        merged_row['result_num'] = extra_row['result_num']  # Assuming there's a result_num column in extra_df

        # Append to the list of merged rows
        merged_rows.append(merged_row)

# Combine merged rows into a final dataframe
final_df = pd.DataFrame(merged_rows)

# Debugging: print final_df length
print(f"Final merged dataframe rows: {len(final_df)}")

# Save the final dataframe to CSV
final_df.to_csv(output_file, index=False)

print(f"Merged data saved as: {output_file}")