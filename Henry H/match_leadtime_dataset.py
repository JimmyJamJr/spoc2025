import pandas as pd
from datetime import timedelta

# Read CSV files
merged_df = pd.read_csv("updated_ecwmf-AIFS 0.25_cape.csv")
extra_df = pd.read_csv("/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/Datasets/attempts_launch_combined.csv")
output_file = "merged_ecwmf-AIFS 0.25_cape.csv"

# Convert time columns to datetime objects, rounding to the nearest hour
merged_df['time'] = pd.to_datetime(merged_df['time'], format='%Y-%m-%d %H:%M', errors='coerce').dt.round('H')
extra_df['actualT0'] = pd.to_datetime(extra_df['actualT0'], format='%Y-%m-%dT%H:%M:%S', errors='coerce').dt.round('H')
extra_df['actualScrub'] = pd.to_datetime(extra_df['actualScrub'], format='%Y-%m-%dT%H:%M:%S', errors='coerce').dt.round('H')

# Function to find the closest time
def find_closest_time(target_time, merged_times):
    """Find the closest time in merged_times to the target_time."""
    if len(merged_times) == 0:
        return None
    return min(merged_times, key=lambda x: abs(x - target_time))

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
    
    # Skip rows with 'WR' in Range or 'RANGE CUSTOMER' in resultCause
    if 'WR' in range_value or 'RANGE CUSTOMER' in resultCause:
        continue

    # Skip rows with NaT for both actualT0 and actualScrub
    if pd.isna(actualT0) and pd.isna(actualScrub):
        continue

    # Find the closest rounded time match in merged_df for actualT0 or actualScrub
    merged_times = merged_df['time'].dropna().tolist()  # Remove NaT values

    # Determine which time to use (actualT0 first, then actualScrub)
    if pd.notna(actualT0):
        closest_time = find_closest_time(actualT0, merged_times)
    elif pd.notna(actualScrub):
        closest_time = find_closest_time(actualScrub, merged_times)
    
    # Filter rows where time matches the closest rounded time
    matched_rows = merged_df[merged_df['time'] == closest_time]
    
    # If no match found, skip this row
    if matched_rows.empty:
        continue

    # Debugging: print which row is being matched
    print(f"Matching row from extra_df with time {actualT0 if pd.notna(actualT0) else actualScrub} to matched rows with time {closest_time}")

    # Merge the extra_data_file row with the matched rows
    for _, matched_row in matched_rows.iterrows():
        merged_row = matched_row.copy()  # Create a copy to avoid modifying original

        # Add columns from extra_df
        for col in extra_df.columns:
            merged_row[col] = extra_row[col]  # Add all columns from extra_df

        # Append to the list of merged rows
        merged_rows.append(merged_row)

# Combine merged rows into a final dataframe
final_df = pd.DataFrame(merged_rows)

# Save the final dataframe to CSV
final_df.to_csv(output_file, index=False)
print(f"Merged data saved as: {output_file}")