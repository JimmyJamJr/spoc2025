import pandas as pd

# File names (update if needed)
file1 = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/filtered_hf_cape_canaveral_2018plus.csv"
file2 = "/Users/assception/Desktop/SPACEFORCE RESEARCH/spoc2025/filtered_hf_vandenburg_2018plus.csv"
output_file = "test_set.csv"

# Read the datasets
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# Ensure correct column names (update these if different)
date_col = "date_only"
time_col = "time_only"

# Combine 'date' and 'time' into a single 'datetime' column
for df in [df1, df2]:
    df["datetime"] = pd.to_datetime(df[date_col] + " " + df[time_col])

# Merge the datasets
merged_df = pd.concat([df1, df2], ignore_index=True)

# Sort by 'datetime' in chronological order
merged_df = merged_df.sort_values(by="datetime")

# Save the merged dataset
merged_df.to_csv(output_file, index=False)

print(f"Merged dataset saved as: {output_file}")
