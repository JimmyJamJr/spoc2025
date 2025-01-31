import pandas as pd

# Load the Excel file
file_path = "attempts_launch_combined.xlsx"  # Update with your file path
sheet_name = "attempts"  # Update if needed

# Read the Excel file
df = pd.read_excel(file_path, sheet_name=sheet_name, dtype=str)  # Read everything as string to prevent errors

# Define the phrases to keep
phrases_to_keep = ["LAUNCH ON TIME", "WEATHER"]

# Keep rows where ANY cell contains one of the phrases
filtered_df = df[df.apply(lambda row: row.astype(str).str.contains('|'.join(phrases_to_keep), na=False).any(), axis=1)]

# Save the filtered data to a new file
output_file = "attempts_launch_combined_weather_vs_non.xlsx"
filtered_df.to_excel(output_file, index=False)

print(f"Filtered file saved as {output_file}")
