import pandas as pd
import os

# Load dataset
file_path = "merged.csv"  # Ensure correct file name

# Check if file exists
if not os.path.exists(file_path):
    print(f"Error: File '{file_path}' NOT found. Check the file name and directory.")
    exit()

# Load dataset
df = pd.read_csv(file_path)

# Display available columns
print("Available columns in dataset:", df.columns.tolist())

# Define weights for each weather variable
WEIGHTS = {
    "Wind Speed": 0.15,
    "Wind Gust Speed": 0.15,
    "Thunderstorm": 0.40,
    "Cloud Ceiling": 0.10,
    "Temperature": 0.05,
    "Precipitation": 0.20,
}

# Define acceptable safety limits
SAFE_LIMITS = {
    "Wind Speed": 30,
    "Wind Gust Speed": 35,
    "Thunderstorm": 0,  # No thunderstorms allowed
    "Cloud Ceiling": 4500,
    "Temperature": (0, 40),
    "Precipitation": 0.1,
}

# Function to clean column names
def find_column_name(possible_names):
    for name in possible_names:
        for col in df.columns:
            if name.lower() in col.lower():  # Case-insensitive match
                return col
    return None  # No match found

# Map dataset column names dynamically
column_mapping = {
    "Wind Speed": find_column_name(["Wind Speed", "Wind Velocity"]),
    "Wind Gust Speed": find_column_name(["Wind Gust", "Max Wind Gust"]),
    "Thunderstorm": find_column_name(["Thunderstorm", "Storms"]),
    "Cloud Ceiling": find_column_name(["Cloud Ceiling", "Ceiling Height"]),
    "Temperature": find_column_name(["Temperature", "Air Temp"]),
    "Precipitation": find_column_name(["Precipitation", "Rainfall", "Precip"]),
}

# Ensure we found all necessary columns
missing_columns = [key for key, value in column_mapping.items() if value is None]

if missing_columns:
    print(f"Warning: Missing columns in dataset: {missing_columns}. Some calculations may be affected.")

# Convert relevant columns to numeric
for key, col_name in column_mapping.items():
    if col_name:
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")  # Convert, replacing errors with NaN

# Function to calculate launch probability
def calculate_launch_probability(row):
    score = 1.0  # Start at 100% success probability

    for var, weight in WEIGHTS.items():
        col_name = column_mapping[var]  # Get the correct column name
        if col_name and col_name in row:
            value = row[col_name]

            # Handle missing or invalid data
            if pd.isnull(value):  # If value is NaN (missing), ignore this factor
                continue

            # Ensure value is numeric before comparison
            if isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    continue  # Skip if conversion fails

            # Check limits
            limit = SAFE_LIMITS[var]
            if isinstance(limit, tuple):  # Range-based limits (temperature)
                if not (limit[0] <= value <= limit[1]):
                    score -= weight
            else:  # Single value limits
                if value > limit:  # Unsafe condition
                    score -= weight

    return max(0, min(score, 1)) * 100  # Ensure score is between 0-100%

# Apply function to dataset
df["Launch Probability (%)"] = df.apply(calculate_launch_probability, axis=1)

# Save results
output_file = "launch_probabilities.csv"
df.to_csv(output_file, index=False)

# Show first few results
print("\nLaunch Probability Calculations:")
print(df[[col for col in column_mapping.values() if col] + ["Launch Probability (%)"]].head())

print(f"\nResults saved to: {output_file}")
