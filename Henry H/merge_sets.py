import pandas as pd

# Load the dataset (the one where duplicates need to be removed)
df = pd.read_csv("merged_ecwmf-AIFS 0.25_vand.csv")

# Remove duplicate rows
# Remove duplicates based on specific columns
df_cleaned = df[~df.duplicated(subset=['time'], keep=False)]

# Save the cleaned dataset
df_cleaned.to_csv("merged_ecwmf-AIFS 0.25_vand1.csv", index=False)

print("Duplicate rows removed and cleaned data saved.")

