import pandas as pd

file_path = "attempts_launch_combined.xlsx"  # Update with your actual file path

# Get all sheet names
sheet_names = pd.ExcelFile(file_path).sheet_names
print("Available sheet names:", sheet_names)
