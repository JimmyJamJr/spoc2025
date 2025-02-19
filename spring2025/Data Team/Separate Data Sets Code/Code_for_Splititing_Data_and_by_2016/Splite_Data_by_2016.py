import pandas as pd

def split_excel_by_columns(file_path, sheet_name, range_column, date_column, er_before_output, er_after_output, wr_before_output, wr_after_output):
    # Read the Excel file
    df = pd.read_excel(file_path, sheet_name=sheet_name, dtype={range_column: str, date_column: str})
    
    # Ensure the required columns exist
    if range_column not in df.columns or date_column not in df.columns:
        print(f"Error: Columns '{range_column}' or '{date_column}' not found in the sheet '{sheet_name}'")
        return
    
    # Convert date column to extract year
    df["Year"] = df[date_column].str[:4].astype(float)
    
    # Split data based on 'Range' column values
    df_er = df[df[range_column] == "ER"]
    df_wr = df[df[range_column] == "WR"]
    
    # Split further based on year (before 2016 and 2016 & after)
    df_er_before = df_er[df_er["Year"] < 2016]
    df_er_after = df_er[df_er["Year"] >= 2016]
    df_wr_before = df_wr[df_wr["Year"] < 2016]
    df_wr_after = df_wr[df_wr["Year"] >= 2016]
    
    # Save to CSV files
    df_er_before.to_csv(er_before_output, index=False)
    df_er_after.to_csv(er_after_output, index=False)
    df_wr_before.to_csv(wr_before_output, index=False)
    df_wr_after.to_csv(wr_after_output, index=False)
    
    print(f"Data successfully split and saved to {er_before_output}, {er_after_output}, {wr_before_output}, and {wr_after_output}")

# Example usage
file_path = "merged1copy.xlsx"  # Excel file path
sheet_name = "merged1"  # Sheet name
range_column = "Range"  # Column containing 'ER' and 'WR'
date_column = "countdownStart"  # Column containing date values
er_before_output = "ER_Before_2016.csv"
er_after_output = "ER_After_2016.csv"
wr_before_output = "WR_Before_2016.csv"
wr_after_output = "WR_After_2016.csv"

split_excel_by_columns(file_path, sheet_name, range_column, date_column, er_before_output, er_after_output, wr_before_output, wr_after_output)
