import pandas as pd

def split_excel_by_columns(file_path, sheet_name, range_column, date_column, er_output, wr_output, early_output, late_output):
    # Read the Excel file
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    # Ensure the required columns exist
    if range_column not in df.columns or date_column not in df.columns:
        print(f"Error: Columns '{range_column}' or '{date_column}' not found in the sheet '{sheet_name}'")
        return
    
    # Split data based on 'Range' column values
    df_er = df[df[range_column] == "ER"]
    df_wr = df[df[range_column] == "WR"]
    
    # Extract year from 'countdownStart' column and convert to integer
    df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
    df['Year'] = df[date_column].dt.year
    
    # Split data based on year (before 2016 and 2016 & after)
    df_early = df[df['Year'] < 2016]
    df_late = df[df['Year'] >= 2016]
    
    # Save to CSV files
    df_er.to_csv(er_output, index=False)
    df_wr.to_csv(wr_output, index=False)
    df_early.to_csv(early_output, index=False)
    df_late.to_csv(late_output, index=False)
    
    print(f"Data successfully split and saved to {er_output}, {wr_output}, {early_output}, and {late_output}")

# Example usage
file_path = "merged1copy.xlsx"  # Excel file path
sheet_name = "merged1"  # Sheet name
range_column = "Range"  # Column containing 'ER' and 'WR'
date_column = "countdownStart"  # Column containing date values
er_output = "ER_data.csv"
wr_output = "WR_data.csv"
early_output = "Early_data.csv"
late_output = "Late_data.csv"

split_excel_by_columns(file_path, sheet_name, range_column, date_column, er_output, wr_output, early_output, late_output)
