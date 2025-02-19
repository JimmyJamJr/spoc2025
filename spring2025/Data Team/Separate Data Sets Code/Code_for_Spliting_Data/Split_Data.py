import pandas as pd

def split_excel_by_column(file_path, sheet_name, column_name, er_output, wr_output):
    # Read the Excel file
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    # Ensure the column exists
    if column_name not in df.columns:
        print(f"Error: Column '{column_name}' not found in the sheet '{sheet_name}'")
        return
    
    # Split data based on the column values
    df_er = df[df[column_name] == "ER"]
    df_wr = df[df[column_name] == "WR"]
    
    # Save to CSV files
    df_er.to_csv(er_output, index=False)
    df_wr.to_csv(wr_output, index=False)
    
    print(f"Data successfully split and saved to {er_output} and {wr_output}")

# Example usage
file_path = "merged1copy.xlsx"  # Excel file path
sheet_name = "merged1"  # Sheet name
column_name = "Range"  # Column containing 'ER' and 'WR'
er_output = "ER_data.csv"
wr_output = "WR_data.csv"

split_excel_by_column(file_path, sheet_name, column_name, er_output, wr_output)
