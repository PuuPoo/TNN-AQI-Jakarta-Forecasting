import pandas as pd

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]

for region in regions:
    df = pd.read_csv(f"CSV Training Data Folders/masterDataRaw/{region}_master_table_data.csv")
    
    # Filter rows where ANY column has a null value
    null_rows = df[df.isna().any(axis=1)]
    
    if not null_rows.empty:
        print(f"Found nulls in: {region}.csv ({len(null_rows)} affected rows)")
        
        # Loop through the affected rows to pinpoint the timestamp and columns
        for idx, row in null_rows.iterrows():
            # Change 'time' below to match your actual timestamp column name if it's different (e.g., 'timestamp', 'date')
            timestamp = row['time'] if 'time' in df.columns else f"Row Index {idx}"
            
            # Find which specific columns are null in this row
            missing_cols = row[row.isna()].index.tolist()
            
            print(f"Timestamp: {timestamp} -> Missing in columns: {missing_cols}")
    else:
        print(f"(No nulls): {region}.csv")


