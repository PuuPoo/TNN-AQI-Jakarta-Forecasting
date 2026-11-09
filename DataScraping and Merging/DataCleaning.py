import pandas as pd


regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


#Checking if there is null values
def containNull(path, regions, pathFinal):
    for region in regions:
        df = pd.read_csv(f"{path}{region}_master_table_data.csv")
        
        # Filter rows where ANY column has a null value
        null_rows = df[df.isna().any(axis=1)]
        
        if not null_rows.empty:
            print(f"Found nulls in: {region}.csv ({len(null_rows)} affected rows)")
            
            # Loop through the affected rows to pinpoint the timestamp and columns
            for rowNumber, data in null_rows.iterrows():
                # Change 'time' below to match your actual timestamp column name if it's different (e.g., 'timestamp', 'date')
                timestamp = data['time'] if 'time' in df.columns else f"Row Index {rowNumber}"
                
                # Find which specific columns are null in this row
                missing_cols = data[data.isna()].index.tolist()
                
                print(f"Timestamp: {timestamp} -> Missing in columns: {missing_cols}")
        else:
            print(f"(No nulls): {region}.csv")
            for i in range (len(regions)):
                df.to_csv(f"{pathFinal}{regions[i]}_master_data_cleaned.csv", index=False)



#Filling the empty values with mean (Found the only the missing value is Boundary Layer Height)
def fillNullBLH(path, regions, pathFinal):
    for i in range (len(regions)):
        df = pd.read_csv(f"{path}{regions[i]}_master_table_data.csv")

        #Gets the column and convert it into datetime object that pandas can use
        df['time'] = pd.to_datetime(df['time'])

        #Finds the numerical number 1-12 and uses it as the baseline for the months
        df['month'] = df['time'].dt.month

        #Finds the numerical number 0-23 and uses it as the basefline for the hours (24 hour format)
        df['hour'] = df['time'].dt.hour

        print(df.head())


        #Reset index makes it so the hour and month don't become indexes and instead are columns
        medianBoundaryLayerHeight = df.groupby(['month', 'hour'])['boundary_layer_height'].median().reset_index()



        #Renames the column into the temporary blh_median_profile in the same df of medianBoundaryLayerHeight
        medianBoundaryLayerHeight.rename(columns={'boundary_layer_height': 'blh_median_profile'}, inplace=True)




        #Merges the 2 dataframes together with the original being on the left
        df = pd.merge(df, medianBoundaryLayerHeight, on=['month', 'hour'], how='left')



        #Checks the missing values, if there is change that missing value to the one contained in the column blh_median_profile
        df['boundary_layer_height'] = df['boundary_layer_height'].fillna(df['blh_median_profile'])




        #Drop the unneeded columns after the filling in is done
        df.drop(columns=['month', 'hour', 'blh_median_profile'], inplace=True)  


        df.to_csv(f"{pathFinal}{regions[i]}_master_data_cleaned.csv", index=False)






#Checks if the master data table has null values in Training
containNull("CSV Training Data Folders/masterDataRaw/", regions)

#Fills the null values of BLH in Training
fillNullBLH("CSV Training Data Folders/masterDataRaw/", regions, "CSV Training Data Folders/masterDataCleaned/")


#Checks if the master data table has null values in Validation
<<<<<<< HEAD
containNull("CSV Validation Data Folders/masterDataRaw/", regions, "CSV Validation Data Folders/masterDataCleaned/")

#Checks if the master data table has null values in Testing
containNull("CSV Testing Data Folders/masterDataRaw/", regions, "CSV Testing Data Folders/masterDataCleaned/")
=======
containNull("CSV Validation Data Folders/masterDataRaw/", regions, "CSV Validation Data Folders/masterDataCleaned/")
>>>>>>> ae4cd671282a4185f96102a70759b0076d541b1d
