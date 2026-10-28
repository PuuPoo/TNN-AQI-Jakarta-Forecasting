import pandas as pd

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


#Merge each Tables of AQI and Other Features from CSV
for region in regions:
    dfAQI = pd.read_csv(f"CSV Training Data Folders/openMeteoRaw/{region}_other_features.csv")
    dfOther = pd.read_csv(f"CSV Training Data Folders/openMeteoRaw/{region}_air_quality_index_features.csv")
    df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")
    df.to_csv(f"CSV Training Data Folders/openMeteoMergedData/{region}_openMeteo.csv", index=False)
    print(df.head())


#-----------------------------------------------------------------------------------------------

'''
#Merges the NASA data with the raw data from openmeteo
for region in regions:
    dfopenMeteoRaw = pd.read_csv(f"CSV Training Data Folders/openMeteoMergedData/{region}_openMeteo.csv")
    dfNASAFIRMSRaw = pd.read_csv("CSV Training Data Folders/NASAFirmsRaw/jabodetabek_anomalies.csv")

    df = pd.merge(dfopenMeteoRaw, dfNASAFIRMSRaw, on = "time", how = "inner")


    df.to_csv(f"CSV Training Data Folders/masterDataRaw/{region}_master_table_data.csv", index=False)
'''
    



