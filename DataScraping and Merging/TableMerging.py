import pandas as pd
'''

#Merge Jakarta Tables of AQI and Other Features from CSV
dfAQI = pd.read_csv("CSV Training Data Folders/openMeteoRaw/jakarta_other_features.csv")
dfOther = pd.read_csv("CSV Training Data Folders/openMeteoRaw/jakarta_air_quality_index_features.csv")

df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")

df.to_csv("CSV Training Data Folders/openMeteoMergedData/jakarta_openMeteo.csv", index=False)



#-----------------------------------------------------------------------------------------------

#Merge Bogor Tables of AQI and Other Features from CSV
dfAQI = pd.read_csv("CSV Training Data Folders/openMeteoRaw/bogor_other_features.csv")
dfOther = pd.read_csv("CSV Training Data Folders/openMeteoRaw/bogor_air_quality_index_features.csv")

df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")

df.to_csv("CSV Training Data Folders/openMeteoMergedData/bogor_openMeteo.csv", index=False)



#-----------------------------------------------------------------------------------------------


#Merge Bogor Tables of AQI and Other Features from CSV
dfAQI = pd.read_csv("CSV Training Data Folders/openMeteoRaw/depok_other_features.csv")
dfOther = pd.read_csv("CSV Training Data Folders/openMeteoRaw/depok_air_quality_index_features.csv")

df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")

df.to_csv("CSV Training Data Folders/openMeteoMergedData/depok_openMeteo.csv", index=False)




#-----------------------------------------------------------------------------------------------


#Merge Bogor Tables of AQI and Other Features from CSV
dfAQI = pd.read_csv("CSV Training Data Folders/openMeteoRaw/tangerang_other_features.csv")
dfOther = pd.read_csv("CSV Training Data Folders/openMeteoRaw/tangerang_air_quality_index_features.csv")

df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")

df.to_csv("CSV Training Data Folders/openMeteoMergedData/tangerang_openMeteo.csv", index=False)




#-----------------------------------------------------------------------------------------------


#Merge Bogor Tables of AQI and Other Features from CSV
dfAQI = pd.read_csv("CSV Training Data Folders/openMeteoRaw/bekasi_other_features.csv")
dfOther = pd.read_csv("CSV Training Data Folders/openMeteoRaw/bekasi_air_quality_index_features.csv")

df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")

df.to_csv("CSV Training Data Folders/openMeteoMergedData/bekasi_openMeteo.csv", index=False)

'''


#-----------------------------------------------------------------------------------------------

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]

for region in regions:
    dfopenMeteoRaw = pd.read_csv(f"CSV Training Data Folders/openMeteoMergedData/{region}_openMeteo.csv")
    dfNASAFIRMSRaw = pd.read_csv("CSV Training Data Folders/NASAFirmsRaw/jabodetabek_anomalies.csv")

    df = pd.merge(dfopenMeteoRaw, dfNASAFIRMSRaw, on = "time", how = "inner")

    print(df.head())

    df.to_csv(f"CSV Training Data Folders/masterDataRaw/{region}_master_table_data.csv", index=False)

    



