import pandas as pd

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


#Merge each Tables of AQI and Other Features from CSV

def mergeTableOpenMeteo(path, regions, pathFinal):
    for region in regions:
        dfAQI = pd.read_csv(f"{path}{region}_other_features.csv")
        dfOther = pd.read_csv(f"{path}{region}_air_quality_index_features.csv")
        df = pd.merge(dfOther, dfAQI, on = "time", how = "inner")
        df.to_csv(f"{pathFinal}{region}_openMeteo.csv", index=False)
        print(df.head())


#-----------------------------------------------------------------------------------------------


#Merges the NASA data with the raw data from openmeteo
def mergeTableMaster(pathMeteo, pathNasa, regions, pathFinal):
    for region in regions:
        dfopenMeteoRaw = pd.read_csv(f"{pathMeteo}{region}_openMeteo.csv")
        dfNASAFIRMSRaw = pd.read_csv(f"{pathNasa}jabodetabek_anomalies.csv")

        df = pd.merge(dfopenMeteoRaw, dfNASAFIRMSRaw, on = "time", how = "inner")


        df.to_csv(f"{pathFinal}{region}_master_table_data.csv", index=False)






# Getting Data
if __name__ == "__main__":

    #Training merging openMeteo
    mergeTableOpenMeteo("CSV Training Data Folders/openMeteoRaw/", regions, "CSV Training Data Folders/openMeteoMergedData/")

    #Training Merging master table (Nasa and openMeteo)
    mergeTableMaster("CSV Training Data Folders/openMeteoMergedData/", "CSV Training Data Folders/NASAFirmsRaw/jabodetabek_anomalies.csv", regions, "CSV Training Data Folders/masterDataRaw/")



    #Validation merging openMeteo
    mergeTableOpenMeteo("CSV Validation Data Folders/openMeteoRaw/", regions, "CSV Validation Data Folders/openMeteoMergedData/")

    #Validation Merging master table (Nasa and openMeteo)
    mergeTableMaster("CSV Validation Data Folders/openMeteoMergedData/", "CSV Validation Data Folders/NASAFirmsRaw/jabodetabek_anomalies.csv", regions, "CSV Validation Data Folders/masterDataRaw/")



    #Testing merging openMeteo
    mergeTableOpenMeteo("CSV Testing Data Folders/openMeteoRaw/", regions, "CSV Testing Data Folders/openMeteoMergedData/")

    #Testing Merging master table (Nasa and openMeteo)
    mergeTableMaster("CSV Testing Data Folders/openMeteoMergedData/", "CSV Testing Data Folders/NASAFirmsRaw/jabodetabek_anomalies.csv", regions, "CSV Testing Data Folders/masterDataRaw/")
