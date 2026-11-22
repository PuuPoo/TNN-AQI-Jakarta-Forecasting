import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib

#Initialize the scaler
robustScaler = RobustScaler()
aqiScaler = RobustScaler()

#All the data columns in our csv file
dataColumns = [
    'pm10', 'pm2_5', 'ozone', 'nitrogen_dioxide', 'carbon_monoxide', 'sulphur_dioxide',
    'uv_index', 'relative_humidity_2m', 'boundary_layer_height', 'temperature_2m', 'wind_u', 'wind_v', 
    'fire_count', 'total_frp'
    ]

aqiColumns = [
    "pm10", "pm2_5", "ozone", "nitrogen_dioxide", "carbon_monoxide", "sulphur_dioxide",
]




regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]




# Fit scalers once on training data so validation/testing don't leak or overwrite
def fitScalers(path, regions):
    trainFrames = []
    for i in range(len(regions)):
        df = pd.read_csv(f"{path}{regions[i]}_master_data_cleaned.csv")
        trainFrames.append(df)

    combinedTrainDF = pd.concat(trainFrames, ignore_index=True)
    robustScaler.fit(combinedTrainDF[dataColumns])
    aqiScaler.fit(combinedTrainDF[aqiColumns])

    joblib.dump(robustScaler, "robustScaler.joblib")
    joblib.dump(aqiScaler, "aqiScaler.joblib")




#loop through each one 
def dataProcess(path, regions, pathFinal):
    for i in range (len(regions)):
        df = pd.read_csv(f"{path}{regions[i]}_master_data_cleaned.csv")

        #Process the data with the already-fitted scaler
        ScaledFeatures = robustScaler.transform(df[dataColumns])

        #Save the data in a dataframe with the same columns as our CSV files
        ScaledData = pd.DataFrame(ScaledFeatures, columns=dataColumns)



        # Gets the time value for each entry from the original data set
        ScaledData['time'] = df['time'].values



        #Adds it together with time on the left and all the other data on the right
        ScaledData = ScaledData[['time'] + dataColumns]

        # Save it to a csv file
        ScaledData.to_csv(f"{pathFinal}{regions[i]}_master_data_cleaned_processed.csv", index = False)





# Getting Data
if __name__ == "__main__":

    # Fit once on training data and save both scalers
    fitScalers("CSV Training Data Folders/masterDataCleaned/", regions)
    
    #Training data processing
    dataProcess("CSV Training Data Folders/masterDataCleaned/", regions, "CSV Training Data Folders/masterDataCleanedAndProcessed/")


    #Validation data processing
    dataProcess("CSV Validation Data Folders/masterDataCleaned/", regions, "CSV Validation Data Folders/masterDataCleanedAndProcessed/")


    #Testing data processing
    dataProcess("CSV Testing Data Folders/masterDataCleaned/", regions, "CSV Testing Data Folders/masterDataCleanedAndProcessed/")
