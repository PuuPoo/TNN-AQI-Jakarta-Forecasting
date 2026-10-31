import pandas as pd
from sklearn.preprocessing import RobustScaler

#Initialize the scaler
robustScaler = RobustScaler()

#All the data columns in our csv file
dataColumns = [
    'pm10', 'pm2_5', 'ozone', 'nitrogen_dioxide', 'carbon_monoxide', 'sulphur_dioxide',
    'uv_index', 'relative_humidity_2m', 'boundary_layer_height', 'temperature_2m', 'wind_u', 'wind_v', 
    'fire_count', 'total_frp'
    ]




regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]

#loop through each one 
for i in range (len(regions)):
    df = pd.read_csv(f"CSV Training Data Folders/masterDataCleaned/{regions[i]}_master_data_cleaned.csv")

    #Process the data with the scaler
    trainingScaledFeatures = robustScaler.fit_transform(df[dataColumns])

    #save the data in a dataframe with the same columns as our CSV files
    trainingScaledData = pd.DataFrame(trainingScaledFeatures, columns = dataColumns)


    #Gets the time value for each entry from the original data set
    trainingScaledData['time'] = df['time'].values


    #Adds it together with time on the left and all the other data on the right
    trainingScaledData = trainingScaledData[['time'] + dataColumns]



    #Save it to a csv files
    trainingScaledData.to_csv(f"CSV Training Data Folders/masterDataCleanedAndProcessed/{regions[i]}_master_data_cleaned_processed.csv", index=False)


