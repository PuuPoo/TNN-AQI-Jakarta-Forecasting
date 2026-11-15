import pandas as pd
import numpy as np
import requests
from io import StringIO


#Lists of all the coordinates of JABODETABEK in that order (longitude and latitude)
latitude = [-6.175372, -6.5971, -6.3950, -6.1783, -6.239333]
longitude = [106.827148, 106.7997, 106.8229, 106.6319, 106.998083]

#Lists of all the regions used to get the data
regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]

#The URL link of the API to get the AQI information/data
trainingAQIUrl = "https://air-quality-api.open-meteo.com/v1/air-quality"

#The URL link of the API to get the other information/data needed (temperature, wind, etc) 
trainingOtherURL = "https://archive-api.open-meteo.com/v1/archive"



#Loops through all the region in the list and creates CSV tables with data collected
def getMeteoData(startTime, endTime, path):
    for i in range(len(regions)):
        trainingAQIParameters = {
            "latitude"      : latitude[i],
            "longitude"     : longitude[i],

            "start_hour"    : startTime,
            "end_hour"      : endTime,

            "hourly": (
                "pm10,"
                "pm2_5,"
                "ozone,"
                "nitrogen_dioxide,"
                "carbon_monoxide,"
                "sulphur_dioxide",
                "uv_index",

            ),
        }

        response = requests.get(trainingAQIUrl, params=trainingAQIParameters)
        dataAQI = response.json()

        df = pd.DataFrame(dataAQI["hourly"])
        df.to_csv(f"{path}{regions[i]}_air_quality_index_features.csv", index=False)






        #Training Set other information/data needed (Wind, humidity, temp, etc)
        trainingOtherParameters = {
            "latitude"      : latitude[i],
            "longitude"     : longitude[i],

            "start_hour"    : startTime,
            "end_hour"      : endTime,

            "hourly": (
                "relative_humidity_2m",
                "wind_speed_10m",
                "wind_direction_10m",
                "boundary_layer_height",
                "temperature_2m"


            ),
        }


        response = requests.get(trainingOtherURL, params=trainingOtherParameters)
        dataOther = response.json()

        df = pd.DataFrame(dataOther["hourly"])



        #Converts the wind direction into radian
        wind_rad = np.radians(df["wind_direction_10m"])

        #Computes vectors directly and add it to the DataFrame (The formula in our proposal)
        df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
        df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

        #Drops the unneeded columns
        df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])


        df.to_csv(f"{path}{regions[i]}_other_features.csv", index=False)




# Getting Data
if __name__ == "__main__":

    #Training
    getMeteoData("2022-08-04T00:00", "2024-12-31T23:59", "CSV Training Data Folders/openMeteoRaw/")

    # Validating Data
    getMeteoData("2025-01-01T00:00", "2025-12-31T23:59", "CSV Validation Data Folders/openMeteoRaw/")

    # Testing Data
    getMeteoData("2026-01-01T00:00", "2026-11-01T23:59", "CSV Testing Data Folders/openMeteoRaw/")
