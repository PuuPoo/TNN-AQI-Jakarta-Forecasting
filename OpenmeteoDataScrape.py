import pandas as pd
import numpy as np
import requests


#JAKARTA AQI AND EVERYTHING ELSE SET
#Training Set AQI
trainingAQIUrl = "https://air-quality-api.open-meteo.com/v1/air-quality"
training1JakartaParameters = {
    "latitude"      : -6.175372,
    "longitude"     : 106.827148,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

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


response = requests.get(trainingAQIUrl, params=training1JakartaParameters)
dataAQI = response.json()

df = pd.DataFrame(dataAQI["hourly"])
df.to_csv("CSV Training Data Folders/openMeteoRaw/jakarta_air_quality_index_features.csv", index=False)




trainingOtherURL = "https://archive-api.open-meteo.com/v1/archive"

#Training Set Reltive Humidity and Wind Vectors
training2JakartaParameters = {
    "latitude"      : -6.175372,
    "longitude"     : 106.827148,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

    "hourly": (
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "temperature_2m"


    ),
}

response = requests.get(trainingOtherURL, params=training2JakartaParameters)
dataOther = response.json()

df = pd.DataFrame(dataOther["hourly"])

#Converts the wind direction into radian
wind_rad = np.radians(df["wind_direction_10m"])

#Computes vectors directly and add it to the DataFrame (The formula in our proposal)
df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

#Drops the unneeded columns
df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])

print(df.head())

df.to_csv("CSV Training Data Folders/openMeteoRaw/jakarta_other_features.csv", index=False)




#---------------------------------------------------------------------------------------------------



#BOGOR TRAINING SET 
#Training Set AQI
training1BogorParameters = {
    "latitude"      : -6.5971,
    "longitude"     : 106.7997,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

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


response = requests.get(trainingAQIUrl, params=training1BogorParameters)
dataAQI = response.json()

df = pd.DataFrame(dataAQI["hourly"])
df.to_csv("CSV Training Data Folders/openMeteoRaw/bogor_air_quality_index_features.csv", index=False)


#Training Set Reltive Humidity and Wind Vectors
training2BogorParameters = {
    "latitude"      : -6.5971,
    "longitude"     : 106.7997,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

    "hourly": (
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "temperature_2m"


    ),
}

response = requests.get(trainingOtherURL, params=training2BogorParameters)
dataOther = response.json()

df = pd.DataFrame(dataOther["hourly"])

#Converts the wind direction into radian
wind_rad = np.radians(df["wind_direction_10m"])

#Computes vectors directly and add it to the DataFrame (The formula in our proposal)
df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

#Drops the unneeded columns
df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])

df.to_csv("CSV Training Data Folders/openMeteoRaw/bogor_other_features.csv", index=False)




#---------------------------------------------------------------------------------------------------



#DEPOK TRAINING SET 
#Training Set AQI
training1DepokParameters = {
    "latitude"      : -6.3950,
    "longitude"     : 106.8229,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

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


response = requests.get(trainingAQIUrl, params=training1DepokParameters)
dataAQI = response.json()

df = pd.DataFrame(dataAQI["hourly"])
df.to_csv("CSV Training Data Folders/openMeteoRaw/depok_air_quality_index_features.csv", index=False)


#Training Set Reltive Humidity and Wind Vectors
training2DepokParameters = {
    "latitude"      : -6.3950,
    "longitude"     : 106.8229,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

    "hourly": (
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "temperature_2m"


    ),
}

response = requests.get(trainingOtherURL, params=training2DepokParameters)
dataOther = response.json()

df = pd.DataFrame(dataOther["hourly"])

#Converts the wind direction into radian
wind_rad = np.radians(df["wind_direction_10m"])

#Computes vectors directly and add it to the DataFrame (The formula in our proposal)
df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

#Drops the unneeded columns
df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])

df.to_csv("CSV Training Data Folders/openMeteoRaw/depok_other_features.csv", index=False)




#---------------------------------------------------------------------------------------------------



#TANGERANG TRAINING SET 
#Training Set AQI
training1TangerangParameters = {
    "latitude"      : -6.1783,
    "longitude"     : 106.6319,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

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


response = requests.get(trainingAQIUrl, params=training1TangerangParameters)
dataAQI = response.json()

df = pd.DataFrame(dataAQI["hourly"])
df.to_csv("CSV Training Data Folders/openMeteoRaw/tangerang_air_quality_index_features.csv", index=False)


#Training Set Reltive Humidity and Wind Vectors
training2TangerangParameters = {
    "latitude"      : -6.1783,
    "longitude"     : 106.6319,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

    "hourly": (
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "temperature_2m"


    ),
}

response = requests.get(trainingOtherURL, params=training2TangerangParameters)
dataOther = response.json()

df = pd.DataFrame(dataOther["hourly"])


#Converts the wind direction into radian
wind_rad = np.radians(df["wind_direction_10m"])

#Computes vectors directly and add it to the DataFrame (The formula in our proposal)
df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

#Drops the unneeded columns
df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])

df.to_csv("CSV Training Data Folders/openMeteoRaw/tangerang_other_features.csv", index=False)






#---------------------------------------------------------------------------------------------------



#BEKASI TRAINING SET 
#Training Set AQI
training1BekasiParameters = {
    "latitude"      : -6.239333,
    "longitude"     : 106.998083,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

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


response = requests.get(trainingAQIUrl, params=training1BekasiParameters)
dataAQI = response.json()

df = pd.DataFrame(dataAQI["hourly"])
df.to_csv("CSV Training Data Folders/openMeteoRaw/bekasi_air_quality_index_features.csv", index=False)


#Training Set Reltive Humidity and Wind Vectors
training2BekasiParameters = {
    "latitude"      : -6.239333,
    "longitude"     : 106.998083,

    "start_hour"    : "2022-08-04T00:00",
    "end_hour"      : "2024-12-31T23:59",

    "hourly": (
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "temperature_2m"


    ),
}

response = requests.get(trainingOtherURL, params=training2BekasiParameters)
dataOther = response.json()

df = pd.DataFrame(dataOther["hourly"])


#Converts the wind direction into radian
wind_rad = np.radians(df["wind_direction_10m"])

#Computes vectors directly and add it to the DataFrame (The formula in our proposal)
df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

#Drops the unneeded columns
df = df.drop(columns=["wind_speed_10m", "wind_direction_10m"])

df.to_csv("CSV Training Data Folders/openMeteoRaw/bekasi_other_features.csv", index=False)


