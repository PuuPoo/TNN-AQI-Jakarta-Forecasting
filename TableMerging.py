import pandas as pd

df = pd.read_csv("CSV Training Data Folders/openMeteoRaw/jakarta_other_features.csv")

windSet = df[["wind_speed_10m", "wind_direction_10m"]]

windVectorData = {
    "wind_u"    : "",
    "wind_v"    : ""
}

print(windSet)