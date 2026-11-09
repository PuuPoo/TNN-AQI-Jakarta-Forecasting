import pandas as pd 
import requests
import time
from io import StringIO



#This is my own free map key to request data from the API (5000 req / 10 min)
MapKey = "627ee3efa21c86ba0c3a0c64c54bb601" 

#This is the sattelite source
SourceTesting = "VIIRS_SNPP_SP"
SourceValidating = "VIIRS_SNPP_NRT"

#The box around JABODETABEK (meaning it will only fetch data from that box)
Area = "106.5,-6.8,107.5,-5.8"


#Creates a sequence of individual days from start - end 
#freq="D" means daily step (1 day at a time)

def getNasaData(startDate, endDate, path, source):
    date_range = pd.date_range(start=startDate, end=endDate, freq="D")

    #Temporarily hold each day's fire data returned by the API
    all_firms_dfs = []


    #Loops through all the days from the date range
    for single_date in date_range:
        date_str = single_date.strftime("%Y-%m-%d")
        print(date_str)
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MapKey}/{source}/{Area}/1/{date_str}"


        #Catches any errors that happen mid-run
        try:
            #Gets the data reponse from the URL
            response = requests.get(url)

            print(f"Status Code: {response.status_code}")


            #Checks if the server successfully accepts the requests and returns a response (not blank)
            if response.status_code == 200 and len(response.text.strip()) > 0:

                #Checks if the fetch data actually contains data and not blank
                if "latitude" in response.text:

                    #Converts the raw CSV response into a temporary dataframe 
                    df_temp = pd.read_csv(StringIO(response.text))


                    #If thermal anomalies were detected, add it into the temp array
                    if not df_temp.empty:
                        all_firms_dfs.append(df_temp)

                #Put the code to sleep so we spam and get banend ;-;        
                time.sleep(0.05)
        except Exception as e:
            print(f"Skipped {date_str}: {e}")



    #Checks if any thermal anomalies were found in any days
    if len(all_firms_dfs) > 0:

        #Merges all the sub dataframe into one giant dataframe
        df_firms_raw = pd.concat(all_firms_dfs, ignore_index=True)


        #Is to change the hour format into 4 digits (9:30 -> 09:00 instead of 900)
        df_firms_raw["acq_time_str"] = (
            df_firms_raw["acq_time"].astype(str).str.zfill(4)
        )


        #Changes the date time of the firms data into becoming the same with OpenMeteo's format
        df_firms_raw["datetime"] = pd.to_datetime(
            df_firms_raw["acq_date"] + " " + df_firms_raw["acq_time_str"],
            format="%Y-%m-%d%H%M",
            errors="coerce",
        )

        
        # Floors the hourly frequency (14:32 = 14:00)
        df_firms_raw["time"] = df_firms_raw["datetime"].dt.floor("h")



        #Groups the data by hour and calculates the firecount and total radiative power 
        df_firms_agg = (
            df_firms_raw.groupby("time")
            .agg(
                fire_count=("latitude", "count"),
                total_frp=("frp", "sum"),
        )
            .reset_index()  
        )
        full_hourly_range = pd.date_range(start=f"{startDate} 00:00:00", end=f"{endDate} 23:00:00", freq="h")
        
        df_firms_agg = (
            df_firms_agg.set_index("time")
            .reindex(full_hourly_range)
            .fillna({"fire_count": 0, "total_frp": 0})
            .reset_index()
            .rename(columns={"index": "time"})
        )



    # If no fires were found, create a dataframe with columns but no values
    else:
        full_hourly_range = pd.date_range(start=f"{startDate} 00:00:00", end=f"{endDate} 23:00:00", freq="h")
        df_firms_agg = pd.DataFrame({
            "time": full_hourly_range,
            "fire_count": 0,
            "total_frp": 0.0
        })



    #Convert it to match openMeteo string formatting
    df_firms_agg["time"] = pd.to_datetime(df_firms_agg["time"]).dt.strftime("%Y-%m-%dT%H:%M")

    print(df_firms_agg.head())

    df_firms_agg.to_csv(f"{path}jabodetabek_anomalies.csv", index = False)

    

#Training data
getNasaData("2022-08-04", "2024-12-31", "CSV Training Data Folders/NASAFirmsRaw/", SourceTesting)

#Validation data
getNasaData("2025-01-01", "2025-12-31", "CSV Validation Data Folders/NASAFirmsRaw/", SourceValidating)

<<<<<<< HEAD
#Testing data
getNasaData("2026-01-01", "2026-11-01", "CSV Testing Data Folders/NASAFirmsRaw/", SourceValidating)
=======

>>>>>>> ae4cd671282a4185f96102a70759b0076d541b1d
