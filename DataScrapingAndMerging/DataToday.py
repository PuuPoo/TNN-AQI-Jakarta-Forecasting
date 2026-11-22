import pandas as pd
import numpy as np
import requests
import time
from io import StringIO
import joblib
from sklearn.preprocessing import RobustScaler
from datetime import date, timedelta


from DataScrapingAndMerging.OpenmeteoDataScrape import getMeteoData
from DataScrapingAndMerging.NASADataScrape import getNasaData
from DataScrapingAndMerging.TableMerging import mergeTableOpenMeteo, mergeTableMaster
from DataScrapingAndMerging.DataCleaning import containNull
import DataScrapingAndMerging.DataPreprocessing as dataProcess

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]

def getDataToday():



    endDate = date.today() - timedelta(days = 1)
    startDate = endDate - timedelta(days = 8)

    print("Fetching data from:", startDate, "until", endDate)



    getMeteoData(startDate.strftime("%Y-%m-%dT00:00"), endDate.strftime("%Y-%m-%dT23:59"), "CSV Today Data/")

    print("Meteo Data Saved")




    getNasaData(startDate, endDate, "CSV Today Data/", "VIIRS_SNPP_NRT")

    print("Nasa Data Saved")


    mergeTableOpenMeteo("CSV Today Data/", regions, "CSV Today Data/")

    print("Open Meteo Tables Merged")



    mergeTableMaster("CSV Today Data/", "CSV Today Data/", regions, "CSV Today Data/")

    print("All Tables Merged")


    containNull("CSV Today Data/", regions, "CSV Today Data/")


    scalerFile = "robustScaler.joblib"
    dataProcess.robustScaler = joblib.load(scalerFile)

    dataProcess.dataProcess("CSV Today Data/", regions, "CSV Today Data/")

    print("Data All Processed")

