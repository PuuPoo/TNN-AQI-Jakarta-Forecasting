import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

#Make the dataset class that will be used to feed into the TNN parameters
class MultiStreamAQIDataset:
    def __init__(self, CSV, srcSeqLength = 24, tgtSeqLength = 24):


        df = pd.read_csv(CSV)
        self.srcSeqLength = srcSeqLength
        self.tgtSeqLength = tgtSeqLength

        #puts its attribute aqiData as a matrix of the things below and gets its values and sets the torch data type to floating point
        self.aqiData = torch.tensor(df[["pm10", "pm2.5", "ozone", "nitrogen_dioxide", "carbon_monoxide", "sulphur_dioxide"]].values, dtype = torch.float32)


        #puts its attribute otherData as a matrix of the things below and gets its values and sets the torch data type to floating point
        self.otherData = torch.tensor(df[["uv_index", "relative_humidity_2m", "boundary_layer_height", "temperature_2m", "wind_u", "wind_v"]].values, dtype = torch.float32)


        #puts its attribute fireData as a matrix of the things below and gets its values and sets the torch data type to floating point
        self.fireData = torch.tensor(df[["fire_count", "total_frp"]].values, dtype = torch.float32)


        #The target (which will be how much values it will prediciting) will be the length of the aqi data
        self.target = self.aqiData



    #For knowing the size of the data (for slicing purposes) (how much indexes)
    def __len__(self):
        return len(self.aqiData) - self.srcSeqLength - self.tgtSeqLength



    #fetch a single training sample from the dataset when building the batches
    #given an index, it will slice the data into windows for the encoder and decoder
    def __getitem__(self, index):

        #It looks at the current index row and pulls the 24 hours of data it can get from that row
        srcAQI = self.aqiData[index : index + self.srcSeqLength]
        srcOther = self.otherData[index : index + self.srcSeqLength]
        srcFire = self.fireData[index : index + self.srcSeqLength]



        #It will will start at the end overlapping with the final encoder output to act as a baseline for the next 24 hour predictions
        tgtStart = index + self.srcSeqLength - 1
        #Its taking the next 24 hours as its target for prediciton having the encoder output as its guide for generation
        tgt = self.target[tgtStart : tgtStart + self.tgtSeqLength]



        #Grabs the actual future 24 hours data (Acts as the answer key)
        label = self.target[tgtStart + 1 : tgtStart + self.tgtSeqLength + 1]



        #Bundles the encoder streams together into a tuple, alongside the decoder input, and the actual answer to give to the dataLoader
        return (srcAQI, srcOther, srcFire), tgt, label