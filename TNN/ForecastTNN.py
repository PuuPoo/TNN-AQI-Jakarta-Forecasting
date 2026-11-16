import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.preprocessing import RobustScaler

from TNN.DataSetLoader import MultiStreamAQIDataset
from TNN.TNN import buildTransformer, generateMask
import TNN.AQIIndexFormula as indexFormula


regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


def ForecastTNN():

    #Detects if there is compatible NVDIA GPU which has CUDA for faster training, if not use the CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



    #AQI TNN Model, calls the buildTransformer method from the TNN.py class
    tnnModel = buildTransformer(
        srcVocabSize = 6,         
        tgtVocabSize = 6,         # Predicting all 6 pollutant features
        srcSeqLength = 24, 
        tgtSeqLength = 168,    
        dModel = 512,             #Hidden layer dimnension size
        N = 6,                    #number of enoceer/decoder blocks per stack
        h = 8                     #number of attention heads
    ).to(device)                #Pushes all the parameters into the selected hardware device (GPU or CPU)



    #Load the existing weights from training to be used for the model's testing phase
    weights = "TNN Training Weights/multistream_tnn_weight_jakarta_model.pth"



    #Loads the weights into the model, map_location = using GPU to map the data
    #load_state_dict is used to load learned dictonaries into the model
    tnnModel.load_state_dict(torch.load(weights, map_location = device))



    #Sets the model into evaluation mode
    tnnModel.eval()






    #Loads all the datasets of the region and then load it using PyTorch's data loader
    #Makes it so it will become one giant data set filled with each cities data information
    #Using concatDataset, each regions data will be added to the previous making it one long dataset

    path = "CSV Today Data/jakarta_master_data_cleaned_processed.csv"
    
    dataset = MultiStreamAQIDataset(CSV = path, srcSeqLength = 24, tgtSeqLength = 168)




    loader = DataLoader(dataset, batch_size = 1, shuffle = False)



    #Gets the absolute latest hour value of the AQI
    lastAQIHourEntry = None
    for batch in loader:
        lastAQIHourEntry = batch




    #Basically initizalizing the src data, however we leave tgt and label blank since we dont have any data for them
    (srcAQI, srcOther, srcFire), _, _ = lastAQIHourEntry



    #Moves all individual batch tensors from system RAM over to GPU memory
    srcAQI = srcAQI.to(device)
    srcOther = srcOther.to(device)
    srcFire = srcFire.to(device)

    #Initialize the decoder target placeholder with zeros [Batch = 1, tgtSequence = 168 / a week, features = 6]
    tgt = torch.zeros(1, 168, 6).to(device)
    mask = generateMask(168, device)



    #Disables gradient calculation for the testing (since we won't be doing backpropogation)
    with torch.no_grad():

            #Passes the data into their own respective linear embeddings (from the TNN class)
            encoderOutput = tnnModel.encode(srcAQI, srcOther, srcFire, srcMask = None)
            decoderOutput = tnnModel.decode(encoderOutput, srcMask = None, tgt = tgt, tgtMask = mask)
            predictions = tnnModel.project(decoderOutput)




    #Array will all of the hourly values of AQI in scaled form
    jakartaForecast = predictions[0].cpu().numpy()







    #Loads the dataframe where the scaler was used with
    dfOriginal = pd.read_csv("CSV Training Data Folders/masterDataCleaned/jakarta_master_data_cleaned.csv")

    #Specifies each datacolumns
    dataColumns = [
        'pm10', 'pm2_5', 'ozone', 'nitrogen_dioxide', 'carbon_monoxide', 'sulphur_dioxide'
    ]


    #Making the scaler and fitting it with the data before in order to use it TO reverse it
    scaler = RobustScaler()
    scaler.fit(dfOriginal[dataColumns])






    #Reverses the robust scaler to actually get the unscaled value
    jakartaForecastUnscaled = scaler.inverse_transform(jakartaForecast)




    print("JAKARTA 7-DAY (168-HOUR) AQI FORECAST")
    print("Features: [PM10, PM2.5, Ozone, NO2, CO, SO2]")



    
    # Print all the values of the forecast
    for hour in range(168):

        pm10, pm2_5, ozone, nitrogen_dioxide, carbon_monoxide, sulphur_dioxide = jakartaForecastUnscaled[hour]


        # Convert gases from µg/m³ to US EPA units (ppm / ppb)
        ozonePPM = ozone / 1960.0
        no2PPB = nitrogen_dioxide / 1.88
        coPPM = carbon_monoxide / 1145.0
        so2PPB = sulphur_dioxide / 2.62




        subIndexPM10 = indexFormula.subIndexValue(pm10, indexFormula.pm10Breakpoints)
        subIndexPM2_5 = indexFormula.subIndexValue(pm2_5, indexFormula.pm2_5Breakpoints)
        subIndexOzone = indexFormula.subIndexValue(ozonePPM, indexFormula.ozoneBreakpoints)
        subIndexNitrogen_dioxide = indexFormula.subIndexValue(no2PPB, indexFormula.nitrogen_dioxideBreakpoints)
        subIndexCarbon_monoxide = indexFormula.subIndexValue(coPPM, indexFormula.carbon_monoxideBreakpoints)
        subIndexSulphur_dioxide = indexFormula.subIndexValue(so2PPB, indexFormula.sulphur_dioxideBreakpoints)


        AQIValue = max(subIndexPM10, subIndexPM2_5, subIndexOzone, subIndexNitrogen_dioxide, subIndexCarbon_monoxide, subIndexSulphur_dioxide)




        #String formatting of d -> decimal places, where 6 for example is max width
        print(f"Hour {hour + 1:3d} -> AQI Prediction: {AQIValue:6.3f}")
    






    
    #Makes sure to run only if called from the terminal or IDE
    if __name__ == "__main__":
        ForecastTNN()

