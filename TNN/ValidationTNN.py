import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset

from DataSetLoader import MultiStreamAQIDataset
from TNN import buildTransformer, generateMask

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


#The validate method that will do the entire validation pipeline of the model
def validateAQIModel():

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



    #Load the existing weights from training to be used for the model's validation phase
    weights = "TNN Training Weights/multistream_tnn_weight_jakarta_model.pth"



    #Loads the weights into the model, map_location = using GPU to map the data
    #load_state_dict is used to load learned dictonaries into the model
    tnnModel.load_state_dict(torch.load(weights, map_location = device))





    #Sets the model into validation mode
    tnnModel.eval()


    #Saves the MSE (Mean squared error) loss as the evaluation metric (squared difference of the prediction and actual data)
    criterion = nn.MSELoss()


    #Loads all the datasets of the region and then load it using PyTorch's data loader
    #Makes it so it will become one giant data set filled with each cities data information
    #Using concatDataset, each regions data will be added to the previous making it one long dataset
    regionDatasets = []
    for region in regions:
        path = f"CSV Validation Data Folders/masterDataCleanedAndProcessed/{region}_master_data_cleaned_processed.csv"
        dataset = MultiStreamAQIDataset(CSV = path, srcSeqLength = 24, tgtSeqLength = 168)
        regionDatasets.append(dataset)



    #Using concatDataset, each regions data will be added to the previous making it one long dataset
    combinedDataset = ConcatDataset(regionDatasets)
    validLoader = DataLoader(combinedDataset, batch_size = 32, shuffle = False)


    totalValLoss = 0.0

    mask = generateMask(168, device)


    #Disables gradient calculation for the validation (since we won't be doing backpropogation)
    with torch.no_grad():

        #Loops through every batch of data provided by the loader, (getting 3 input streams (srcAQI, srcOther, srcFire))
        #Gets the decoder's tgt sequence
        #And actual data (label)
        for batchIndex, ((srcAQI, srcOther, srcFire), tgt, label) in enumerate(validLoader):


            #Moves all individual batch tensors from system RAM over to GPU memory
            srcAQI = srcAQI.to(device)
            srcOther = srcOther.to(device)
            srcFire = srcFire.to(device)
            tgt = tgt.to(device)
            label = label.to(device)



            #Passes the data into their own respective linear embeddings (from the TNN class)
            encoderOutput = tnnModel.encode(srcAQI, srcOther, srcFire, srcMask = None)
            decoderOutput = tnnModel.decode(encoderOutput, srcMask = None, tgt = tgt, tgtMask = mask)
            predictions = tnnModel.project(decoderOutput)



            #Calculates the error (MSE) between the predictions and actual data
            loss = criterion(predictions, label)
            totalValLoss += loss.item()

        avgValLoss = totalValLoss / len(validLoader)
        rootMeanSqError = torch.sqrt(torch.tensor(avgValLoss))


        print("The model error rate is:", rootMeanSqError, "RMSE")




#Makes sure to run only if called from the terminal or IDE
if __name__ == "__main__":
    validateAQIModel()
