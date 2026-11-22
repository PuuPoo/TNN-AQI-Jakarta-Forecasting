import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset

from DataSetLoader import MultiStreamAQIDataset
from TNN import buildTransformer, generateMask

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]




#The training method that will do the entire training pipeline of the model
def trainAQIModel():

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



    #Saves the MSE (Mean squared error) loss as the evaluation metric (squared difference of the prediction and actual data)
    criterion = nn.MSELoss()




    #Initializes a optimizer that takes in the parameters and learning rate alongside weight decay regularization to tune weights safely during backpropogation
    optimizer = optim.AdamW(tnnModel.parameters(), lr = 1e-4, weight_decay = 1e-5)


    #Puts the model in training mode
    tnnModel.train()

    #Sets the number of timeSteps
    totalTimeStep = 30 




    #Loads all the datasets of the region and then load it using PyTorch's data loader
    #Makes it so it will become one giant data set filled with each cities data information
    #Using concatDataset, each regions data will be added to the previous making it one long dataset
    regionDatasets = []
    for region in regions:
        path = f"CSV Training Data Folders/masterDataCleanedAndProcessed/{region}_master_data_cleaned_processed.csv"
        dataset = MultiStreamAQIDataset(CSV = path, srcSeqLength = 24, tgtSeqLength = 168)
        regionDatasets.append(dataset)


    
    #Using concatDataset, each regions data will be added to the previous making it one long dataset
    combinedDataset = ConcatDataset(regionDatasets)
    trainLoader = DataLoader(combinedDataset, batch_size = 32, shuffle = True)



    mask = generateMask(168, device)


    #Loops through 10 timesteps for each region
    for timeStep in range(totalTimeStep):

        #Resets the total loss of the model to 0 for every timeStep
        totalLoss = 0

        #Loops through every batch of data provided by the loader, (getting 3 input streams (srcAQI, srcOther, srcFire))
        #Gets the decoder's tgt sequence
        #And actual data (label)
        for batchIndex, ((srcAQI, srcOther, srcFire), tgt, label) in enumerate(trainLoader):

            #Moves all individual batch tensors from system RAM over to GPU memory
            srcAQI = srcAQI.to(device)
            srcOther = srcOther.to(device)
            srcFire = srcFire.to(device)
            tgt = tgt.to(device)
            label = label.to(device)



            #Clears any gradients from past time steps to avoid accumalation and distortion of new calculations
            optimizer.zero_grad()



            #Passes the data into their own respective linear embeddings (from the TNN class)
            encoderOutput = tnnModel.encode(srcAQI, srcOther, srcFire, srcMask = None)
            decoderOutput = tnnModel.decode(encoderOutput, srcMask = None, tgt = tgt, tgtMask = mask)
            predictions = tnnModel.project(decoderOutput)



            #Calculates the error (MSE) between the predictions and actual data
            loss = criterion(predictions, label)

            #Backpropogation
            loss.backward()


            #Caps the gradient size to 1.0 to avoid exploding gradients
            torch.nn.utils.clip_grad_norm_(tnnModel.parameters(), max_norm=1.0)


            #Uses the gradients to update and optimize the model's weights
            optimizer.step()




            #Gets the loss for the current time step and adds it to the toal
            totalLoss += loss.item()



        #Computs the average loss of each time step
        avgLoss = totalLoss / len(trainLoader)
        print(f"Epoch [{timeStep+1}/{totalTimeStep}] | Loss: {avgLoss:.6f}")

    #Saves the model's weights for the specific region in a file names below
    torch.save(tnnModel.state_dict(), f"TNN Training Weights/multistream_tnn_weight_jakarta_model.pth")



#Makes sure to run only if called from the terminal or IDE
if __name__ == "__main__":
    trainAQIModel()


