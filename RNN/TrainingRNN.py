import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset

from TNN.DataSetLoader import MultiStreamAQIDataset
from RNN.RNN import MultiStreamRNN

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


def trainRNNModel():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rnnModel = MultiStreamRNN(
        aqiInputSize = 6,
        otherInputSize = 6,
        fireInputSize = 2,
        tgtOutputSize = 6,
        hiddenLayerSize = 256,
        numLayers = 2,
        dropout = 0.1,
        cellType = "RNN",  
    ).to(device)



    #Used to find the loss of the model
    criterion = nn.MSELoss()

    #Used as a optimizer for the model
    optimizer = optim.AdamW(rnnModel.parameters(), lr = 1e-4, weight_decay = 1e-5)

    #Sets the model to training mode
    rnnModel.train()


    #The total time steps for the model during training
    totalEpochs = 30



    #Loads the data into one giant dataset
    regionDatasets = []
    for region in regions:
        dataset = MultiStreamAQIDataset(CSV = f"CSV Training Data Folders/masterDataCleanedAndProcessed/{region}_master_data_cleaned_processed.csv", srcSeqLength = 24, tgtSeqLength = 168)
        regionDatasets.append(dataset)



    #The one giant dataset is the concatenation of all the datasets appended from the array
    combinedDataset = ConcatDataset(regionDatasets)


    #Loads the data into a dataloader named trainingLoader
    trainingLoader = DataLoader(combinedDataset, batch_size = 32, shuffle = True)







    #Loops through the time step size
    for epoch in range(totalEpochs):
        print("Current Epoch:", epoch)
        totalLoss = 0.0


        #Loops through every batch of data provided by the loader, (getting 3 input streams (srcAQI, srcOther, srcFire))
        #Gets the decoder's tgt sequence
        #And actual data (label)
        for (srcAQI, srcOther, srcFire), tgt, label in trainingLoader:
            srcAQI = srcAQI.to(device)
            srcOther = srcOther.to(device)
            srcFire = srcFire.to(device)
            tgt = tgt.to(device)
            label = label.to(device)




            #Clear gradients from the previous batch
            optimizer.zero_grad()

            #Forward pass
            predictions = rnnModel(srcAQI, srcOther, srcFire, tgt)


            #Compute loss
            loss = criterion(predictions, label)

            #Compute new gradients
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rnnModel.parameters(), max_norm = 1.0)


            #Update model weights using those gradients
            optimizer.step()

            totalLoss += loss.item()




        avgLoss = totalLoss / len(trainingLoader)
        print(f"Epoch [{epoch + 1}/{totalEpochs}] | Loss: {avgLoss:.6f}")



    torch.save(rnnModel.state_dict(), "RNN Training Weights/multistream_rnn_weight_jabodetabek_model.pth")


if __name__ == "__main__":
    trainRNNModel()