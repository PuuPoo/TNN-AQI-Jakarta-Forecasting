import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

from TNN.DataSetLoader import MultiStreamAQIDataset
from RNN.RNN import MultiStreamRNN

regions = ["jakarta", "bogor", "depok", "tangerang", "bekasi"]


def evaluateRNNModel():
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

    #Loading the weights
    weights = "RNN Training Weights/multistream_rnn_weight_jabodetabek_model.pth"
    rnnModel.load_state_dict(torch.load(weights, map_location = device))



    #Sets the RNN model to evaluation mode
    rnnModel.eval()

    #Calculate the lost
    criterion = nn.MSELoss()





    #Getting the input dataset
    regionDatasets = []
    for region in regions:
        dataset = MultiStreamAQIDataset(CSV = f"CSV Validation Data Folders/masterDataCleanedAndProcessed/{region}_master_data_cleaned_processed.csv", srcSeqLength = 24, tgtSeqLength = 168)
        regionDatasets.append(dataset)

    combinedDataset = ConcatDataset(regionDatasets)
    evalLoader = DataLoader(combinedDataset, batch_size = 32, shuffle=False)





    totalLoss = 0.0

    #Loops through all the data from the dataset
    with torch.no_grad():
        for (srcAQI, srcOther, srcFire), _, label in evalLoader:
            srcAQI = srcAQI.to(device)
            srcOther = srcOther.to(device)
            srcFire = srcFire.to(device)
            label = label.to(device)

            hidden = rnnModel.encode(srcAQI, srcOther, srcFire)
            decoderInput = srcAQI[:, -1:, :].clone()  # Seed with last observed hour



            #Array to hold the prediction of the model
            predictedSteps = []
            for _ in range(168):
                nextPred, hidden = rnnModel.decodeStep(decoderInput, hidden)
                predictedSteps.append(nextPred)
                decoderInput = nextPred

            predictions = torch.cat(predictedSteps, dim = 1)


            #Loss Calculation
            loss = criterion(predictions, label)
            totalLoss += loss.item()

    avgLoss = totalLoss / len(evalLoader)
    rmse = torch.sqrt(torch.tensor(avgLoss))
    print(f"RNN Error Rate: {rmse:.6f} RMSE")


if __name__ == "__main__":
    evaluateRNNModel()