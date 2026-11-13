import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from sklearn.preprocessing import RobustScaler

from DataSetLoader import MultiStreamAQIDataset
from TNN import buildTransformer, generateMask


#Is to create a graph to visualize the forecasting alongside the error based on the ground truth labels
def visualizeForecast(): 

    #Creating the TNN and putting it to the GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tnnModel = buildTransformer(
        srcVocabSize = 6,         
        tgtVocabSize = 6,         
        srcSeqLength = 24, 
        tgtSeqLength = 168,       
        dModel = 512,             
        N = 6,                    
        h = 8                     
    ).to(device)

    #The saves weights values of each layer
    weightsPath = "TNN Training Weights/multistream_tnn_weight_jakarta_model.pth"
    tnnModel.load_state_dict(torch.load(weightsPath, map_location = device))


    #Puts the model into evaluation mode
    tnnModel.eval()



    #The dataset that will be used to visualize the TNN
    dataset = MultiStreamAQIDataset(CSV = "CSV Validation Data Folders/masterDataCleanedAndProcessed/jakarta_master_data_cleaned_processed.csv", srcSeqLength = 24, tgtSeqLength = 168)


    #Loads the dataset with PyTorch's DataLoader
    loader = DataLoader(dataset, batch_size = 1, shuffle = False)





    #Grabs the first batch from the dataset
    (srcAQI, srcOther, srcFire), tgt, label = next(iter(loader))

    #Moves all individual batch tensors from system RAM over to GPU memory
    srcAQI = srcAQI.to(device)
    srcOther = srcOther.to(device)
    srcFire = srcFire.to(device)
    tgt = tgt.to(device)
    label = label.to(device)



    #Disables gradient calculation for the validation (since we won't be doing backpropogation)
    with torch.no_grad():
        #Makes the mask
        tgtMask = generateMask(168, device)


        #Passes the data into their own respective linear embeddings (from the TNN class)
        encoderOutput = tnnModel.encode(srcAQI, srcOther, srcFire, srcMask = None)
        decoderOutput = tnnModel.decode(encoderOutput, srcMask = None, tgt = tgt, tgtMask = tgtMask)
        predictions = tnnModel.project(decoderOutput)



    #Saves the result into arrays by moving it into the CPU
    predictionSample = predictions[0].cpu().numpy()
    labelSample = label[0].cpu().numpy()


        
    #Plot the 168-hour (7-day) forecast vs Ground Truth
    timeSteps = np.arange(1, 169)




    pollutantNames = ["PM2_5", "PM10", "CO", "NO2", "SO2", "O3"]

    # Create a single figure with a 3x2 grid of subplots for all 6 features
    figures, axes = plt.subplots(3, 2, figsize = (15, 12))
    axes = axes.flatten()

    #Plots all the features into its own graph
    for i in range(6):
        ax = axes[i]
        ax.plot(timeSteps, labelSample[:, i], label = "Ground Truth (Actual)", color = "black", linewidth = 2)
        ax.plot(timeSteps, predictionSample[:, i], label = "TNN 7-Day Forecast", color = "dodgerblue", linestyle = "--", linewidth = 2)
        
        ax.set_title(f"Jakarta 168-Hour AQI Forecast vs Actual ({pollutantNames[i]})", fontsize = 12)
        ax.set_xlabel("Forecast Time Steps (Hours into the Future)", fontsize = 10)
        ax.set_ylabel("Scaled Value (RobustScaler)", fontsize = 10)
        ax.legend(fontsize = 8)
        ax.grid(True, linestyle = ":", alpha = 0.6)


    plt.suptitle("Jakarta 168-Hour Multi-Feature AQI Forecast", fontsize = 14, fontweight = "bold")
    plt.tight_layout()
    
    plt.show()



if __name__ == "__main__":
    visualizeForecast()