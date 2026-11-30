import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from TNN.DataSetLoader import MultiStreamAQIDataset
from RNN.RNN import MultiStreamRNN


def visualizeForecast():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    rnnModel = MultiStreamRNN(
        aqiInputSize=6,
        otherInputSize=6,
        fireInputSize=2,
        tgtOutputSize=6,
        hiddenLayerSize=256,
        numLayers=2,
        dropout=0.1,
        cellType="RNN",
    ).to(device)


    weights = "RNN Training Weights/multistream_rnn_weight_jabodetabek_model.pth"
    rnnModel.load_state_dict(torch.load(weights, map_location=device))
    rnnModel.eval()









    dataset = MultiStreamAQIDataset(
        CSV="CSV Validation Data Folders/masterDataCleanedAndProcessed/jakarta_master_data_cleaned_processed.csv",
        srcSeqLength=24,
        tgtSeqLength=168,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)







    # Grab only the first sample so we plot that exact window's ground truth
    (srcAQI, srcOther, srcFire), _, label = next(iter(loader))
    srcAQI = srcAQI.to(device)
    srcOther = srcOther.to(device)
    srcFire = srcFire.to(device)
    label = label.to(device)








    predictedSteps = []
    with torch.no_grad():
        hidden = rnnModel.encode(srcAQI, srcOther, srcFire)
        decoderInput = srcAQI[:, -1:, :].clone()

        for _ in range(168):
            nextPred, hidden = rnnModel.decodeStep(decoderInput, hidden)
            predictedSteps.append(nextPred)
            decoderInput = nextPred

        predictions = torch.cat(predictedSteps, dim=1)

    predictionSample = predictions[0].cpu().numpy()
    labelSample = label[0].cpu().numpy()

    timeSteps = np.arange(1, 169)
    pollutantNames = ["PM2_5", "PM10", "CO", "NO2", "SO2", "O3"]

    _, axes = plt.subplots(3, 2, figsize=(15, 12))
    axes = axes.flatten()







    for i in range(6):
        ax = axes[i]
        ax.plot(timeSteps, labelSample[:, i], label="Ground Truth (Actual)", color="black", linewidth=2)
        ax.plot(timeSteps, predictionSample[:, i], label="RNN 7-Day Forecast", color="dodgerblue", linestyle="--", linewidth=2)

        ax.set_title(f"Jakarta 168-Hour AQI Forecast vs Actual ({pollutantNames[i]})", fontsize=12)
        ax.set_xlabel("Forecast Time Steps (Hours into the Future)", fontsize=10)
        ax.set_ylabel("Scaled Value (RobustScaler)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Jakarta 168-Hour Multi-Feature RNN AQI Forecast", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    visualizeForecast()