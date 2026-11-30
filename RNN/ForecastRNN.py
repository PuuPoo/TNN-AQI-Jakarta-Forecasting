import torch
from torch.utils.data import DataLoader
import joblib

from TNN.DataSetLoader import MultiStreamAQIDataset
from TNN import AQIIndexFormula as indexFormula
from RNN.RNN import MultiStreamRNN





def ForecastRNN():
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
    rnnModel.load_state_dict(torch.load(weights, map_location=device, weights_only=False))
    rnnModel.eval()






    dataset = MultiStreamAQIDataset(
        CSV="CSV Today Data/jakarta_master_data_cleaned_processed.csv",
        srcSeqLength=24,
        tgtSeqLength=168,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    (srcAQI, srcOther, srcFire), _, _ = next(iter(loader))

    srcAQI = srcAQI.to(device)
    srcOther = srcOther.to(device)
    srcFire = srcFire.to(device)








    with torch.no_grad():
        hidden = rnnModel.encode(srcAQI, srcOther, srcFire)
        decoderInput = srcAQI[:, -1:, :].clone()

        predictedSteps = []
        for _ in range(168):
            nextPred, hidden = rnnModel.decodeStep(decoderInput, hidden)
            predictedSteps.append(nextPred)
            decoderInput = nextPred

        jakartaForecast = torch.cat(predictedSteps, dim=1)[0].cpu().numpy()






    scaler = joblib.load("aqiScaler.joblib")
    jakartaForecastUnscaled = scaler.inverse_transform(jakartaForecast)






    print("JAKARTA 7-DAY (168-HOUR) AQI FORECAST")
    print("Features: [PM10, PM2.5, Ozone, NO2, CO, SO2]")

    for hour in range(168):
        pm10, pm2_5, ozone, nitrogen_dioxide, carbon_monoxide, sulphur_dioxide = jakartaForecastUnscaled[hour]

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

        AQIValue = max(
            subIndexPM10,
            subIndexPM2_5,
            subIndexOzone,
            subIndexNitrogen_dioxide,
            subIndexCarbon_monoxide,
            subIndexSulphur_dioxide,
        )

        print(f"Hour {hour + 1:3d} -> AQI Prediction: {AQIValue:6.3f}")



if __name__ == "__main__":
    ForecastRNN()