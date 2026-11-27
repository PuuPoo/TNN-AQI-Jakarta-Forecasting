import torch
import torch.nn as nn


class MultiStreamRNN(nn.Module):
    def __init__(
        self,
        aqiInputSize: int = 6,
        otherInputSize: int = 6,
        fireInputSize: int = 2,
        tgtOutputSize: int = 6,
        hiddenLayerSize: int = 256,
        numLayers: int = 2,         #Numbers of stacked RNN in both decoder and encoder
        dropout: float = 0.1,       #The probability used for regularization
        cellType: str = "RNN", 
    ):


        
        super().__init__()
        self.hiddenLayerSize = hiddenLayerSize
        self.numLayers = numLayers
        self.cellType = cellType


        #The batch embedding changing the tensor from [batch, seqLen, 6] to [batch, seqLen, 256]
        self.aqiProjection = nn.Linear(aqiInputSize, hiddenLayerSize)
        self.otherProjection = nn.Linear(otherInputSize, hiddenLayerSize)
        self.fireProjection = nn.Linear(fireInputSize, hiddenLayerSize)
        self.tgtProjection = nn.Linear(tgtOutputSize, hiddenLayerSize)


        #Sets inter-layer RNN dropout to 0.0
        rnnDropout = dropout



        #Assigns PyTorch nn.RNN class to RNNLayer
        RNNLayer = nn.RNN


        #Creates the encoder RNN
        self.encoder = RNNLayer(
            input_size = hiddenLayerSize,
            hidden_size = hiddenLayerSize,
            num_layers = numLayers,
            batch_first = True,
            dropout = rnnDropout,
        )


        #Creates the decoder RNN
        self.decoder = RNNLayer(
            input_size = hiddenLayerSize,
            hidden_size = hiddenLayerSize,
            num_layers = numLayers,
            batch_first = True,
            dropout = rnnDropout,
        )



        #Creates a dropout layer for regularizing activations after ReLU.
        self.dropout = nn.Dropout(dropout)


        #Final linear head mapping decoder hidden outputs
        self.projectionLayer = nn.Linear(hiddenLayerSize, tgtOutputSize)






    #The function purpose is to encode the 24 hour input into the hidden states
    def encode(self, srcAQI, srcOther, srcFire):

        #Sums the tensor into 1 single huge tensor of size [batch, 24, 256]
        x = self.aqiProjection(srcAQI) + self.otherProjection(srcOther) + self.fireProjection(srcFire)



        #Applies a ReLU non-linearity and dropout to the fused tensor
        x = self.dropout(torch.relu(x))

        #Runs x through the encoder RNN, ignores the full output sequence and keeps the hidden of the shape
        _, hidden = self.encoder(x)


        return hidden





    def decodeStep(self, tgtStep, hidden):

        #Projects tgtStep to hiddenLayerSize, applies ReLU, and applies dropout.
        x = self.dropout(torch.relu(self.tgtProjection(tgtStep)))


        #Advances the decoder RNN by 1 step and updates hidden
        out, hidden = self.decoder(x, hidden)




        #Maps the decoder output to the 6 target pollutant features
        pred = self.projectionLayer(out)  # [batch, 1, 6]

        #Returns the single-step prediction and updated hidden state for the next rollout iteration.
        return pred, hidden




    #The function purpose is to runs a full-sequence pass during training when tgt is provided
    def forward(self, srcAQI, srcOther, srcFire, tgt):

        #Computes the initial decoder hidden state from the encoder inputs
        hidden = self.encode(srcAQI, srcOther, srcFire)





        #Projects the entire target sequence to hiddenLayerSize with ReLU and dropout
        x = self.dropout(torch.relu(self.tgtProjection(tgt)))

        #Runs all target steps through the decoder conditioned on hidden, producing [batch, 168, 256]
        out, _ = self.decoder(x, hidden)



        #Projects all 168 decoder steps to [batch, 168, 6] for loss calculation against label
        return self.projectionLayer(out)