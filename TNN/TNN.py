import torch 
import torch.nn as nn
import math

#------------------------------------------------------------------------------------------------
class InputEmbeddings(nn.Module):

    #dModel = The hidden layer with the size of the transformer (1 data input = dModel size rows)
    #(every token is represented by a vector of its length)


    #inputSize = the vocabulary size (total number of unique tokens/words the model knows)
    def __init__(self, dModel: int, srcVocabSize: int):
        super().__init__()
        self.dModel = dModel
        self.inputSize = srcVocabSize

        #Pytoch already has a method that will convert the input into the same vector everytime
        #A lookup table layer, where it takes an integer token ID and maps it into a learned continuos vector of length dModel
        self.embedding = nn.Linear(srcVocabSize, dModel)


    #Use the embedding layer from pytorch to the vector mapping
    #The formula shows what happens to the data when it passes that layer
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.dModel)

    #Then multiplies it to scale up the value to not get it drowned in the positional calculation in posEncoding













#-------------------------------------------------------------------------------------------------------------------------------------
















class PositionalEncoding(nn.Module):

    #SeqLenth is max length of the data (maximum number of tokens the model expects to handle in a single sentence/input)
    #dropout is a regularization layer that randomly zeros out some elements during training to prevent overfitting (Basically to train the AI better on unseen data)
    def __init__(self, dModel: int, seqLength: int, dropout: float):
        super().__init__()
        self.dModel = dModel
        self.seqLength = seqLength
        self.dropout = nn.Dropout(dropout)

        #Build a matrix of shape seqLength to dModel
        #Because we need vectors of dModel size but seqLength number of them 

        #Create a matrix of shape (seqLength, dModel) filled with 0 temporarily
        posEncoding = torch.zeros(seqLength, dModel)


        #create a vector that will represent the position of the data from the input
        #create a vector of shape (seqLength)
        #A tensor of shape (seqLength, 1) (The numerator of the formula)

        #Example if seqLength = 3
        #arrange = 0, 1, 2          unsqueeze makes it[[0. ], [1. ], [2. ]]
        position = torch.arange(0, seqLength, dtype = torch.float).unsqueeze(1) 


        #The denominator of the formula
        divTerm = torch.exp(torch.arange(0, dModel, 2).float() * (-math.log(10000.0) / dModel))


        #Sine formula for positional encoding on even positions
        posEncoding[:, 0::2] = torch.sin(position * divTerm)


        #Cosine formula for positional encoding on odd positions
        posEncoding[:, 1::2] = torch.cos(position * divTerm)




        #Add the batch dimension to the tensor so that we can apply to the whole input
        #Makes the 2 Dimensional matrix from before into a 3 Dimensional Shape
        pe = posEncoding.unsqueeze(0) #a tensor of shape (1, seqLength, dModel)

        #Buffer of the module (When we have a tensor we want to keep not as parameter but saved)
        self.register_buffer("pe", pe)


    def forward(self, x):
        #Requires grad -> Tells the model not to learn because it is fixed and never changing
        #Adds token embedding vectors with their corresponding positional vectors
        #Dynamically slices the pre-computed positional encoding matrix to match the exact length of the incoming sentence (in case input doesnt match expected input size)
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)













#-----------------------------------------------------------------------------------------------















#Layer Normalization
#For each data in the input, calculate the mean and variance of each data and then calculate the values for each of them using their own mean and variance

#Introduce 2 parameters (gamma (Multiplicative), alpha (additive)) -> allows the model to amplify values when it needs to

class layerNormalization(nn.Module):

    #epsilon is a small constant
    #Epsilon is needed in case the denomiator Standard deviation is 0 which will result in divison by 0
    def __init__(self, epsilon: float = 10**-6):
        super().__init__()
        self.epsilon = epsilon

        #nn.parameter makes the parameter learnable
        #These parameters allow the network to scale and shift the data to whatever range is optimal for learning
        self.weight = nn.Parameter(torch.ones(1)) #(Multiplies)
        self.bias = nn.Parameter(torch.zeros(1)) #(Added)



    #mean = mathematical average of the token's feature vector across the last dimension
    #std = the standard deviation (variance) of the values across that same feature dimension
    #dimension = corresponds to dModel 
    #keepdim = True ensures the output shape matches the input shape for proper matrix 
    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)

        return self.weight * (x - mean) / (std + self.epsilon) + self.bias

        #Centers the distribution around 0,
        #Divided by (std + self.epsilon) scales the variance to 1 (while safely avoiding division by zero).
        #Multiplying by self.weight and adding self.bias applies the final learned scaling and shifting transformation before outputting the result.
        #Basically the formula 

            












#-----------------------------------------------------------------------------------------------














#Feed forward layer
class FeedForwardBlock(nn.Module):

    def __init__(self, dModel: int, d_ff: int, dropout: float):
        super().__init__()
        #Recieves the model dimension usually to small to compute anything so it needs a bigger space usually 4x the size so we make it to d_ff (expansion)
        self.linear1 = nn.Linear(dModel, d_ff) #Weight 1 and Bias 1

        self.dropout = nn.Dropout(dropout)

        #Since the AI has done the computation needed compress the values back to original size to pass it to the next layer
        self.linear2 = nn.Linear(d_ff, dModel) #Weight 2 and Bias 2

    def forward(self, x):
        #relu introduced non-linearity (turning neg numbers into 0 and keeping positives)
        #Allows the model to learn complex, non-straight-line decision boundaries and patterns
        #dropout then prevents the model from just memorizing
        return self.linear2(self.dropout(torch.relu(self.linear1(x)))) 

            












#-----------------------------------------------------------------------------------------------













#Multi-Head Attention
#input -> transform it into 3 matrix (Q, K, V) which is the same as the input -> multiply each matrix with matrix weight -> new matrix with dimension sequence of dModel

#After that we then split the matrix to edge matrixes (smalled matrixes) along the embedding dimension

#Each head will have access to the whole input but a different part of embedding of each word

#Apply the attention formula to the matrixes and then combine them back to one matrix
#then multiply it again with a weight matrix of the attention which results in the output matrix

class MultiHeadAttentionBlock(nn.Module):
    #h = number of heads we want 
    def __init__(self, dModel: int, h: int, dropout: float):
        super().__init__()
        self.dModel = dModel
        self.h = h


        #Checks if the dModel can be divided into h so each h is equal in size
        assert dModel % h == 0, "dModel is not divisible by head"



        #Calculates the size of each individual head's vector subspace
        self.dK = dModel // h



        #Weight matrices that will transform the Q, K, and V
        self.wQ = nn.Linear(dModel, dModel) 
        self.wK = nn.Linear(dModel, dModel)
        self.wV = nn.Linear(dModel, dModel)



        #wO is the final output linear projection layer that combines all the heads back together. 
        self.wO = nn.Linear(dModel, dModel)
        self.dropout = nn.Dropout(dropout)




    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        #grabs the size of the last dimension (to scale the numbers later)
        dK = query.shape[-1]

        # @ = matrix multiplication in pytorch
        #(batch, h, seqLength, dK) --> (batch, h, seqLength, seqLength) (how much does data A care about data B)
        #Finds the compatibility score of the data with every other data
        attentionScores = (query @ key.transpose(-2, -1)) / math.sqrt(dK)




        #if a mask is provided (hides future words during text generation)
        # replace the scores at those blocked positions with an extremely large negative number
        if mask is not None:
            #All the values that we dont want in the attention
            attentionScores = attentionScores.masked_fill(torch.isneginf(mask), -1e9)




        #softmax turns the raw attention scores into probabilities(%) that sum up to 1 along the row
        #every word's attention weights over the sentence now act like a distribution of where it's looking
        attentionScores = attentionScores.softmax(dim = -1) #(Batch, h, seqLength, seqLenth)




        #Prevents overfitting
        if dropout is not None:
            attentionScores = dropout(attentionScores)




        #Multiplies our percentage weights by the value vectors
        #This blends the values based on how much attention they deserve, producing the final context-aware output.
        return (attentionScores @ value), attentionScores




    #q, k, v = query, key, and value inputs
    #mask is used when we want some data to not interact with other data
    def forward(self, q, k, v, mask):



        #Passes raw inputs through the weight matrices to create the specialized Query, Key, and Value vectors
        query = self.wQ(q)  #(batch, seqLength, dModel) -> (batch, seqLength, dModel)
        key = self.wK(k)    #(batch, seqLength, dModel) -> (batch, seqLength, dModel)
        value = self.wV(v)  #(batch, seqLength, dModel) -> (batch, seqLength, dModel)





        #(batch, seqLength, dModel) --> (batch, seqLength, h, dK) --> (batch, h, seqLength, dK)
        #.view the last dimension (dModel) into two separate dimensions: (self.h, self.dK) (number of heads and size per head).
        #Splits them into the heads so each head will focus on a different aspect of the data
        query = query.view(query.shape[0], query.shape[1], self.h, self.dK).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.dK).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.dK).transpose(1, 2)




        #Calls the static attention function -> crunches the dot-products
        #x = context-aware vectors for each head
        x, self.attentionScores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)




        #Combine the smaller head into one giant matrix
        # (batch, h, seqLength, dK) --> (batch, seqLength, h, dK) --> (batch, seqLength, dModel)
        #contiguous forces pytorch to clone and store the value in the head properly in the memory so it can be reshaped
        #.view Stitches the split heads back together, this flattens the heads back into a single vector of size dModel per word
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.dK)




        #multiply the head value with head weight for final output
        return self.wO(x)












#-----------------------------------------------------------------------------------------------












#Residual(Skip) Connection
#The glue that keeps the model away from breaking
class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        #Initializes an instance of your layer normalization block to normalize the tensor values
        #Forces the data to be in a stable range for the model
        self.norm = layerNormalization()

    #x = incoming tesor input
    #sublayer = The actual function or neural network block you want to run (the Multi-head attention or feed-forward block)
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

    #self.norm(x) normalizes the input data first (Pre-Layer Normalization). (stablizes the training for deep transformers)
    #sublayer(): Passes that normalized data through the heavy-lifting block
    # x + = (The Skip Connection): takes the original, unmodified input x and adds it directly to the processed output.














#-----------------------------------------------------------------------------------------------













#Encoder block that will run N times (with 2 sub-layers inside)
class EncoderBlock(nn.Module):
    #One encoder block has 1 self attention block and a feed forward block (wrapped in a residual connection)
    def __init__(self, selfAttentionBlock: MultiHeadAttentionBlock, FeedForwardBlock: FeedForwardBlock, dropout: float):
        super().__init__()
        self.selfAttentionBlock = selfAttentionBlock
        self.FeedForwardBlock = FeedForwardBlock

        #Creates a list of 2 residual connection modules (need 2 because each attention block and feed forward block needs 1 safety net)
        self.residualConnections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])



    #srcMask = mask we want to put in the input of the encoder
    def forward(self, x, srcMask):


        #X enters the residual wrapper 
        #Since the self attention block needs 3 inputs, the lambda function acts like a mini-adapter function
        #meaning the words are looking at themselves and each other to find context.
        x = self.residualConnections[0](x, lambda x: self.selfAttentionBlock(x, x, x, srcMask))



        #This step lets each word independently process the context it just gathered from the attention step
        x = self.residualConnections[1](x, self.FeedForwardBlock)


        #Return a 3d tensor (batch, seqLength, dModel)
        return x














#-----------------------------------------------------------------------------------------------












#Runs the encoder block N times (acts like a encoder stack)
class Encoder(nn.Module):

    #layers: nn.ModuleList: Receives a list of pre-built encoder blocks
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = layerNormalization()


    #From the tensor x value keep it going through all the encoder blocks 
    #Meaning the output of encoder block 1 becomes the input of encoder block 2
    #Once done it will be normalized before going to the decoder
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)















#-----------------------------------------------------------------------------------------------











#Decoder Block (Made of 3 sub-layers)
class DecoderBlock(nn.Module):

    #crossAttentionBlock = basically the multiHeadAttentionBlock but with different parameters
    #One decoder block has 1 self attention block, a cross-attention, and a feed forward block (wrapped in a residual connection)

    def __init__(self, selfAttentionBlock: MultiHeadAttentionBlock, crossAttentionBlock: MultiHeadAttentionBlock, FeedForwardBlock: FeedForwardBlock, dropout: float):
        super().__init__()
        self.selfAttentionblock = selfAttentionBlock
        self.crossAttentionBlock = crossAttentionBlock
        self.FeedForwardBlock = FeedForwardBlock
        self.residualConnections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])

    # X = input of the decoder
    # encoderOutput = The final context-enriched 3D tensor coming straight out of the encoder stack
    # srcMask = mask applied to the encoder
    # tgtMask = mask applied to the decoder
    def forward(self, x, encoderOutput, srcMask, tgtMask):

        #the decoder looks only at itself (previous hours/tokens it has already generated) (tgtMask ensures it only looks at past steps)
        x = self.residualConnections[0](x, lambda x: self.selfAttentionblock(x, x, x, tgtMask))

        #Where the decoder connects to the encoder
        #Where Query = x, Key and Value = encoder output
        #Basically the where the decoder currently is, which data is attention worthy/relevant right now to do the prediction
        x = self.residualConnections[1](x, lambda x: self.crossAttentionBlock(x, encoderOutput, encoderOutput, srcMask))
        x = self.residualConnections[2](x, self.FeedForwardBlock)

        return x














#-----------------------------------------------------------------------------------------------











#Runs the decoder block N times (acts like a decoder stack)
class Decoder(nn.Module):

    #layers: nn.ModuleList: Receives a list of pre-built decoder blocks
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = layerNormalization()


    #From the tensor x value keep it going through all the decoder blocks 
    #Meaning the output of decoder block 1 becomes the input of decoder block 2
    #Once done it will be normalized before going to output
    def forward(self, x, encoderOutput, srcMask, tgtMask):
        for layer in self.layers:
            x = layer(x, encoderOutput, srcMask, tgtMask)

        return self.norm(x)















#-----------------------------------------------------------------------------------------------










#Linear Layer (Convert the embedding to a position in the vocabulary)
class ProjectionLayer(nn.Module):

    def __init__(self, dModel: int, vocabSize: int = 1):
        super().__init__()

        #A standard linear neural network layer that takes dModel size vector coming out of the decoder and stretches it across the entire vocabSize
        self.projectionLayer = nn.Linear(dModel, vocabSize)


    def forward(self, x):
        #(Batch, seqLength, dModel) --> (Batch, seqLength, vocabSize)
        # Outputs direct continuous float values        
        return self.projectionLayer(x)

















#-----------------------------------------------------------------------------------------------









#Making the transformer block 
class Transformer (nn.Module):

    #Instead of building everything inside the class, this takes pre-assembled pieces and links them up together.
    def __init__(self, encoder: Encoder, decoder: Decoder, aqiEmbedding: InputEmbeddings, otherEmbedding: InputEmbeddings, fireEmbedding: InputEmbeddings, tgtEmbedding: InputEmbeddings, srcPosition: PositionalEncoding, tgtPosition: PositionalEncoding, projectionLayer: ProjectionLayer):

        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.aqiEmbedding = aqiEmbedding
        self.otherEmbedding = otherEmbedding
        self.fireEmbedding = fireEmbedding
        self.tgtEmbedding = tgtEmbedding
        self.srcPosition = srcPosition
        self.tgtPosition = tgtPosition
        self.projectionLayer = projectionLayer


    #Processes the input data in 3 sequential steps
    #self.(x)Embedding(src(x)): Takes raw inputs and uses linear projection layers to expand them up to dModel size
    #self.srcPosition(x): Adds positional encodings so the model knows the exact temporal order
    #self.encoder(x, srcMask): Passes that enriched tensor through your N-layer encoder stack to build the context-riched tensor
    def encode(self, srcAQI, srcOther, srcFire, srcMask):
        x_AQI = self.aqiEmbedding(srcAQI)
        x_other = self.otherEmbedding(srcOther)
        x_fire = self.fireEmbedding(srcFire)

        x = x_AQI + x_other + x_fire

        x = self.srcPosition(x)

        return self.encoder(x, srcMask)



    #Handles the generation or target side 
    # self.tgtEmbedding(tgt) & self.tgtPosition(tgt): Embeds and adds positional awareness to the target sequence.
    # self.decoder(...): Sends the target tensor through the decoder stack, where it performs masked self-attention and cross-attention bridges against the encoderOutput map.
    def decode(self, encoderOutput, srcMask, tgt, tgtMask):
        tgt = self.tgtEmbedding(tgt)
        tgt = self.tgtPosition(tgt)

        return self.decoder(tgt, encoderOutput, srcMask, tgtMask)



    #Takes the final 3D tensor output coming out of the decoder and passes it through your projection layer to map it back to the vocabulary
    def project(self, x):
        return self.projectionLayer(x)















#-----------------------------------------------------------------------------------------------









#Building the actual model with all the blocks above
#n = number of decoder / encoder blocks in a stack
#h = number of heads 
#d_ff = expanding the model size for more computation size
def buildTransformer(srcVocabSize: int, tgtVocabSize: int = 6, srcSeqLength: int = 24, tgtSeqLength: int = 24, dModel: int = 512, N: int = 6, h: int = 8, dropout: float = 0.1, d_ff: int = 2048):



    #Create the embedding layers
    aqiEmbedding = InputEmbeddings(dModel, srcVocabSize = 6) #The numbers are how much columns of data in each data input
    otherEmbedding = InputEmbeddings(dModel, srcVocabSize = 6)
    fireEmbedding = InputEmbeddings(dModel, srcVocabSize = 2)


    tgtEmbedding = InputEmbeddings(dModel, tgtVocabSize)



    #Create the positional Encoding layers
    srcPosition = PositionalEncoding(dModel, srcSeqLength, dropout)
    tgtPosition = PositionalEncoding(dModel, tgtSeqLength, dropout)




    #Creating the encoder blocks
    encoderBlocks = []
    for _ in range(N):
        encoderSelfAttentionBlock = MultiHeadAttentionBlock(dModel, h, dropout)
        feedForwardBlock = FeedForwardBlock(dModel, d_ff, dropout)
        encoderBlock = EncoderBlock(encoderSelfAttentionBlock, feedForwardBlock, dropout)
        encoderBlocks.append(encoderBlock)


    #creating the decoder blocks
    decoderBlocks = []
    for _ in range(N):
        decoderSelfAttentionBlock = MultiHeadAttentionBlock(dModel, h, dropout)
        decoderCrossAttentionBlock = MultiHeadAttentionBlock(dModel, h, dropout)
        feedForwardBlock = FeedForwardBlock(dModel, d_ff, dropout)
        decoderBlock = DecoderBlock(decoderSelfAttentionBlock, decoderCrossAttentionBlock, feedForwardBlock, dropout)
        decoderBlocks.append(decoderBlock)


    #Create the encoder and decoder
    encoder = Encoder(nn.ModuleList(encoderBlocks))
    decoder = Decoder(nn.ModuleList(decoderBlocks))


    #Create the projection layer
    projectionLayer = ProjectionLayer(dModel, tgtVocabSize)


    #Create the transformer
    transformer = Transformer(encoder, decoder, aqiEmbedding, otherEmbedding, fireEmbedding, tgtEmbedding, srcPosition, tgtPosition, projectionLayer)




    #Initialize the parameters
    #Loops through every weight matrix in the entire model. If a parameter tensor has 2 or more dimensions (like weights in linear layers or attention matrices), it initializes them using Xavier Uniform distribution.
    #This ensures that initial signals don't explode or vanish when training starts, giving the TNN a stable healthy baseline
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)


    return transformer

















#-----------------------------------------------------------------------------------------------










#Making the mask function so the model doesn't look at future data
#Device is the hardware device (GPU supported CUDA or default to CPU)
def generateMask(tgtSeqLength: int, device: torch.device):
    

    #Creates a square matrix of size tftSeqLength, where all elements are -inf which will turn to 0
    mask = torch.triu(torch.full((tgtSeqLength, tgtSeqLength), float('-inf')), diagonal=1)
    return mask.to(device)

   