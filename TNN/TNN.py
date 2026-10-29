import torch 
import torch.nn as nn
import math

#------------------------------------------------------------------------------------------------
class InputEmbeddings(nn.Module):

    #dModel = The hidden layer with the size of the transformer 
    #(every token is represented by a vector of its length)


    #inputSize = the vocabulary size (total number of unique tokens/words the model knows)
    def __init__(self, dModel: int, inputSize: int):
        super().__init__()
        self.dModel = dModel
        self.inputSize = inputSize

        #Pytoch already has a method that will convert the input into the same vector everytime
        #A lookup table layer, where it takes an integer token ID and maps it into a learned continuos vector of length dModel
        self.embedding = nn.Embedding(inputSize, dModel)


    #Use the embedding layer from pytorch to the vector mapping
    #The formula shows what happens to the data when it passes that layer
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.dModel)

    #Then multiplies it to scale up the value to not get it drowned in the positional calculation in posEncoding













#-----------------------------------------------------------------------------------------------
















class PositionalEncoding(nn.Module):

    #SeqLenth is max length of the data (maximum number of tokens the model expects to handle in a single sentence/input)
    #dropout is a regularization layer that randomly zeros out some elements during training to prevent overfitting (Basically to train the AI better on unseen data)
    def __init__(self, dModel: int, seqLength: int, dropout: float):
        super().__init__()
        self.dModel = dModel
        self.seqLength = seqLength
        self.dropout = nn.Dropout(dropout)

        #Build a matrix of shape seq length to dModel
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
class feedForwardBlock(nn.Module):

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
            attentionScores.masked_fill_(mask == 0, -1e9)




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


