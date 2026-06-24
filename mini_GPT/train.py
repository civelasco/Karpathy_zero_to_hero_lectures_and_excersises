# %%
# read it in to inspect it
with open('input.txt','r',encoding='utf-8') as f:
    text = f.read()
print("length of dataset in characters: ", len(text))
# %%
print(text[:1000])
# %%
# we are now including punctuation marks, other special characters and 
# upper/lower case letters
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print(vocab_size) # --> 65
# %%
stoi   = {ch:i for i,ch in enumerate(chars)}
itos   = {i:ch for i,ch in enumerate(chars)}
# tokenizing -> encoding the text into numerical data
# encoder: take a string, output a list of integers
encode = lambda s: [stoi[c] for c in s] 
# decoder: take a list of integers, output string
decode = lambda l: ''.join([itos[i] for i in l])
# %%
# let's now encode the entire text dataset and store it into a torch.Tensor
import torch
data = torch.tensor(encode(text),dtype = torch.long)
print(data.shape,data.dtype)
print(data[:1000]) # --> now the output is numbers
# %%
# separate into train and validation datasets
n = int(0.9*len(data))
train_data = data[:n]
val_data   = data[n:]
# %%
# --> to train the transformer, we separate the text into chunks as we cannot 
# train it on the entire dataset. When you sample a chunk of data like this, it
# holds several examples at once that the transformer can use. 
# For this example we get [18,47,56,47,58,1,15,47,58] this tells us that: in a 
# context of [18] [47] comes next, in a context of [18,47] [56] comes next, in 
# a context of [18,47,56] [47] comes next, etc...
# for a block of block_size+1 there are block_size examples (explaining the +1)
# we do this sort of character to make the transformed "used to" seeing inputs
# as small as a single character up to block_size

# batch_size: how many independent sequences will we process in parallel?
batch_size = 4
# block_size: what is the max context length for predictions?
block_size = 8

def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    # ix is defined to introduce random offsets when picking sections of the 
    # training set
    ix = torch.randint(len(data)-block_size,(batch_size,))
    # torch.stack takes one dimensional tensors and stacks them in rows of a 
    # larger tensor
    x  = torch.stack([data[i:i+block_size] for i in ix])
    y  = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

xb,yb = get_batch('train')
print('inputs:')
print(xb.shape)
print(xb)
print('targets:')
print(yb.shape)
print(yb)
print('-------------')

for b in range(batch_size):     # batch dimension
    for t in range(block_size): # time dimension
        context = xb[b,:t+1]
        target  = yb[b,t]
        print(f"when input is {context.tolist()} the target is {target}")

# %%
# We begin with the simplest model -> the bigram model
import torch.nn as nn
from torch.nn import functional as F

class BigramLanguageModel(nn.Module):

    def __init__(self,vocab_size):
        super().__init__()
        # each toek directly reads off the logits for the next token from a 
        # lookup table
        self.token_embedding_table = nn.Embedding(vocab_size,vocab_size)

    def forward(self,idx,targets=None):
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        logits = self.token_embedding_table(idx) # (B,T,C)
        
        # cross_entropy takes (B,C,T) tensors, so we need to reshape our logits
        if targets is None:
            loss = None
        else:
            B,T,C   = logits.shape
            logits  = logits.view(B*T,C) # we flatten B,T dimensions
            targets = targets.view(B*T)
            loss    = F.cross_entropy(logits,targets)

        return logits, loss

    def generate(self,idx,max_new_tokens):
        # idx is (B,T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predicitions
            logits,loss = self(idx)
            # focus only on the last time step
            logits = logits[:,-1,:] #becomes (B,C)
            #apply softmax to get probabilities
            probs = F.softmax(logits,dim=-1)
            #sample from the distribution
            # the dimensions are B,1 because we predict from B but get 1 result
            idx_next = torch.multinomial(probs,num_samples = 1) # (B,1)
            # append sampled index to the running sequence
            idx = torch.cat((idx,idx_next), dim = 1) # (B,T+1)
        return idx

m = BigramLanguageModel(vocab_size)
logits,loss = m(xb,yb)
print(logits.shape)
print(loss)

idx = torch.zeros((1,1), dtype = torch.long)
# if we print without training we generate something, but it is garbage
print(decode(m.generate(idx,max_new_tokens = 100)[0].tolist()))
# %%
