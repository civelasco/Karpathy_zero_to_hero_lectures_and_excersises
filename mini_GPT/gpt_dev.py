# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# =============================================================================
# Hyperparameters ----

# batch_size: how many independent sequences will we process in parallel?
batch_size    = 4
# block_size: what is the max context length for predictions?
block_size    = 8
max_iters     = 3000
eval_interval = 3000
learning_rate = 1e-2
eval_iters    = 200
n_emb         = 32

# =============================================================================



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

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a 
        # lookup table
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        # now we also want to track the position of the tokens!
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.lm_head = nn.Linear(n_emb,vocab_size)

    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens (the position embedding
            # only has block_size entries)
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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

m = BigramLanguageModel()
logits,loss = m(xb,yb)
print(logits.shape)
print(loss)

idx = torch.zeros((1,1), dtype = torch.long)
# if we print without training we generate something, but it is garbage
print(decode(m.generate(idx,max_new_tokens = 100)[0].tolist()))
# %%
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = 1e-3)
#%%
batch_size = 32
for steps in range(10000):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))

# %%
# we still have independent tokens, but we want to get the tokens to 
# communicate. However, they have to communicate only with the ones that come
# before it, not the ones that come after (because those are the ones we would
# be predicting)
# To do so, we will make averages of all the previous tokens and the current
# one, and use all these values to help make predicitons.
# The sum/average is not very powerful way of making the tokens talk to each 
# other because it erases a lot of important information.

B,T,C = 4,8,2
x = torch.randn(B,T,C)
# tril -> lower triangular matrix 
wei  = torch.tril(torch.ones(T,T)) # wei: weights
wei  = wei/wei.sum(1,keepdim = True)
# (T,T) @ (B,T,C) --> (B,T,T) @ (B,T,C) --> (B,T,C)
xbow1 = wei @ x # bow: bag of words
# this product calculates the averages first considering just the first token,
# then the second one, the third one, etc.

# an alternative way to do it is using softmax
tril = torch.tril(torch.ones(T,T)) # lower triangular, all ones
wei  = torch.zeros((T,T))          # begin by zero
# the line below creates a triangular matrix with zeros in the lower part and
# -inf in the upper triangle. what we are telling the code is: for all the 
# elements where tril is 0 add -inf.
wei  = wei.masked_fill(tril == 0, float('-inf'))
# softmax will place 0s in the -inf spots and give the average of the remaining 
# elements in the row 1 for the first, 0.5 for the second, 0.333 for the third, 
# etc. By then multiplying we get the average.
wei  = F.softmax(wei,dim=1)
# wei will then be data dependent, increasing or decreasing the weights 
# depending on the general 
xbow = wei @ x

torch.allclose(xbow,xbow1) # ----> ok!

# %%
# =============================================================================
# lets implement self-attention!
# the code as we had it before was just making an average of the current and 
# all previous tokens, giving us uniform probabilities. 
# However, different tokens should have larger affinities with some particular 
# set of tokens. To do so, we will have each token emit two vectors: a "query" 
# and a "key". If the key and the query are aligned, this will generate a 
# larger interaction between the tokens, making it a more likely choice.

B,T,C = 4,8,32 # batch, time, channels
x     = torch.randn(B,T,C) # x is private information to the token
# let's see a single Head perform self-attention
head_size = 16
key   = nn.Linear(C,head_size,bias = False) # (B,T,head_size)
query = nn.Linear(C,head_size,bias = False) # (B,T,head_size)
value = nn.Linear(C,head_size,bias = False) # (B,T,head_size)
k     = key(x)
q     = query(x)
wei   = q @ k.transpose(-2,-1) # (B,T,head_size) @ (B,head_size,T) --> (B,T,T) 
wei   = wei.masked_fill(tril == 0, float('-inf')) # we "enforce causality"
wei   = F.softmax(wei,dim=-1)
v     = value(x)   # v is the information the token will add to the system
out   = wei @ v
out.shape

# Attention is a communication mechanism between tokens. Can be seen as nodes 
# in a directed graph looking at each other and aggregating information with a 
# weighted sum from all nodes that point to them, with data-dependent weights.
#
# There is no notion of space. Attention simply acts over a set of vectors, 
# that is why we need to encode the positional information of the tokens.
#
# Each example across batch dimension is of course processed completely 
# independent and never "talk" to each other.
#
# In an "encoder" attention block just delete the single line that does masking
# with tril, allowing all tokens to communicate with each other, e.g. sentiment
# modeling.
# 
# The example above is called a "decoder" attention block because it has a 
# triangular masking, and is usually used in autoregressive settings, like in 
# language modeling.
# 
# It is also "self-attention" because the key and values are produced from the 
# same source as the queries (x). In "cross-attention", the queries are 
# produced from x, but the keys and values come from some other, external 
# source e.g. an encoder module.
# 
# "Scaled" attention additionally divides wei by 1/sqrt(head_size). This makes 
# it so when input Q,K have unit variance, wei will have unit variance too and 
# Softmax will stay diffuse and not saturate too much from the start.

# %%

class Head(nn.Module):

    def __init__(self,head_size):
        super().__init__()
        self.key     = nn.Linear(n_emb,head_size,bias=False)
        self.query   = nn.Linear(n_emb,head_size,bias=False)
        self.value   = nn.Linear(n_emb,head_size,bias=False)
        # not a variable, but something we will use in the code
        self.register_buffer('tril'
                             ,torch.tril(torch.ones(block_size,block_size)))
        
    def forward(self,x):
        B,T,C = x.shape
        k     = self.key(x)
        q     = self.query(x)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        wei = F.softmax(wei,dim=-1)
        # perform the weighted aggregation of the values
        v   = self.value(x)
        out = wei @ v 
        return out

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a 
        # lookup table
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        # now we also want to track the position of the tokens!
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.sa_head = Head(n_emb)
        self.lm_head = nn.Linear(n_emb,vocab_size)


    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        x       = self.sa_head(x)
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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

#%%
# =============================================================================
# Hyperparameters ----

# batch_size: how many independent sequences will we process in parallel?
batch_size    = 32
# block_size: what is the max context length for predictions?
block_size    = 8
max_iters     = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters    = 200
n_emb         = 32

# =============================================================================
m = BigramLanguageModel()
logits,loss = m(xb,yb)
print(logits.shape)
print(loss)

idx = torch.zeros((1,1), dtype = torch.long)
# if we print without training we generate something, but it is garbage
print(decode(m.generate(idx,max_new_tokens = 100)[0].tolist()))
# %%
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = learning_rate)
batch_size = 32
for steps in range(max_iters):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))

# %%
# getting better, but we have a way to go still now we want to implement Multi 
# Head Attention, which computes multiple heads of self-attention in parallel

# =============================================================================
# Hyperparameters ----

# batch_size: how many independent sequences will we process in parallel?
batch_size    = 32
# block_size: what is the max context length for predictions?
block_size    = 8
max_iters     = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters    = 200
n_emb         = 32
n_head       = 4

# =============================================================================

class MultiHeadAttention(nn.Module):

    def __init__(self,num_heads,head_size):
        # this line calls the attributes of nn.Module, without needing to 
        # specify it belongs to nn.Module
        super().__init__() 
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    def forward(self,x):
        return torch.cat([h(x) for h in self.heads], dim =-1)
    

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a 
        # lookup table
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        # now we also want to track the position of the tokens!
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.sa_heads = MultiHeadAttention(n_head,n_emb//n_head)
        self.lm_head = nn.Linear(n_emb,vocab_size)


    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        x       = self.sa_heads(x)
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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

m = BigramLanguageModel()
logits,loss = m(xb,yb)
print(logits.shape)
print(loss)

idx = torch.zeros((1,1), dtype = torch.long)
# if we print without training we generate something, but it is garbage
print(decode(m.generate(idx,max_new_tokens = 100)[0].tolist()))
# %%
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = learning_rate)
for steps in range(max_iters):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))
# %%
# Now we add a FeedForward layer followed by a non-linearity. After the self 
# attention communicates the tokens between each other, the FeedForward will 
# allow them to "think" on this information before continuing.

class FeedForward(nn.Module):
    def __init__(self,n_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emb,n_emb),
            nn.ReLU()
        )
    def forward(self,x):
        return self.net(x)

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a 
        # lookup table
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        # now we also want to track the position of the tokens!
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.sa_heads = MultiHeadAttention(n_head,n_emb//n_head)
        self.ffwd     = FeedForward(n_emb)
        self.lm_head  = nn.Linear(n_emb,vocab_size)

    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        x       = self.sa_heads(x)
        x       = self.ffwd(x)
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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

# %%
m = BigramLanguageModel()
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = learning_rate)
for steps in range(max_iters):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))
# %%
# keeps improving, but now we should intersperse the communication and the 
# thinking. However, just implementing this will keep giving mediocre results
# because we are running into optimization errors as our net is quite deep now
# So we will have to implement those too. We have to add the residual paths and 
# Layer Norm. In the Transformers paper, the sum and norm where added after the 
# transformations but nowadays it is more common to see it implemented before 
# the transformations (pre-norm transformation).


# =============================================================================
# Hyperparameters ----

# batch_size: how many independent sequences will we process in parallel?
batch_size    = 32
# block_size: what is the max context length for predictions?
block_size    = 8
max_iters     = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters    = 200
n_emb         = 32
n_head       = 4

# =============================================================================

class FeedForward(nn.Module):
    def __init__(self,n_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emb,4 * n_emb),
            nn.ReLU(),
            # projection layer going back to the residual pathway
            nn.Linear(4 * n_emb,n_emb), 
        )
    def forward(self,x):
        return self.net(x)

class MultiHeadAttention(nn.Module):

    def __init__(self,num_heads,head_size):
        # this line calls the attributes of nn.Module, without needing to 
        # specify it belongs to nn.Module
        super().__init__() 
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_emb,n_emb)
    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim =-1)
        # the projection is just a linear transformation of the outcome of the 
        # heads layer
        out = self.proj(out) 
        return out

class Block(nn.Module):
    # transformer block: communication followed by computation
    def __init__(self,n_emb,n_head):
        super().__init__()
        head_size = n_emb//n_head
        self.sa   = MultiHeadAttention(n_head,head_size)
        self.ffwd = FeedForward(n_emb)
        self.ln1  = nn.LayerNorm(n_emb)
        self.ln2  = nn.LayerNorm(n_emb)

    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# LayerNorm is the same as batch norm but normalizing over rows (1) rather than
# the columns (0)


class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.blocks   = nn.Sequential(
            Block(n_emb,n_head = 4),
            Block(n_emb,n_head = 4),
            Block(n_emb,n_head = 4),
            nn.LayerNorm(n_emb),
        ) 
        self.lm_head  = nn.Linear(n_emb,vocab_size)

    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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
# %%
m = BigramLanguageModel()
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = learning_rate)
for steps in range(max_iters):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))

# %%
# To scale up this model we will do a few changes, that will allow us to 
# improve the model even further. We add Dropout, which sets random elements to 
# zero for regularization purposes. 

# =============================================================================
# Hyperparameters ----

# batch_size: how many independent sequences will we process in parallel?
batch_size    = 64
# block_size: what is the max context length for predictions?
block_size    = 256
max_iters     = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters    = 200
n_emb         = 384
n_head        = 6
n_layer       = 6
dropout       = 0.2

# =============================================================================

class Head(nn.Module):

    def __init__(self,head_size):
        super().__init__()
        self.key     = nn.Linear(n_emb,head_size,bias=False)
        self.query   = nn.Linear(n_emb,head_size,bias=False)
        self.value   = nn.Linear(n_emb,head_size,bias=False)
        # not a variable, but something we will use in the code
        self.register_buffer('tril'
                             ,torch.tril(torch.ones(block_size,block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        B,T,C = x.shape
        k     = self.key(x)
        q     = self.query(x)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        wei = F.softmax(wei,dim=-1)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v   = self.value(x)
        out = wei @ v 
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self,num_heads,head_size):
        # this line calls the attributes of nn.Module, without needing to 
        # specify it belongs to nn.Module
        super().__init__() 
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_emb,n_emb)
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim =-1)
        # the projection is just a linear transformation of the outcome of the 
        # heads layer
        out = self.dropout(self.proj(out))
        return out
    
class FeedForward(nn.Module):
    def __init__(self,n_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emb,4 * n_emb),
            nn.ReLU(),
            # projection layer going back to the residual pathway
            nn.Linear(4 * n_emb,n_emb), 
            nn.Dropout(dropout),
        )
    def forward(self,x):
        return self.net(x)


class Block(nn.Module):
    # transformer block: communication followed by computation
    def __init__(self,n_emb,n_head):
        super().__init__()
        head_size = n_emb//n_head
        self.sa   = MultiHeadAttention(n_head,head_size)
        self.ffwd = FeedForward(n_emb)
        self.ln1  = nn.LayerNorm(n_emb)
        self.ln2  = nn.LayerNorm(n_emb)

    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# LayerNorm is the same as batch norm but normalizing over rows (1) rather than
# the columns (0)


class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        self.position_embedding_table = nn.Embedding(block_size,n_emb)
        self.blocks   = nn.Sequential(*[Block(n_emb,n_head=n_head) 
                                        for _ in range(n_layer)])
        self.ln_f     = nn.LayerNorm(n_emb)
        self.lm_head  = nn.Linear(n_emb,vocab_size)

    def forward(self,idx,targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T tensor of integers)
        # B: batch (batch_size), T: time (block_size), C: channel (vocab_size)
        # each token corresponding to idx will block out its corresponding row
        # in the embedding_table, it is like projecting with the one_hot vector
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 
        pos_emb = self.position_embedding_table(torch.arange(T))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)
        x       = self.ln_f(x)
        logits  = self.lm_head(x)           # (B,T,vocab_size)        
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
            # crop idx to the last block_size tokens
            idx_cond = idx[:,-block_size:]
            # get the predictions
            logits,loss = self(idx_cond)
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

# %%
m = BigramLanguageModel()
# create a PyTorch optimizer
# we do not use gradient descent, we use another better method
optimizer = torch.optim.AdamW(m.parameters(),lr = learning_rate)
for steps in range(max_iters):
    xb,yb = get_batch('train')

    # evaluate the loss 
    logits,loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
# the bigram model will never have fantastic Shakespeare-like text
print(decode(m.generate(idx,max_new_tokens = 300)[0].tolist()))
