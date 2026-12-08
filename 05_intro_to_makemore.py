#%%
import math
import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
# %%
# in this lesson we will see how to remove the use of loss.backward() and write
# the backpropagation manually to better understand what this function does.
words = open(r'names.txt','r').read().splitlines()
print(words[:8])
print(len(words))
# build vocabulary of chars and mapping to/from integers
chars     = sorted(list(set(''.join(words))))
stoi      = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos      = {i:s for s,i in stoi.items()}
vocab_size= len(itos)
print(itos)
print(vocab_size)
# %%
block_size = 3
def build_dataset(words):
  X,Y = [],[]
  for w in words:
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix]
  X = torch.tensor(X); Y = torch.tensor(Y)
  print(X.shape,Y.shape)
  return X,Y

random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr,Ytr   = build_dataset(words[:n1])
Xdev,Ydev = build_dataset(words[n1:n2])
Xte,Yte   = build_dataset(words[n2:])
# %%
def cmp(s,dt,t):
  ex  = torch.all(dt == t.grad).item()
  # this checks if the two values are similar up to machine precision
  app = torch.allclose(dt,t.grad) 
  maxdiff = (dt-t.grad).abs().max().item()
  print(f'{s:15s} | exact: {str(ex):5s} | approximate {str(app):5s}| maxdiff: {maxdiff}')
# %%
n_embd   = 10  # dimension of the char embedding vectors
n_hidden = 64 # number of neurons in hidden layer

C  = torch.randn(vocab_size,n_embd)
W1 = (torch.randn((n_embd * block_size,n_hidden)) 
      * (5/3) / (n_embd * block_size)**0.5)
b1 = torch.randn(n_hidden)
W2 = torch.randn((n_hidden,vocab_size))
b2 = torch.randn(vocab_size)

# BatchNorm parameters
bngain = torch.randn((1,n_hidden)) * 0.1 + 1.0
bnbias = torch.randn((1,n_hidden)) * 0.1

# NOTE: I am initializing many of these parameters (biases) in non-standard 
#       ways because sometimes initiailizing with e.g. all zeros could mask 
#       an incorrect implementation of the backward pass. The same is done for
#       b1, which is spurious.

parameters = [C,W1,b1,W2,b2,bngain,bnbias]
for p in parameters:
  p.requires_grad = True

# %% 
# construct minibatch 
batch_size = 32
n = batch_size
ix = torch.randint(0,Xtr.shape[0],(batch_size,))
Xb,Yb = Xtr[ix], Ytr[ix] # batch X, Y

#%%
# forward pass, "chunkated" into smaller steps that are possible to backward 
# one at a time

emb = C[Xb] # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
# Linear layer 1
hprebn = embcat @ W1 + b1 # hidden layer pre-activation
# BatchNorm layer
bnmeani = 1/n*hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani
bndiff2 = bndiff**2
# note: Bessel's correction (dividing by n-1, not n)
bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True) 
bnvar_inv = (bnvar + 1e-5)**-0.5
bnraw = bndiff * bnvar_inv
hpreact = bngain * bnraw + bnbias
# Non-linearity
h = torch.tanh(hpreact) # hidden layer
# Linear layer 2
logits = h @ W2 + b2 # output layer
# cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values
# subract max for numerical stability of exponential
norm_logits = logits - logit_maxes
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
# if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact
counts_sum_inv = counts_sum**-1 
probs = counts * counts_sum_inv
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()

# PyTorch backward pass
for p in parameters:
  p.grad = None 
# afaik there is no cleaner way
for t in [logprobs, probs, counts, counts_sum, counts_sum_inv, 
          norm_logits, logit_maxes, logits, h, hpreact, bnraw,
         bnvar_inv, bnvar, bndiff2, bndiff, hprebn, bnmeani,
         embcat, emb]:
  t.retain_grad()
loss.backward()
loss
#%%
# when we write dfunc we mean the derivative of the forward function with 
# respect to that func

# logprobs is taking the mean at the locations corresponding to range(n) and Yb
# dmean/dx = 1/n, with n the number of elements used to calculate the mean
dlogprobs = torch.zeros_like(logprobs)
dlogprobs[range(n),Yb] = -1.0/n

# probs is taking the logarithm  
dprobs = (1.0 / probs) * dlogprobs

# although the derivative of the product seems straightforward we have to 
# consider that the shape of counts_sum_inv and counts_sum are not the same 
# so we have to be careful as:
# c = a * b --> a[3x3] * b[3] --> a[3,3] * b[3,1] --> cij = aij bi --> c[3x3]
dcounts_sum_inv = (counts*dprobs).sum(1,keepdim=True)

dcounts = counts_sum_inv * dprobs

dcounts_sum = (-counts_sum**-2) * dcounts_sum_inv

# additions are routers of gradients, it just goes through the sum node 
# without changing
dcounts += torch.ones_like(counts) * dcounts_sum

# dnorm_logits is the derivative of the exponential counts, so it is just...
# counts * the chain rule factor
dnorm_logits = counts * dcounts

# another broadcasting subtlety because we have c = a - b, where a[3x3] 
# and b[3], which produces cij = aij - bi 
dlogits = dnorm_logits.clone()

# as logit_maxes is being added to all the elements equally, it does not 
# modify probabilities, which means it will have little influence on the loss
# and the dlogit_maxes should be very small
dlogit_maxes = (-dnorm_logits).sum(1,keepdim=True)

# the derivative of the max function should be 1 for the position of the max 
# value, and 0 for all other indices !!!
dlogits += (F.one_hot(logits.max(1).indices,num_classes=logits.shape[1]) 
            * dlogit_maxes)

# c = h @ W + b --> h,W,b are matrices, where the matrix rows of b are the 
# transpose of the vector b. 
# NOTE: I should carefully do this
dh  = dlogits @ W2.T
dW2 = h.T @ dlogits
db2 = dlogits.sum(0)

dhpreact = (1.0 - h**2) * dh

dbngain = (bnraw * dhpreact).sum(0,keepdim=True)
dbnraw  =  bngain * dhpreact
dbnbias =  dhpreact.sum(0,keepdim=True)

dbndiff = bnvar_inv * dbnraw
dbnvar_inv = (bndiff * dbnraw).sum(0,keepdim=True)

dbnvar = -0.5*(bnvar+1e-5)**-1.5 * dbnvar_inv

# here we use the Bessel correction that gives the unbiased estimate of 
# variance used 1/(n-1) instead of 1/n. torch.var uses unbiased by default

# NOTE: any time you have a sum in the fwpass this turns into a replication 
# or broadcasting in the bkpass, and viceversa replication in the fwpass 
# turns into a sum in the bkpass (!!!!!!!!!!!!)
dbndiff2 = torch.ones_like(bndiff2) * (1.0/(n-1)) * dbnvar
dbndiff += (2 * bndiff) * dbndiff2

dhprebn  =   dbndiff.clone()
dbnmeani = (- torch.ones_like(bndiff) * dbndiff).sum(0)
dhprebn += 1/n * torch.ones_like(hprebn) * dbnmeani

dembcat = dhprebn @ W1.T
dW1     = embcat.T @ dhprebn 

db1 = dhprebn.sum(0)

# the complementary opration to re-representation is a re-representation 
# think that both can be connected through a matrix so, there must be some 
# inversion here
demb = dembcat.view(emb.shape)

dC   = torch.zeros_like(C)
for k in range(Xb.shape[0]):
  for j in range(Xb.shape[1]):
    ix      = Xb[k,j]
    dC[ix] += demb[k,j]


cmp('logprobs', dlogprobs, logprobs)
cmp('probs', dprobs, probs)
cmp('counts_sum_inv', dcounts_sum_inv, counts_sum_inv)
cmp('counts_sum', dcounts_sum, counts_sum)
cmp('counts', dcounts, counts)
cmp('norm_logits', dnorm_logits, norm_logits)
cmp('logit_maxes', dlogit_maxes, logit_maxes)
cmp('logits', dlogits, logits)
cmp('h', dh, h)
cmp('W2', dW2, W2)
cmp('b2', db2, b2)
cmp('hpreact', dhpreact, hpreact)
cmp('bngain', dbngain, bngain)
cmp('bnbias', dbnbias, bnbias)
cmp('bnraw', dbnraw, bnraw)
cmp('bnvar_inv', dbnvar_inv, bnvar_inv)
cmp('bnvar', dbnvar, bnvar)
cmp('bndiff2', dbndiff2, bndiff2)
cmp('bndiff', dbndiff, bndiff)
cmp('bnmeani', dbnmeani, bnmeani)
cmp('hprebn', dhprebn, hprebn)
cmp('embcat', dembcat, embcat)
cmp('W1', dW1, W1)
cmp('b1', db1, b1)
cmp('emb', demb, emb)
cmp('C', dC, C)

# %%
# Exercise 2: backprop through cross_entropy but all in one go
# to complete this challenge look at the mathematical expression of the loss,
# take the derivative, simplify the expression, and just write it out

# forward pass

# before:
# logit_maxes = logits.max(1, keepdim=True).values
# norm_logits = logits - logit_maxes # subtract max for numerical stability
# counts = norm_logits.exp()
# counts_sum = counts.sum(1, keepdims=True)
# counts_sum_inv = counts_sum**-1 # if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact...
# probs = counts * counts_sum_inv
# logprobs = probs.log()
# loss = -logprobs[range(n), Yb].mean()

# now:
loss_fast = F.cross_entropy(logits, Yb)
print(loss_fast.item(), 'diff:', (loss_fast - loss).item())

# %%
# backward pass
# calculated from dloss/dli where loss = -log{exp(ly)/[sum_j exp(lj)]} 
# separation between case where i = y or i =/= y
dlogits = F.softmax(logits, 1)
dlogits[range(n), Yb] -= 1
dlogits /= n

cmp('logits', dlogits, logits) # I can only get approximate to be true, my maxdiff is 6e-9
# the match is not EXACT but it is good enough ~1e-9

# %%
# dlogits works like a force, it pulls up in the probability of the correct 
# indices and down on the probabilities of wrong characters and it pulls harder 
# when the predictions are "more incorrect"

plt.figure(figsize=(4, 4))
plt.imshow(dlogits.detach(), cmap='gray')

# %%
# Exercise 3: backprop through batchnorm but all in one go
# to complete this challenge look at the mathematical expression of the output of batchnorm,
# take the derivative w.r.t. its input, simplify the expression, and just write it out

# forward pass

# before:
# bnmeani = 1/n*hprebn.sum(0, keepdim=True)
# bndiff = hprebn - bnmeani
# bndiff2 = bndiff**2
# bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True) # note: Bessel's correction (dividing by n-1, not n)
# bnvar_inv = (bnvar + 1e-5)**-0.5
# bnraw = bndiff * bnvar_inv
# hpreact = bngain * bnraw + bnbias

# now:
hpreact_fast = bngain * (hprebn - hprebn.mean(0, keepdim=True)) / torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5) + bnbias
print('max diff:', (hpreact_fast - hpreact).abs().max())
# %%
# backward pass

# before we had:
# dbnraw = bngain * dhpreact
# dbndiff = bnvar_inv * dbnraw
# dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)
# dbnvar = (-0.5*(bnvar + 1e-5)**-1.5) * dbnvar_inv
# dbndiff2 = (1.0/(n-1))*torch.ones_like(bndiff2) * dbnvar
# dbndiff += (2*bndiff) * dbndiff2
# dhprebn = dbndiff.clone()
# dbnmeani = (-dbndiff).sum(0)
# dhprebn += 1.0/n * (torch.ones_like(hprebn) * dbnmeani)

# calculate dhprebn given dhpreact (i.e. backprop through the batchnorm,
# you'll also need to use some of the variables from the forward pass up above)
# careful because \mu and \sigma^2 are scalars!

dhprebn = bngain*bnvar_inv/n * (n*dhpreact - dhpreact.sum(0) 
                                - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0))

cmp('hprebn', dhprebn, hprebn) # I can only get approximate to be true, 
                               # my maxdiff is 9e-8
# %%
# Exercise 4: putting it all together!
# Train the MLP neural net with your own backward pass

# init
n_embd = 10 # the dimensionality of the character embedding vectors
n_hidden = 200 # the number of neurons in the hidden layer of the MLP

g = torch.Generator().manual_seed(2147483647) # for reproducibility
C  = torch.randn((vocab_size, n_embd),          )
# Layer 1
W1 =(torch.randn((n_embd * block_size, n_hidden)) 
     * (5/3)/((n_embd * block_size)**0.5))
b1 = torch.randn(n_hidden,               ) * 0.1
# Layer 2
W2 = torch.randn((n_hidden, vocab_size), ) * 0.1
b2 = torch.randn(vocab_size,             ) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden))*0.1 + 1.0
bnbias = torch.randn((1, n_hidden))*0.1

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
  p.requires_grad = True

# same optimization as last time
max_steps = 200000
batch_size = 32
n = batch_size # convenience
lossi = []

# use this context manager for efficiency once your backward pass is written
with torch.no_grad():

  # kick off optimization
  for i in range(max_steps):

    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y

    # forward pass
    emb = C[Xb] # embed the characters into vectors
    embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
    # Linear layer
    hprebn = embcat @ W1 + b1 # hidden layer pre-activation
    # BatchNorm layer
    # -------------------------------------------------------------
    bnmean = hprebn.mean(0, keepdim=True)
    bnvar = hprebn.var(0, keepdim=True, unbiased=True)
    bnvar_inv = (bnvar + 1e-5)**-0.5
    bnraw = (hprebn - bnmean) * bnvar_inv
    hpreact = bngain * bnraw + bnbias
    # -------------------------------------------------------------
    # Non-linearity
    h = torch.tanh(hpreact) # hidden layer
    logits = h @ W2 + b2 # output layer
    loss = F.cross_entropy(logits, Yb) # loss function

    # backward pass
    for p in parameters:
      p.grad = None
    #loss.backward() # use this for correctness comparisons, delete it later!

    # manual backprop! #swole_doge_meme
    # -----------------
    dlogits = F.softmax(logits, 1)
    dlogits[range(n), Yb] -= 1
    dlogits /= n
    # 2nd layer backprop
    dh = dlogits @ W2.T
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(0)
    # tanh
    dhpreact = (1.0 - h**2) * dh
    # batchnorm backprop
    dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
    dbnbias = dhpreact.sum(0, keepdim=True)
    dhprebn = bngain*bnvar_inv/n * (n*dhpreact - dhpreact.sum(0) - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0))
    # 1st layer
    dembcat = dhprebn @ W1.T
    dW1 = embcat.T @ dhprebn
    db1 = dhprebn.sum(0)
    # embedding
    demb = dembcat.view(emb.shape)
    dC = torch.zeros_like(C)
    for k in range(Xb.shape[0]):
      for j in range(Xb.shape[1]):
        ix = Xb[k,j]
        dC[ix] += demb[k,j]
    grads = [dC, dW1, db1, dW2, db2, dbngain, dbnbias]
    # -----------------

    # update
    lr = 0.1 if i < 100000 else 0.01 # step learning rate decay
    for p, grad in zip(parameters, grads):
      p.data += -lr * grad # new way of swole doge TODO: enable

    # track stats
    if i % 10000 == 0: # print every once in a while
      print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())

# %%
# calibrate the batch norm at the end of training

with torch.no_grad():
  # pass the training set through
  emb = C[Xtr]
  embcat = emb.view(emb.shape[0], -1)
  hpreact = embcat @ W1 + b1
  # measure the mean/std over the entire training set
  bnmean = hpreact.mean(0, keepdim=True)
  bnvar = hpreact.var(0, keepdim=True, unbiased=True)

# %%
# evaluate train and val loss

@torch.no_grad() # this decorator disables gradient tracking
def split_loss(split):
  x,y = {
    'train': (Xtr, Ytr),
    'val': (Xdev, Ydev),
    'test': (Xte, Yte),
  }[split]
  emb = C[x] # (N, block_size, n_embd)
  embcat = emb.view(emb.shape[0], -1) # concat into (N, block_size * n_embd)
  hpreact = embcat @ W1 + b1
  hpreact = bngain * (hpreact - bnmean) * (bnvar + 1e-5)**-0.5 + bnbias
  h = torch.tanh(hpreact) # (N, n_hidden)
  logits = h @ W2 + b2 # (N, vocab_size)
  loss = F.cross_entropy(logits, y)
  print(split, loss.item())

split_loss('train')
split_loss('val')
# %%
# sample from the model

for _ in range(20):
    
    out = []
    context = [0] * block_size # initialize with all ...
    while True:
      # ------------
      # forward pass:
      # Embedding
      emb = C[torch.tensor([context])] # (1,block_size,d)      
      embcat = emb.view(emb.shape[0], -1) # concat into (N, block_size * n_embd)
      hpreact = embcat @ W1 + b1
      hpreact = bngain * (hpreact - bnmean) * (bnvar + 1e-5)**-0.5 + bnbias
      h = torch.tanh(hpreact) # (N, n_hidden)
      logits = h @ W2 + b2 # (N, vocab_size)
      # ------------
      # Sample
      probs = F.softmax(logits, dim=1)
      ix = torch.multinomial(probs, num_samples=1).item()
      context = context[1:] + [ix]
      out.append(ix)
      if ix == 0:
        break
    
    print(''.join(itos[i] for i in out))

# %%
