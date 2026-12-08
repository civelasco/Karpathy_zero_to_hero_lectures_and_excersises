# %%
import math
import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
# %%
words = open(r'names.txt','r').read().splitlines()
# %%
# build vocabulary of chars and mapping to/from integers
chars     = sorted(list(set(''.join(words))))
stoi      = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos      = {i:s for s,i in stoi.items()}
print(itos)
# %%
# build the dataset
# context length: how many characters do we take to predict the next one?
block_size = 3
X,Y = [], []
for w in words:
  # print(w) # we print the corresponding word
  context = [0] * block_size
  for ch in w + '.':
    ix = stoi[ch]
    X.append(context)
    Y.append(ix)
    # we print the examples we can generate from that word to train the net
    # print(''.join(itos[i] for i in context), '----->', itos[ix])
    context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)
# %%
print(X.shape, X.dtype, Y.shape, Y.dtype)
# we define the 2-dimensional lookup table
C = torch.randn((27,2))
# pytorch allows indexing with vectors!
# This can be used to replace the one_hot multiplication in a vectorized way
emb = C[X]
print(emb.shape)
# 3*2 = 6 inputs (see above), 100 neurons (chosen by us)
W1 = torch.randn((6,100)) # weights
b1 = torch.randn(100)     # bias
# %%
# emb @ W1 + b1 will not work because emb.shape = [32,3,2], we need [32,6]
# we use torch.cat (concatenate), which takes a list of tensor elements and
# concatenates them in the chosen dimension (second argument)
# we also use unbind, which separates a tensor into another tensors T[i,j,k]
# along a dimension (say 1, i.e. j) returning a list of smaller tensors of
# shape t[i,k]

# emb1 = torch.cat(torch.unbind(emb,1),1)
# %%
# same thing can be achieved with view()
# for example view() which takes a tensor t[i] and can reshape it into T[j,k]
# as long as len(j)*len(k) = len(i), but it doesnt modify the storaged data

# emb.view(emb.shape[0],6) == emb1

# the same result can be replaced by emb.shape[0] by -1. When we put -1 pytorch
# infers what the number should be
# Different from cat, view does not create a new tensor so it is more efficient
# %%
# broadcasting works because the dimensions are:
# W1: 32,100
# b1:   ,100
# by which pytorch infers...
# W1: 32,100
# b1:  1,100 --> ok!

h = torch.tanh(emb.view(-1,6) @ W1 + b1)
h.shape
# second layer for output (from 100 neurons -> 27 possible characters)
W2 = torch.randn((100,27))
b2 = torch.randn((27))
logits = h @ W2 + b2
print(logits.shape)
counts = logits.exp()
prob   = counts / counts.sum(1,keepdims = True)
print(prob.shape)
loss = - prob[torch.arange(len(Y)),Y].log().mean()
print(loss)
#%%
# now we clean it up -----------------------------
C  = torch.randn((27,2))
W1 = torch.randn((6,100))
b1 = torch.randn((100))
W2 = torch.randn((100,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True
#%%
for _ in range(10):
  # forward pass ---------
  emb = C[X]
  h = torch.tanh(emb.view(-1,6) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Y) # this does the same operation, but better
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  # update ----------------
  for p in parameters:
    p.data += -0.1 * p.grad

print(loss.item())
# we get a very low loss (~0.3) very quickly (100 steps) because of overfitting
# with 32 examples and 3481 parameters, we are really overfitting the model
# we do not make the loss exactly 0, because the beginning of the words ...
# can have many outcomes, so this remains "random-ish"
#%%
# re-initialize
C  = torch.randn((27,2))
W1 = torch.randn((6,100))
b1 = torch.randn((100))
W2 = torch.randn((100,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True

#%%
# when using the entire dataset, the code takes forever to run, so instead of
# going with the full set, we separate in batches
# the gradient calculated through batches is not the EXACT gradient, but with
# large enough batches it should be a good approximation

for _ in range(1000):
  # minibatch construct --
  ix = torch.randint(0,X.shape[0],(32,))
  # forward pass ---------
  emb = C[X[ix]] # (32,3,2)
  h = torch.tanh(emb.view(-1,6) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Y[ix])
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  # update ----------------
  for p in parameters:
    p.data += -0.1 * p.grad

print(loss.item())

# %%
# choosing the correct rate of gradient descent to make the loss decrease is
# important for optimization
# we take candidate learning rates, after manually checking the too low, too
# high bounds
lre = torch.linspace(-3,0,1000)
lrs = 10**lre
# re-initialize
C  = torch.randn((27,2))
W1 = torch.randn((6,100))
b1 = torch.randn((100))
W2 = torch.randn((100,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True
# %%
# when using the entire dataset, the code takes forever to run, so instead of
# going with the full set, we separate in batches
# the gradient calculated through batches is not the EXACT gradient, but with
# large enough batches it should be a good approximation

lri   = []
lossi = []

for i in range(10000):
  # minibatch construct --
  ix = torch.randint(0,X.shape[0],(32,))
  # forward pass ---------
  emb = C[X[ix]] # (32,3,2)
  h = torch.tanh(emb.view(-1,6) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Y[ix])
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  # update ----------------
  # lr = lrs[i]
  # usually we first find a good learning rate and then we "readjust" with a
  # smaller learning rate in what is known as learning rate decay for the last few
  # steps
  if i < 9000:
    lr = 0.1
  else:
    lr = 0.01
  for p in parameters:
    p.data += -lr * p.grad
  # track stats -----------
  # lri.append(lre[i])
  # lossi.append(loss.item())

print(loss.item())
# %%
# like in the excersise E02 from Lecture 2, we can separate the data into three
# splits: training split, dev/validation split, test split
#               80 %,               10 %,          10 %

# we begin by compacting the initialization into a function
def build_dataset(words):
  block_size = 3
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

# re-initialize
C  = torch.randn((27,2))
W1 = torch.randn((6,100))
b1 = torch.randn((100))
W2 = torch.randn((100,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True
# %%
# when using the entire dataset, the code takes forever to run, so instead of
# going with the full set, we separate in batches
# the gradient calculated through batches is not the EXACT gradient, but with
# large enough batches it should be a good approximation

stepi = []
lossi = []

for i in range(40000):
  # minibatch construct --
  ix = torch.randint(0,Xtr.shape[0],(32,))
  # forward pass ---------
  emb = C[Xtr[ix]] # (32,3,2)
  h = torch.tanh(emb.view(-1,6) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Ytr[ix])
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  if i < 30000:
    lr = 0.1
  else:
    lr = 0.01
  for p in parameters:
    p.data += -lr * p.grad

  # track stats
  stepi.append(i)
  lossi.append(loss.item())

print(loss.item())
plt.plot(stepi,lossi)
# %%
# similar loss for train and dev sets, we are underfitting the model!
emb = C[Xdev]
h = torch.tanh(emb.view(-1,6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits,Ydev)
loss
# %%
# re-initialize, with a larger hidden layer
C  = torch.randn((27,2))
W1 = torch.randn((6,300))
b1 = torch.randn((300))
W2 = torch.randn((300,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True
# %%
stepi = []
lossi = []

for i in range(90000):
  # minibatch construct --
  ix = torch.randint(0,Xtr.shape[0],(32,))
  # forward pass ---------
  emb = C[Xtr[ix]] # (32,3,2)
  h = torch.tanh(emb.view(-1,6) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Ytr[ix])
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  if i < 30000:
    lr = 0.1
  elif i < 60000:
    lr = 0.05
  else:
    lr = 0.01
  for p in parameters:
    p.data += -lr * p.grad

  # track stats
  stepi.append(i)
  lossi.append(loss.item())

print(loss.item())
plt.plot(stepi,lossi)
# %%
emb = C[Xtr]
h = torch.tanh(emb.view(-1,6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits,Ytr)
loss
print(f'train loss: {loss.item()}')
# similar loss for train and dev sets, we are underfitting the model!
emb = C[Xdev]
h = torch.tanh(emb.view(-1,6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits,Ydev)
loss
print(f'dev   loss: {loss.item()}')
# this is slightly better, but not too much the bottleneck could be the C matrix
# dimension
# %%
# visualize the embeddings trained by the network
# where are they actualized??
plt.figure(figsize=(8,8))
plt.scatter(C[:,0].data,C[:,1].data,s=200)
for i in range(C.shape[0]):
  plt.text(C[i,0].item(), C[i,1].item(),itos[i]
           ,ha="center",va='center',color='white')

# clustering of vowels and separation of q, . and y
# %%
# re-initialize, with a larger hidden layer and larger embeddings
cdim = 12
neuron_num = 200
C  = torch.randn((27,cdim))
wdim = cdim*block_size
W1 = torch.randn((wdim,neuron_num))
b1 = torch.randn((neuron_num))
W2 = torch.randn((neuron_num,27))
b2 = torch.randn((27))
parameters = [C,W1,b1,W2,b2]
print(sum(p.nelement() for p in parameters))

for p in parameters:
  p.requires_grad = True
# %%
lre   = torch.linspace(-3,0,1000)
lrs   = 10**lre
lri   = []
lossi = []
stepi = []
for i in range(100000):
  # minibatch construct --
  ix = torch.randint(0,Xtr.shape[0],(42,))
  # forward pass ---------
  emb = C[Xtr[ix]] # (32,3,10)
  h = torch.tanh(emb.view(-1,wdim) @ W1 + b1)
  logits = h @ W2 + b2
  counts = logits.exp()
  loss   = F.cross_entropy(logits, Ytr[ix])
  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  if i < 50000:
    lr = 0.1
  elif i < 90000:
    lr = 0.05
  else:
    lr = 0.01
  for p in parameters:
    p.data += -lr * p.grad

  # track stats
  stepi.append(i)
  lossi.append(loss.log10().item())

print(loss.item())
plt.plot(stepi,lossi)
# %%
emb = C[Xtr]
h = torch.tanh(emb.view(-1,wdim) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits,Ytr)
loss
print(f'train loss: {loss.item()}')
# similar loss for train and dev sets, we are underfitting the model!
emb = C[Xdev]
h = torch.tanh(emb.view(-1,wdim) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits,Ydev)
loss
print(f'dev   loss: {loss.item()}')
# %%
# sampling
for _ in range(20):
  out = []
  context = [0] * block_size
  while True:
    emb = C[torch.tensor([context])]
    h   = torch.tanh(emb.view(1,-1) @ W1 + b1)
    logits= h @ W2 + b2
    probs = F.softmax(logits,dim=1)
    ix    = torch.multinomial(probs,num_samples=1).item()
    context = context[1:] + [ix]
    out.append(ix)
    if ix == 0:
      break
  print(''.join(itos[i] for i in out))
# %%
# E01: Tune the hyperparameters of the training to beat my validation loss 2.2
#      - done!
# E02: I was not careful with the intialization of the network in this video.
#     (1) What is the loss you'd get if the predicted probabilities at
#         initialization were perfectly uniform? What loss do we achieve?
#         -  equal probabilities (1/27) mean a loss of -log(1/27)~3.29
#     (2) Can you tune the initialization to get a starting loss that is much
#         more similar to O(1)?
#         - we can squash the probabilities, by essentially lowering the
#           variance by multiplying the output weights by a small number
#           e.g. W2 = torch.randn(neuron_num,27) * 0.01
#         - additionally, we can do the same for W1 under the consideration
#           that if we take the scaling to be too small, the tanh(x)~x and the
#           nonlinearity of the network disappears. It is customary to take the
#           scaling according to the square root of the number of inputs:
#           e.g. W1 = torch.randn(wdim,neuron_num) / (wdim**0.5)
#         - actually because tanh(x) squashes data inward tanh(+/-x>>1) = +/-1
#           with a gradient = 0, it is customary to multiply by a factor of
#           (5/3) when initializing for a tanh(x) activation function!
# conclusion for E02, think about the operations being performed as functions
# there is no more mystery than this (for now)
# E03: Read the Bengio et al 2003 paper (link above), implement and try any idea
#      from the paper. Did it work?
