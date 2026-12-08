#%%
import math
import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
# %%
# in this lesson we make the MLP from lectures 03/04 deeper, in a WaveNet-like
# way: we reorganize the layers into torch.nn-like modules (Embedding, Flatten,
# Sequential) and use a longer context that is fused two characters at a time.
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
# we will complexify the implementation, taking larger inputs (more character)
# and we will not feed them all to a single layer, but rather a model that 
# progressively fuses the information to make its guess
# -----> WAVENET

# we use the modules we developed during lecture 04, we will use them as 
# lego bricks
# -----------------------------------------------------------------------------
class Linear:
  def __init__(self,fan_in,fan_out,bias=True):
    self.weight = torch.randn((fan_in,fan_out)) / fan_in**0.5
    self.bias = torch.zeros(fan_out) if bias else None

  def __call__(self,x):
    self.out = x @ self.weight
    if self.bias is not None:
      self.out += self.bias
    return self.out

  def parameters(self):
    return [self.weight] + ([] if self.bias is None else [self.bias])


# -----------------------------------------------------------------------------
class BatchNorm1d:
  def __init__(self,dim,eps=1e-5,momentum=0.1):
    self.eps      = eps
    self.momentum = momentum
    self.training = True
    # parameters (trained with backprop)
    self.gamma    = torch.ones(dim)  # gain
    self.beta     = torch.zeros(dim) # bias
    # buffers (trained with a running momentum update)
    self.running_mean = torch.zeros(dim)
    self.running_var  = torch.ones(dim)
  def __call__(self,x):
    # calculate the forward pass
    if self.training:
      xmean = x.mean(0,keepdim = True) # batch mean
      xvar  = x.var( 0,keepdim = True) # batch variance
    else:
      xmean = self.running_mean
      xvar  = self.running_var
    xhat = (x-xmean)/torch.sqrt(xvar+self.eps)
    self.out = self.gamma * xhat + self.beta
    # update the buffers
    if self.training:
      with torch.no_grad():
        self.running_mean = ((1-self.momentum) * self.running_mean
                                           + self.momentum * xmean)
        self.running_var  = ((1-self.momentum) * self.running_var
                                           + self.momentum * xvar)
    return self.out

  def parameters(self):
    return [self.gamma,self.beta]


# -----------------------------------------------------------------------------
class Tanh:
  def __call__(self,x):
    self.out = torch.tanh(x)
    return self.out
  def parameters(self):
    return []

# =============================================================================
# we program the two operations we perform to embed the matrices as blocks
# both exist in pytorch
# -----------------------------------------------------------------------------
class Embedding: 
  def __init__(self,num_embedding,embedding_dim):
    self.weight = torch.randn((num_embedding,embedding_dim))
  
  def __call__(self,IX):
    self.out = self.weight[IX]
    return self.out
  
  def parameters(self):
    return [self.weight]
  
# -----------------------------------------------------------------------------
class Flatten:
  def __call__(self,x):
    self.out = x.view(x.shape[0],-1)
    return self.out
  def parameters(self):
    return []

# -----------------------------------------------------------------------------
class Sequential:
  
  def __init__(self,layers):
    self.layers = layers
  def __call__(self,x):
    for layer in self.layers:
      x = layer(x)
    self.out = x
    return self.out
  def parameters(self):
    # get parameters of all layers and stretch them out into one list
    return [p for layer in self.layers for p in layer.parameters()]

# %%
n_embd   = 10
n_hidden = 200

model = Sequential([
  Embedding(vocab_size,n_embd), Flatten(),
  Linear(n_embd * block_size, n_hidden, bias = False), BatchNorm1d(n_hidden),
  Tanh(), Linear(n_hidden,vocab_size),
])

with torch.no_grad():
  model.layers[-1].weight *= 0.1 # last layer makes less confident

# parameter init
parameters = model.parameters()
print(sum(p.nelement() for p in parameters)) # total number of parameters
for p in parameters:
  p.requires_grad = True

# %%
# same optimization

max_steps = 200000
batch_size= 32
lossi     = []
ud        = []

for i in range(max_steps):

  # minibatch construct
  ix = torch.randint(0,Xtr.shape[0],(batch_size,))
  Xb,Yb = Xtr[ix], Ytr[ix]

  # 
  # forward pass
  logits = model(Xb)
  loss   = F.cross_entropy(logits,Yb)

  # backward pass
  for layer in model.layers:
    layer.out.retain_grad() # AFTER_DEBUG: would take out retain_grad
  for p in parameters:
    p.grad = None
  loss.backward()

  # update
  lr = 0.1 if i < 100000 else 0.01
  for p in parameters:
    p.data += - lr * p.grad

  # track stats
  if i % 20000 == 0:
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())
  with torch.no_grad():
    ud.append([(lr*p.grad.std()/p.data.std()).log10().item()
              for p in parameters])
  if i >= 999:
    break # AFTER_DEBUG: would take to run full optimization
print(loss.item())
# %%
# this is much nicer than plotting the full loss, we take a smoothing 
# of the loss. Remember: -1 makes pytorch infer the dimension (!)
loss_mean = torch.tensor(lossi).view(-1,1000).mean(1)
plt.plot(loss_mean)
# %%
for layer in model.layers:
  layer.training = False
# %%
# evaluate the loss
def split_loss(split):
  x,y = {
      'train': (Xtr ,Ytr),
      'val'  : (Xdev,Ydev),
      'test' : (Xte ,Yte),
  }[split]
  logits = model(x)
  loss   = F.cross_entropy(logits,y)
  print(split,loss.item())

split_loss('train')
split_loss('val')
split_loss('test')

# %%
# =============================================================================
# because the values of the three are similar, we know that we are not 
# overfitting which means that we can expand the model a bit more!
# 
# as mentioned in the beginning, what we will do is slowly merge the 
# information from consecutive elements, rather than collapsing everything at 
# once.
# To do so, we will parallelize part of the processing. Consider if we have an
# 8 dimensional vector (1,2,3,4,5,6,7,8) what we will do is to separate it into
# dimensional batches (1,2) (3,4) (5,6) (7,8) and process these batches in 
# parallel. To do so, we must modify the Flatten layer so that instead of 
# returning tensors of the form [x,y] it gives [x',y',z'], where x',y' are now 
# sort of two batch dimensions, where x' * y' = x from the previous Flatten.
#==============================================================================

# -----------------------------------------------------------------------------
class FlattenConsecutive:
  # n is the number of subsets in which we will separate the batches
  def __init__(self,n):
    self.n = n
  def __call__(self,x):
    B,T,C    = x.shape
    # self.out = x.view(B,-1) # what we had before
    x = x.view(B,T//self.n,C*self.n)
    # we want to be careful not to have a spurious dimension, we use squeeze 
    # which "deletes" this dimension in case it is redundant
    if x.shape[1] == 1: 
      x = x.squeeze(1)
    self.out = x
    return self.out
  
  def parameters(self):
    return []

# -----------------------------------------------------------------------------
# for this new architecture, we have to also modify BatchNorm1d, because our 
# current version assumes that the input is 2 dimensional. The batchnorm is 
# then not normalizing over all the dimensions, which is what we actually want
# To get the correct result we simply replace x.mean(0,...) with 
# x.mean((0,1),...), which will perform the mean over both dimensions. We must 
# do the same for the variance/std. By doing this, we go from taking the mean 
# or variance for N elements to N*L, where L is the number of the inputs we are
# mixing
# NOTE: pytorchs BatchNorm1d API's is different in that it expects input of 
# form (N,C,L) while we are using (N,L,C), where the dimension of C is the last 
# one 
class BatchNorm1d:
  def __init__(self,dim,eps=1e-5,momentum=0.1):
    self.eps      = eps
    self.momentum = momentum
    self.training = True
    # parameters (trained with backprop)
    self.gamma    = torch.ones(dim)  # gain
    self.beta     = torch.zeros(dim) # bias
    # buffers (trained with a running momentum update)
    self.running_mean = torch.zeros(dim)
    self.running_var  = torch.ones(dim)
  def __call__(self,x):
    # calculate the forward pass
    if self.training:
      if x.ndim == 2:
        dim = 0
      elif x.ndim == 3:
        dim = (0,1)
      xmean = x.mean(dim,keepdim = True) # batch mean
      xvar  = x.var( dim,keepdim = True) # batch variance
      
    else:
      xmean = self.running_mean
      xvar  = self.running_var
    xhat = (x-xmean)/torch.sqrt(xvar+self.eps)
    self.out = self.gamma * xhat + self.beta
    # update the buffers
    if self.training:
      with torch.no_grad():
        self.running_mean = ((1-self.momentum) * self.running_mean
                                           + self.momentum * xmean)
        self.running_var  = ((1-self.momentum) * self.running_var
                                           + self.momentum * xvar)
    return self.out

  def parameters(self):
    return [self.gamma,self.beta]

# %%

block_size = 8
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
n_embd   = 10
n_hidden = 68
n_mix    = 2

model = Sequential([
  Embedding(vocab_size,n_embd), 
  FlattenConsecutive(n_mix), Linear(n_embd   * n_mix, n_hidden, bias = False), 
                                                BatchNorm1d(n_hidden), Tanh(), 
  FlattenConsecutive(n_mix), Linear(n_hidden * n_mix, n_hidden, bias = False), 
                                                BatchNorm1d(n_hidden), Tanh(), 
  FlattenConsecutive(n_mix), Linear(n_hidden * n_mix, n_hidden, bias = False), 
                                                BatchNorm1d(n_hidden), Tanh(), 
  Linear(n_hidden,vocab_size),
])

with torch.no_grad():
  model.layers[-1].weight *= 0.1 # last layer makes less confident

# parameter init
parameters = model.parameters()
print(sum(p.nelement() for p in parameters)) # total number of parameters
for p in parameters:
  p.requires_grad = True

# %%
# same optimization
max_steps = 200000
batch_size= 32
lossi     = []
ud        = []

for i in range(max_steps):

  # minibatch construct
  ix = torch.randint(0,Xtr.shape[0],(batch_size,))
  Xb,Yb = Xtr[ix], Ytr[ix]

  # 
  # forward pass
  logits = model(Xb)
  loss   = F.cross_entropy(logits,Yb)

  # backward pass
  for layer in model.layers:
    layer.out.retain_grad() # AFTER_DEBUG: would take out retain_grad
  for p in parameters:
    p.grad = None
  loss.backward()

  # update
  lr = 0.1 if i < 100000 else 0.01
  for p in parameters:
    p.data += - lr * p.grad

  # track stats
  if i % 20000 == 0:
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())
  with torch.no_grad():
    ud.append([(lr*p.grad.std()/p.data.std()).log10().item()
              for p in parameters])
#   if i >= 1000:
#     break # AFTER_DEBUG: would take to run full optimization
print(loss.item())
loss_mean = torch.tensor(lossi).view(-1,1000).mean(1)
plt.plot(loss_mean)
# %%
for layer in model.layers:
  layer.training = False
# %%
# evaluate the loss
def split_loss(split):
  x,y = {
      'train': (Xtr ,Ytr),
      'val'  : (Xdev,Ydev),
      'test' : (Xte ,Yte),
  }[split]
  logits = model(x)
  loss   = F.cross_entropy(logits,y)
  print(split,loss.item())

split_loss('train')
split_loss('val')
split_loss('test')
