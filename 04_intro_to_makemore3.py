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
n_embd   = 10  # dimension of the char embedding vectors
n_hidden = 200 # number of neurons in hidden layer

# as we saw in the excersise of the last lesson, the initialization as we did
# was not optimal. The equally distributed probability -log(1/27)~3.29 is way
# smaller (usually) than the loss of the randn (W2,b2) when making the first
# forward pass. Again, the idea is essentially to make W2 and b2 to be smaller
# by multiplying by some small scaling factor.
# for the activation function (W1,b1), there is a similar problem, with the
# caveat that if we go too small, we loose the nonlinearity of the neural net.
# worst thing that can happen is having a dead neuron, where no input activates
# a given neuron (giving tanh(x) = +/-1 for all inputs x).

C  = torch.randn((vocab_size,n_embd))
fan_in = n_embd*block_size
gain   = 5/3
W1 = torch.randn((fan_in,n_hidden)) * gain / fan_in**0.5
# using a bias + bias normalization is redundant
# b1 = torch.randn((n_hidden)) * 0.01
W2 = torch.randn((n_hidden,vocab_size)) * 0.01
b2 = torch.randn((vocab_size)) * 0.0
bngain  = torch.ones( (1,n_hidden))
bnbias  = torch.zeros((1,n_hidden))
bnmean_running = torch.zeros((1,n_hidden))
bnstd_running  = torch.ones(( 1,n_hidden))
parameters = [C,W1,W2,b2,bngain,bnbias]
sum(p.nelement() for p in parameters)

for p in parameters:
  p.requires_grad = True

# %%

max_steps  = 200000
batch_size = 32
lossi = []

for i in range(max_steps):
  # minibarch construct --
  ix = torch.randint(0,Xtr.shape[0],(batch_size,))
  Xb,Yb = Xtr[ix], Ytr[ix]

  # forward pass ---------
  emb     = C[Xb] # embed characters into vectors
  embcat  = emb.view(emb.shape[0],-1)
  # linear layer --------
  hpreact = embcat @ W1
  # batch norm layer ----
  bnmeani = hpreact.mean(0,keepdim=True)
  bnstdi  = hpreact.std( 0,keepdim=True)
  hpreact = (bnbias + bngain * (hpreact - bnmeani) / bnstdi)
  with torch.no_grad():
    bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
    bnstd_running  = 0.999 * bnstd_running  + 0.001 * bnstdi

  # Non-linearity -------
  h       = torch.tanh(hpreact)
  logits = h @ W2 + b2
  loss   = F.cross_entropy(logits, Yb)

  # backward pass ---------
  for p in parameters:
    p.grad = None
  loss.backward()

  if i < 100000:
    lr = 0.1
  elif i < 150000:
    lr = 0.01
  else:
    lr = 0.001
  for p in parameters:
    p.data += -lr * p.grad

  # track stats
  if i % 20000 == 0:
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())
print(f'final: {loss.item():.4f}')
plt.plot(lossi)
# %%
with torch.no_grad():
  # pass the training set through
  emb = C[Xtr]
  embcat  = emb.view(emb.shape[0], -1)
  hpreact = embcat @ W1
  # measure the mean/std over the entire training set
  bnmean = hpreact.mean(0,keepdim = True)
  bnstd  = hpreact.std(0,keepdim = True)
print(bnmean - bnmean_running)
print(bnstd - bnstd_running)
# %%
@torch.no_grad() # this disables gradient tracking
def split_loss(split):
  x,y = {
      'train': (Xtr ,Ytr),
      'val'  : (Xdev,Ydev),
      'test' : (Xte ,Yte),
  }[split]
  emb    = C[x]
  embcat = emb.view(emb.shape[0],-1)
  hpreact= embcat @ W1
  hpreact= bngain * (hpreact - bnmean_running) / bnstd_running + bnbias
  h      = torch.tanh(hpreact)
  logits = h @ W2 + b2
  loss   = F.cross_entropy(logits,y)
  print(split,loss.item())

split_loss('train')
split_loss('val')
split_loss('test')
# %%
for _ in range(50):
  out     = []
  context = [0] * block_size
  while True:
    emb   = C[torch.tensor([context])]
    embcat = emb.view(emb.shape[0],-1)
    hpreact= embcat @ W1
    hpreact= bngain * (hpreact - bnmean_running) / bnstd_running + bnbias
    h      = torch.tanh(hpreact)
    logits= h @ W2 + b2
    probs = F.softmax(logits,dim=1)
    ix = torch.multinomial(probs,num_samples = 1).item()
    context = context[1:] + [ix] # this shifts the context window
                                 # and tracks the samples
    out.append(ix)
    if ix == 0:
      break
  print(''.join(itos[i] for i in out))
# %%
#Let's train a deeper network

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

class BatchNorm1d:
  def __init__(self,dim,eps=1e-5,momentum=0.1):
    self.eps      = eps
    self.momentum = momentum
    self.training = True
    # parameters (trained with backdrop)
    self.gamma    = torch.ones(dim)  # gain
    self.beta     = torch.zeros(dim) # bias
    # buffers (trained with a running momentum update)
    self.running_mean = torch.zeros(dim)
    self.running_var  = torch.ones(dim)
  def __call__(self,x):
    # calculate the forward pass
    if self.training:
      xmean = x.mean(0,keepdim = True) # batch mean
      xvar  = x.var( 0,keepdim = True) # barch variance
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

class Tanh:
  def __call__(self,x):
    self.out = torch.tanh(x)
    return self.out
  def parameters(self):
    return []

n_embd   = 10
n_hidden = 100

C = torch.randn((vocab_size,n_embd))
layers = [
    Linear(n_embd * block_size,n_hidden  ), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden,n_hidden  ), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden,n_hidden  ), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden,n_hidden  ), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden,n_hidden  ), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden,vocab_size), BatchNorm1d(vocab_size),
    ]

with torch.no_grad():
  # last layer: make less confident
  layers[-1].gamma *=0.1
  for layer in layers[:-1]:
    if isinstance(layer,Linear):
      layer.weight *=5/3

parameters = [C] + [p for layer in layers for p in layer.parameters()]
print(sum(p.nelement() for p in parameters))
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

  # forward pass
  emb = C[Xb]
  x   = emb.view(emb.shape[0],-1)
  for layer in layers:
    x = layer(x)
  loss = F.cross_entropy(x,Yb)

  # backward pass
  for layer in layers:
    layer.out.retain_grad() # AFTER_DEBUG: would take out retain_grad
  for p in parameters:
    p.grad = None
  loss.backward()

  # update
  lr = 0.1 if i < 100000 else 0.01
  for p in parameters:
    p.data += - lr * p.grad

  # track stats
  if i % 10000 == 0:
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())
  with torch.no_grad():
    ud.append([(lr*p.grad.std()/p.data.std()).log10().item()
              for p in parameters])
  if i >= 1000:
    break # AFTER_DEBUG: would take to run full optimization
# %%
# visualize histograms
plt.figure(figsize = (20,4))
legends = []
for i,layer in enumerate(layers[:-1]):
  if isinstance(layer,Tanh):
    t = layer.out
    print('layer %d (%10s): mean %+.2f, std %.2f, saturated: %.2f%%' % 
          (i, layer.__class__.__name__, t.mean(), t.std()
           , (t.abs() > 0.97).float().mean()*100))
    hy,hx = torch.histogram(t,density=True)
    plt.plot(hx[:-1].detach(),hy.detach())
    legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('activation distribution')
# without batch norm, playing with the gain now set at 5/3 shows us that this
# is the optimal value. Adding batch norm we do not have this problem!
# NOTE: the learning rate might be affected even with batch norm, which will
# require picking a new lr value.
# %%
# visualize histograms
plt.figure(figsize = (20,4))
legends = []
for i,layer in enumerate(layers[:-1]):
  if isinstance(layer,Tanh):
    t = layer.out.grad
    print('layer %d (%10s): mean %+.2f, std %.2f' % 
          (i,layer.__class__.__name__,t.mean(),t.std()))
    hy,hx = torch.histogram(t,density=True)
    plt.plot(hx[:-1].detach(),hy.detach())
    legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('gradient distribution')
# playing with the gain now set at 5/3 shows us that this is the optimal value
# we either get a shrinking or diffusion of the activations / gradients
# when using the 5/3 we instead find that the distributions remain approximately
# constand throughout the entire forward pass
# %%
plt.figure(figsize=(20,4))
legends = []
for i,p in enumerate(parameters):
  t = p.grad
  if p.ndim == 2:
    print('weight %10s | mean %+f | std %e | grad:data ratio %e' % 
          (tuple(p.shape), t.mean(), t.std(), t.std() / p.std()))
    hy,hx = torch.histogram(t,density=True)
    plt.plot(hx[:-1].detach(),hy.detach())
    legends.append(f'{tuple(p.shape)}')
plt.legend(legends)
plt.title('weigths gradient distribution');
# %%
plt.figure(figsize=(20,4))
legends = []
for i,p in enumerate(parameters):
  if p.ndim == 2:
    plt.plot([ud[j][i] for j in range(len(ud))])
    legends.append('param %d' % i)
plt.plot([0,len(ud)],[-3,-3],'k') # these ratios should be ~1e-3 if they are,
                                  # it means the learning rate is too low
plt.legend(legends)
# %%
# E01: I did not get around to seeing what happens when you initialize all 
# weights and biases to zero. Try this and train the neural net. You might 
# think either that 1) the network trains just fine or 2) the network doesn't
# train at all, but actually it is 3) the network trains but only partially,
# and achieves a pretty bad final performance. Inspect the gradients and 
# activations to figure out what is happening and why the network is only 
# partially training, and what part is being trained exactly.
# E02: BatchNorm, unlike other normalization layers like LayerNorm/GroupNorm 
# etc. has the big advantage that after training, the batchnorm gamma/beta can
# be "folded into" the weights of the preceeding Linear layers, effectively 
# erasing the need to forward it at test time. Set up a small 3-layer MLP with 
# batchnorms, train the network, then "fold" the batchnorm gamma/beta into the 
# preceeding Linear layer's W,b by creating a new W2, b2 and erasing the batch 
# norm. Verify that this gives the same forward pass during inference. i.e. we 
# see that the batchnorm is there just for stabilizing the training, and can be
#  thrown out after training is done! pretty cool.
