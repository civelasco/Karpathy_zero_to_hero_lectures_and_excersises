# %%
import math
import random

# %%
words = open(r'names.txt','r').read().splitlines()
print(min(len(w) for w in words))
print(max(len(w) for w in words))
# bigram - we only look at the letter that comes before for predictions
# b will be a dictionary where the bigram is the key and the value is the freq
b = {}
for w in words:
  # <S> and <E> are monograms for the start and end
  chs = ['<S>'] + list(w) + ['<E>']
  for ch1,ch2 in zip(chs,chs[1:]):
    bigram = (ch1,ch2)
    b[bigram] = b.get(bigram,0)+1
    # print(ch1,ch2)
#%%
import torch
# we have 26 possible letters and 2 special characters
N = torch.zeros((28,28),dtype = torch.int32)
# these are the possible values that the data can take
chars = sorted(list(set(''.join(words))))
# we now make a dictionary indexing the letters with indices
# s -> i (string to index, i gues?)
stoi = {s:i for i,s in enumerate(chars)}
stoi['<S>'] = 26; stoi['<E>'] = 27
# we create the array that counts the frequency of the bigrams
for w in words:
  chs = ['<S>'] + list(w) + ['<E>']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    N[ix1,ix2] += 1
# %%
# we plot the frequency
from ast import increment_lineno
import matplotlib.pyplot as plt
plt.imshow(N)
# %%
# to get better visualization...
# we begin by mapping the indices back to the letters
itos = {i:s for s,i in stoi.items()}
plt.figure(figsize=(16,16))
plt.imshow(N,cmap='Blues')
for i in range(28):
  for j in range(28):
    chstr = itos[i] + itos[j]
    # overlay bigram with corresponding square
    plt.text(j,i,chstr,ha='center',va='bottom',color='gray')
    # also show the frequency
    # .item() is there because N is a torch tensor while N.item() is an int
    plt.text(j,i,N[i,j].item(),ha='center',va='top',color='gray')
plt.axis('off')
# %%
# we have two columns full of zeros, the one where the bigram starts with <E>
# and the one where it ends with <S>, we should clean this up
# also, the <...> notation makes everything packed in the cells, we switch to
# new notation, only having one special character '.'

N = torch.zeros((27,27),dtype = torch.int32)

chars = sorted(list(set(''.join(words))))
# we instead set the special character at index 0
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}

# we create the array that counts the frequency of the bigrams
for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    N[ix1,ix2] += 1
# %%
plt.figure(figsize=(16,16))
plt.imshow(N,cmap='Blues')
for i in range(27):
  for j in range(27):
    chstr = itos[i] + itos[j]
    # overlay bigram with corresponding square
    plt.text(j,i,chstr,ha='center',va='bottom',color='gray')
    # also show the frequency
    # .item() is there because N is a torch tensor while N.item() is an int
    plt.text(j,i,N[i,j].item(),ha='center',va='top',color='gray')
plt.axis('off')
# %%
# now we create a probability from the frequencies
p = N[0].float()
p = p / p.sum()
p
#%%
# Generator turns the system deterministic according to a seed
g = torch.Generator().manual_seed(2147483647)
ix = torch.multinomial(p,num_samples=1,replacement=True,generator=g).item()
itos[ix]
# %%
P = N.float()
# keepdim = False squeezes out the dimension of sum, with True it only collapses
#           it and leaves the dimension as a 1-length dimension
P = P / P.sum(1,keepdim = True)
# the / operation works because the two arrays (P and P.sum) have the same len
# in one dimension and because the len of the other dim is 1 for P.sum

# this last issue belongs to the broadcasting topic, and is quite important
# with keepdim = True: 27,27 and 27,1
# with keepdim = False: 27,27 and 27, pytorch interprets as 27,27 and 1,27
# this will give a different (and wrong) result because the normalization will
# be off where we normalize the columns instead of the rows.
# %%
g = torch.Generator().manual_seed(2147483647)
for i in range(20):
  ix = 0
  out = []
  while True:
    p = P[ix]
    ix = torch.multinomial(p,num_samples=1,replacement=True,generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print(''.join(out))
# %%
# we look at the bigram probability. With 27 options, the untrained probability
# would be ~1/27 -> 4%, anything above that means we learnt something

log_likelihood = 0.0
n = 0
for w in words [:3]:
  chs = ['.'] + list(w) + ['.']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1,ix2]
    logprob = torch.log(prob)
    N[ix1,ix2] += 1
    log_likelihood += logprob
    n += 1
    print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')

print(f'{log_likelihood=}')
nll = -log_likelihood
print(f'{nll=}')
nnll = nll/n # average negative log likelihood, our loss function
# %%
# GOAL: minimizing the average negative log likelihood (maximize likelihood)
# bigrams that have 0.0 probability will NEVER be output in the system
# to solve this we do model smoothing, adding one artificially

P = (N+1).float()
P /= P.sum()

log_likelihood = 0.0
n = 0
for w in words [:3]:
  chs = ['.'] + list(w) + ['.']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1,ix2]
    logprob = torch.log(prob)
    N[ix1,ix2] += 1
    log_likelihood += logprob
    n += 1
    print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')

print(f'{log_likelihood=}')
nll = -log_likelihood
print(f'{nll=}')
nnll = nll/n
# %%
# NOW we cast this problem into a Neural Network framework
# create the training set of bigrams
# we create the array that counts the frequency of the bigrams (x,y)
# we input the monogram x and try to predict the monogram y
xs,ys = [], []

for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    # print(ch1,ch2)
    xs.append(ix1)
    ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
# %%
import torch.nn.functional as F
# one_hot encodes the integers into vectors, turns a number into a vector with a
# 1 in the position of the index and 0s everyone else

# encoding the data to pass into a neural net
xenc = F.one_hot(xs,num_classes=27).float()
xenc.dtype
# %%
# we define the weights (initially random) in the matrix W
# we use a single layer network of 27 neurons

W = torch.randn((27,27)) # randn -> random by normal distribution

# forward pass in the one layer network
xenc@W # weights * xvals summed, the input in the neurons!

# actual forward pass ----------------------------------------------------------

# we get positive and negative numbers from the matmul, because the values
# correspond to the log of the counts
logits = xenc @ W

# we take exp logits to get the actual counts
# -> this is called a softmax operation

counts = logits.exp()
probs  = counts/counts.sum(1,keepdims=True)
probs
# we not have inputs that we plug into differentiable operations that we can
# backpropagate into
# %%
nlls = torch.zeros(5)
for i in range(5):
  x = xs[i].item()
  y = ys[i].item()
  print('-------------------')
  print(f'bigram example {i+1}: {itos[x]}{itos[y]} (indexes {x},{y})')
  print('input to the neural net: ', x)
  print('output probabilities from the neural net: ', probs[i])
  print('label (actual next character): ', y)
  p = probs[i,j]
  print('Probability assigned by the net to the correct character:', p.item())
  logp = torch.log(p)
  print('log likelihood: ', logp.item())
  nll = -logp
  print('neg log likelihood: ',nll.item())

print('====================')
print('average negative log likelihood, i.e. loss=',nll.mean().item())
# %%
# we have guessed the weights and the probability came to ~2.6 (will
# change due to randomness). Now that we have the loss funciton we can
# do gradient descent

# we use only the first 5 characters (first name)
xs = xs[:5]
ys = ys[:5]
W = torch.randn((27,27),requires_grad=True)
# %%
# forward pass -----------------------------------------------------------------
xenc   = F.one_hot(xs, num_classes = 27).float()
logits = xenc @ W
counts = logits.exp()
probs = counts / counts.sum(1,keepdims=True)
# we look at probs in the positions of ys for the first 5 xs
# we use only 5 characters
# this plugs the probabilities the network assigns to the next character
loss = -probs[torch.arange(5),ys].log().mean()
print(loss.item())

# backward pass ----------------------------------------------------------------
W.grad = None # set gradient to zero, VERY IMPORTANT
loss.backward()

# update -----------------------------------------------------------------------
W.data += -0.1 * W.grad
# %%
# iterate
# forward pass -----------------------------------------------------------------
xenc   = F.one_hot(xs, num_classes = 27).float()
logits = xenc @ W
counts = logits.exp()
probs = counts / counts.sum(1,keepdims=True)
# we look at probs in the positions of ys for the first 5 xs
# we use only 5 characters
# this plugs the probabilities the network assigns to the next character
loss = -probs[torch.arange(5),ys].log().mean()
print(loss.item()) # loss decreases!!
# %%
# now we do the correct program
# initializing
xs,ys = [], []
for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1,ch2 in zip(chs,chs[1:]):
    ix1 = stoi[ch1]; ix2 = stoi[ch2]
    xs.append(ix1); ys.append(ix2)
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print('number of examples: ', num)

# initialize the network
W = torch.randn((27,27),requires_grad=True)
# %%
# gradient descent
for k in range(100):
  # forward pass
  xenc   = F.one_hot(xs,num_classes = 27).float() #input, hot-encoding
  logits = xenc@W #predict log-counts
  counts = logits.exp()
  probs = counts/counts.sum(1,keepdims=True)
  loss  = - probs[torch.arange(num), ys].log().mean()
  ktmpprev = (k-1)//10
  ktmpcurr = k//10
  # we only print the steps that are divisible by 10
  if ktmpprev != ktmpcurr:
    print(loss.item())

  # backward pass
  W.grad = None
  loss.backward()

  # update
  W.data += -50*W.grad

# we end up getting more or less the same loss from the counting approach
# this is because we are not adding additional information to the system
# W exponentiated (at the end of optimization) should correspond to the counts!

# the gradient approach is much more flexible
