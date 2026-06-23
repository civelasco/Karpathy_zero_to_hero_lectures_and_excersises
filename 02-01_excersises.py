# %%
import torch
import torch.nn.functional as F
import random
# %%
words = open(r'names.txt','r').read().splitlines()
# %%
# E01: train a trigram language model, i.e. take two characters as an input to
# predict the 3rd one. Feel free to use either counting or a neural net.
# Evaluate the loss; Did it improve over a bigram model?
#%%
chars     = sorted(list(set(''.join(words))))
stoi      = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos      = {i:s for s,i in stoi.items()}

bigrams = [ch1+ch2 for ch1 in ['.']+chars for ch2 in ['.']+chars]
btoi      = {b:i for i,b in enumerate(bigrams)}
xs,ys = [],[]

for w in words:
  chs = ['.'] + ['.'] + list(w) + ['.'] # we add .. at the start to be able to
                                        # predict the first letters
  for bi1,bi2,ch in zip(chs,chs[1:],chs[2:]):
    b   = bi1+bi2
    ix1 = btoi[b ]
    ix2 = stoi[ch]
    xs.append(ix1)
    ys.append(ix2)
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print(f'number of elements: {num}')

W = torch.randn((27*27,27),requires_grad=True)
# %%
# forward pass
for k in range(100):
  xenc   = F.one_hot(xs,num_classes=27*27).float()
  logits = xenc @ W
  counts = logits.exp()
  probs  = counts/counts.sum(1,keepdims=True)
  loss   = - probs[torch.arange(num),ys].log().mean() # + 0.01*(W**2).mean()
  if k%10 == 0:
    print(f'loss for {k} steps: {loss.data:.4f}')

  W.grad = None
  loss.backward()

  W.data += - 150 * W.grad
print(f'final loss: {loss.data:.4f}')
# in the end the loss seems to end up being similar to that of the bigram model
# %%
# sampling

for i in range(20):
    out = ['.', '.']
    ix = btoi['..']
    while True:
        ix = ''.join(out[-2:])
        ix = btoi[''.join(out[-2:])]
        xenc = F.one_hot(torch.tensor([ix]), num_classes=729).float()
        logits = xenc @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdims=True)


        ix = torch.multinomial(p, num_samples=1, replacement = True).item()
        out.append(itos[ix])
        if ix == 0:
            break

    print(''.join(out))
# %%
# E02: split up the dataset randomly into 80% train set, 10% dev set, 10% test
# set. Train the bigram and trigram models only on the training set. Evaluate
# them on dev and test splits. What can you see?
# %%
# first we do the random splitting
words_shffl = words
random.shuffle(words_shffl)
nwords = len(words)
ntra   = int(nwords*0.8)
noth   = int(nwords*0.1)
# the splitting should leave no stray words, so we check if we missed one and
# add it if that is the case
if nwords-(ntra+2*noth) != 0:
  # since we are splitting the training and dev into 10%'s we want them to have
  # the same number of words, so noth should be even!
  if noth%2 == 0:
    ntra += 1
  else:
    noth += 1
tra_words = words_shffl[:ntra]
dev_words = words_shffl[ntra:ntra+noth]
tst_words = words_shffl[ntra+noth:]
# %%
# initialization train set
xs_tr,ys_tr = [],[]

for w in tra_words:
  chs = ['.'] + ['.'] + list(w) + ['.']
  for bi1,bi2,ch in zip(chs,chs[1:],chs[2:]):
    b   = bi1+bi2
    ix1 = btoi[b ]
    ix2 = stoi[ch]
    xs_tr.append(ix1)
    ys_tr.append(ix2)
xs_tr = torch.tensor(xs_tr)
ys_tr = torch.tensor(ys_tr)
num_tr = xs_tr.nelement()
print(f'number of elements (full) : {num}')
print(f'number of elements (train): {num_tr}')

W = torch.randn((27*27,27),requires_grad=True)
# %%
# forward pass
for k in range(100):
  xenc   = F.one_hot(xs_tr,num_classes=27*27).float()
  logits = xenc @ W
  counts = logits.exp()
  probs_tr  = counts/counts.sum(1,keepdims=True)
  loss_tr   = - probs_tr[torch.arange(num_tr),ys_tr].log().mean()
  if k%10==0:
    print(f'loss for {k} steps: {loss_tr.data:.4f}')

# backward pass
  W.grad = None
  loss_tr.backward()
# gradient descent
  W.data += - 150 * W.grad
print(f'final loss: {loss_tr.data:.4f}')
# %%
# initialize dev and test sets
xs_dv,ys_dv = [],[]
xs_ts,ys_ts = [],[]

for w in dev_words:
  chs = ['.'] + ['.'] + list(w) + ['.']
  for bi1,bi2,ch in zip(chs,chs[1:],chs[2:]):
    b   = bi1+bi2
    ix1 = btoi[b ]
    ix2 = stoi[ch]
    xs_dv.append(ix1)
    ys_dv.append(ix2)
for w in tst_words:
  chs = ['.'] + ['.'] + list(w) + ['.']
  for bi1,bi2,ch in zip(chs,chs[1:],chs[2:]):
    b   = bi1+bi2
    ix1 = btoi[b ]
    ix2 = stoi[ch]
    xs_ts.append(ix1)
    ys_ts.append(ix2)
xs_dv  = torch.tensor(xs_dv)
ys_dv  = torch.tensor(ys_dv)
num_dv = xs_dv.nelement()
xs_ts  = torch.tensor(xs_ts)
ys_ts  = torch.tensor(ys_ts)
num_ts = xs_ts.nelement()
print(f'number of elements (full): {num}')
print(f'number of elements (dev) : {num_dv}')
print(f'number of elements (test): {num_ts}')

xenc_dev = F.one_hot(xs_dv,num_classes = 27*27).float()
logits  = xenc_dev @ W
counts  = logits.exp()
probs_dv= counts/counts.sum(1,keepdims=True)
loss_dv = - probs_dv[torch.arange(num_dv),ys_dv].log().mean()

xenc_tst = F.one_hot(xs_ts,num_classes = 27*27).float()
logits  = xenc_tst @ W
counts  = logits.exp()
probs_ts= counts/counts.sum(1,keepdims=True)
loss_ts = - probs_ts[torch.arange(num_ts),ys_ts].log().mean()

print(f'the loss on the train data is {loss_tr.data}')
print(f'the loss on the dev   data is {loss_dv.data}')
print(f'the loss on the test  data is {loss_ts.data}')

# from what I see the loss in the three data sets is approximately the same...
# it is slightly larger for the smaller sets, but it is not terrible.
# %%
# E03: use the dev set to tune the strength of smoothing (or regularization) for
# the trigram model - i.e. try many possibilities and see which one works best
# based on the dev set loss. What patterns can you see in the train and dev set
# loss as you tune this strength? Take the best setting of the smoothing and
# evaluate on the test set once and at the end. How good of a loss do you
# achieve?
# %%
g_smooth  = [0.000001,0.00001,0.0001,0.001,0.01]
loss_best = 100
loss_final= 10
for g in g_smooth:
  W_tr = torch.randn((27*27,27),requires_grad=True)
  # forward pass
  for k in range(100):
    xenc   = F.one_hot(xs_tr,num_classes=27*27).float()
    logits = xenc @ W_tr
    counts = logits.exp()
    probs_tr  = counts/counts.sum(1,keepdims=True)
    loss_tr   = (- probs_tr[torch.arange(num_tr),ys_tr].log().mean()
                + g * (W_tr**2).mean())

  # backward pass
    W_tr.grad = None
    loss_tr.backward()
  # gradient descent
    W_tr.data += - 250 * W_tr.grad

  print(f'g = {g}: final loss (train) = {loss_tr:.4f}')

  xenc_dev = F.one_hot(xs_dv,num_classes = 27*27).float()
  logits  = xenc_dev @ W_tr
  counts  = logits.exp()
  probs_dv= counts/counts.sum(1,keepdims=True)
  loss_dv = - probs_dv[torch.arange(num_dv),ys_dv].log().mean()
  loss_final = loss_dv.data
  print(f'         final loss (dev)   = {loss_final:.4f}')
  if loss_final < loss_best:
    loss_best = loss_final
    W_best = W_tr
#%%
xenc_tst = F.one_hot(xs_ts,num_classes = 27*27).float()
logits  = xenc_tst @ W_best
counts  = logits.exp()
probs_ts= counts/counts.sum(1,keepdims=True)
loss_ts = - probs_ts[torch.arange(num_ts),ys_ts].log().mean()

print(f'the loss on the dev   data is {loss_best}')
print(f'the loss on the test  data is {loss_ts.data}')

# although the model improved for the dev data, it got worse for the test data.
# I guess this is related to the fact that we have tailored the model to better
# reproduce the dev data, but this has made it more specific due to the small
# size of this dataset.

# %%
# E04: we saw that our 1-hot vectors merely select a row of W, so producing
# these vectors explicitly feels wasteful. Can you delete our use of F.one_hot
# in favor of simply indexing into rows of W?

# yes, indeed the one hot vectors only purpose is to project the W matrix, so
# indexing should play the same role
# %%
# E05: look up and use F.cross_entropy instead. You should achieve the same
# result. Can you think of why we'd prefer to use F.cross_entropy instead?

# This function together with doing the manual index projection of W packages
# all the math we manually programmed, with the added benefits of a carefully
# programmed function (stability, efficiency, etc).
