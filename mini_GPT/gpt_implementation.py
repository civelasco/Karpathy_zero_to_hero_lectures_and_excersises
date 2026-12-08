# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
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
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_emb         = 384
n_head        = 6
n_layer       = 6
dropout       = 0.2

# =============================================================================
# %%
# read it in to inspect it
with open('input.txt','r',encoding='utf-8') as f:
    text = f.read()
# here are all the unique characters
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi   = {ch:i for i,ch in enumerate(chars)}
itos   = {i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s] 
decode = lambda l: ''.join([itos[i] for i in l])

# train and test splits
data = torch.tensor(encode(text),dtype = torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data   = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data)-block_size,(batch_size,))
    x  = torch.stack([data[i:i+block_size] for i in ix])
    y  = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # move the batch to the same device as the model
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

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
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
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
model = BigramLanguageModel()
m     = model.to(device)

#create pytorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f},",
                             f"val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# %%
# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))

# %%
