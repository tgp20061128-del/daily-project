"""Day44 手写 Transformer: 注意力/多头/位置编码/解码器, 字符级语言模型实测.
不调用 nn.Transformer, 全部手写, 对应 Attention Is All You Need."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return attn @ V, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(d_model, d_model) for _ in range(4))
    def forward(self, x, mask=None):
        B, T, C = x.shape
        def split(t): return t.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        Q, K, V = split(self.W_q(x)), split(self.W_k(x)), split(self.W_v(x))
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        return self.W_o(out.transpose(1, 2).contiguous().view(B, T, C)), attn

def sinusoidal_positional_encoding(T, d_model):
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(T, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(), nn.Linear(4 * d_model, d_model))
    def forward(self, x):
        T = x.size(1)
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
        a, _ = self.attn(self.ln1(x), mask)
        x = x + a
        return x + self.ffn(self.ln2(x))

class MiniGPT(nn.Module):
    def __init__(self, vocab, d_model=64, n_heads=4, n_layers=2, block=32):
        super().__init__()
        self.block = block
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.Sequential(*[DecoderBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)
    def forward(self, idx, targets=None):
        x = self.emb(idx) + sinusoidal_positional_encoding(idx.size(1), self.emb.embedding_dim)
        logits = self.head(self.ln(self.blocks(x)))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, n):
        for _ in range(n):
            logits, _ = self(idx[:, -self.block:])
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        return idx

TEXT = ("the transformer reads every word at once. attention lets each word "
        "look at the words that matter. query asks, key advertises, value answers. ") * 40

def train_and_generate(steps=400):
    torch.manual_seed(0)
    chars = sorted(set(TEXT)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in TEXT])
    model = MiniGPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    losses = []
    for step in range(steps):
        ix = torch.randint(len(data) - 33, (32,), generator=g)
        xb = torch.stack([data[i:i+32] for i in ix]); yb = torch.stack([data[i+1:i+33] for i in ix])
        _, loss = model(xb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (0, steps - 1): losses.append(loss.item())
    start = torch.tensor([[stoi[c] for c in "the transformer "]])
    out = "".join(itos[i] for i in model.generate(start, 80)[0].tolist())
    return model, losses, out

if __name__ == "__main__":
    model, (l0, l1), out = train_and_generate()
    print(f"参数量 {sum(p.numel() for p in model.parameters())}")
    print(f"loss {l0:.3f} -> {l1:.3f}")
    print("生成:", out)
