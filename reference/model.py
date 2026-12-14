"""TinyLLM reference model: the specification of the forward pass your engine must match.

Each layer:  h = X + CausalConv1d(LayerNorm1(X))
             h = h + Attention(LayerNorm2(h))      causal, optional sliding window
             X = h + MLP(LayerNorm3(h))            d_model -> 4 d_model -> d_model, exact GELU
Input: token embedding + learned position embedding. Output: final LayerNorm, then
logits = X @ tok_emb.weight.T (weights tied with the embedding).
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERNORM_EPS = 1e-5


@dataclass
class Config:
    vocab_size: int = 1024
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    context: int = 256
    conv_width: int = 4
    window: int = 0

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def to_dict(self):
        return asdict(self)


def allowed_mask(n_queries, n_keys, first_query_pos, window, device):
    q = torch.arange(n_queries, device=device).unsqueeze(1) + first_query_pos
    k = torch.arange(n_keys, device=device).unsqueeze(0)
    allowed = k <= q
    if window > 0:
        allowed &= (q - k) < window
    return allowed


class CausalConv1d(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.width = cfg.conv_width
        self.weight = nn.Parameter(torch.randn(cfg.d_model, cfg.conv_width) / math.sqrt(cfg.conv_width))
        self.bias = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, x):
        xt = F.pad(x.transpose(1, 2), (self.width - 1, 0))
        y = F.conv1d(xt, self.weight.unsqueeze(1), self.bias, groups=x.shape[-1])
        return y.transpose(1, 2)

    def step(self, x_new, history):
        window = torch.cat([history, x_new], dim=1)
        y = (window * self.weight.t().unsqueeze(0)).sum(dim=1, keepdim=True) + self.bias
        return y, window[:, 1:]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def split_heads(self, t):
        B, N, _ = t.shape
        return t.view(B, N, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)

    def attend(self, q, k, v, first_query_pos):
        mask = allowed_mask(q.shape[2], k.shape[2], first_query_pos, self.cfg.window, q.device)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def forward(self, x):
        q, k, v = self.qkv(x).split(self.cfg.d_model, dim=2)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)
        y = self.attend(q, k, v, 0)
        return self.proj(y.transpose(1, 2).reshape(x.shape)), k, v

    def step(self, x_new, k_cache, v_cache, pos):
        q, k, v = self.qkv(x_new).split(self.cfg.d_model, dim=2)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)
        k_cache[:, :, pos] = k[:, :, 0]
        v_cache[:, :, pos] = v[:, :, 0]
        y = self.attend(q, k_cache[:, :, : pos + 1], v_cache[:, :, : pos + 1], pos)
        return self.proj(y.transpose(1, 2).reshape(x_new.shape))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=LAYERNORM_EPS)
        self.conv = CausalConv1d(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=LAYERNORM_EPS)
        self.attn = Attention(cfg)
        self.ln3 = nn.LayerNorm(cfg.d_model, eps=LAYERNORM_EPS)
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def mlp(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def forward(self, x):
        x = x + self.conv(self.ln1(x))
        a, k, v = self.attn(self.ln2(x))
        x = x + a
        return x + self.mlp(self.ln3(x)), k, v


class TinyLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=LAYERNORM_EPS)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, N = idx.shape
        assert N <= self.cfg.context, f"sequence of {N} tokens is longer than the context {self.cfg.context}"
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(N, device=idx.device))
        for block in self.blocks:
            x, _, _ = block(x)
        logits = self.ln_f(x) @ self.tok_emb.weight.t()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    def new_cache(self, batch, device):
        cfg = self.cfg
        shape = (batch, cfg.n_heads, cfg.context, cfg.head_dim)
        return {
            "k": [torch.zeros(shape, device=device) for _ in range(cfg.n_layers)],
            "v": [torch.zeros(shape, device=device) for _ in range(cfg.n_layers)],
            "conv": [torch.zeros(batch, cfg.conv_width - 1, cfg.d_model, device=device) for _ in range(cfg.n_layers)],
            "pos": 0,
        }

    @torch.no_grad()
    def prefill(self, idx, cache):
        B, N = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(N, device=idx.device))
        for layer, block in enumerate(self.blocks):
            normed = block.ln1(x)
            x = x + block.conv(normed)
            history = F.pad(normed, (0, 0, self.cfg.conv_width - 1, 0))[:, -(self.cfg.conv_width - 1):]
            cache["conv"][layer].copy_(history)
            a, k, v = block.attn(block.ln2(x))
            cache["k"][layer][:, :, :N] = k
            cache["v"][layer][:, :, :N] = v
            x = x + a
            x = x + block.mlp(block.ln3(x))
        cache["pos"] = N
        return self.ln_f(x[:, -1:]) @ self.tok_emb.weight.t()

    @torch.no_grad()
    def decode_step(self, token, cache):
        pos = cache["pos"]
        assert pos < self.cfg.context, "the KV cache is full"
        x = self.tok_emb(token) + self.pos_emb.weight[pos]
        for layer, block in enumerate(self.blocks):
            c, cache["conv"][layer] = block.conv.step(block.ln1(x), cache["conv"][layer])
            x = x + c
            x = x + block.attn.step(block.ln2(x), cache["k"][layer], cache["v"][layer], pos)
            x = x + block.mlp(block.ln3(x))
        cache["pos"] = pos + 1
        return self.ln_f(x) @ self.tok_emb.weight.t()

    @torch.no_grad()
    def generate_greedy(self, idx, n_new):
        cache = self.new_cache(idx.shape[0], idx.device)
        logits = self.prefill(idx, cache)
        out = []
        for _ in range(n_new):
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            out.append(token)
            if cache["pos"] >= self.cfg.context:
                break
            logits = self.decode_step(token, cache)
        return torch.cat(out, dim=1)


WEIGHT_ORDER_DOC = """Weights file, little-endian:
  magic 'TLLM' (4 bytes), version uint32 = 1,
  7 x int32: vocab_size, d_model, n_layers, n_heads, context, conv_width, window,
  then float32 tensors, row-major, in this order:
    tok_emb [vocab_size, d_model]
    pos_emb [context, d_model]
    for each layer:
      ln1.weight [d_model], ln1.bias [d_model]
      conv.weight [d_model, conv_width], conv.bias [d_model]
      ln2.weight [d_model], ln2.bias [d_model]
      qkv.weight [3 d_model, d_model], qkv.bias [3 d_model]   (rows: all q, then all k, then all v;
                                                                head h uses rows h*head_dim .. +head_dim)
      proj.weight [d_model, d_model], proj.bias [d_model]
      ln3.weight [d_model], ln3.bias [d_model]
      fc1.weight [4 d_model, d_model], fc1.bias [4 d_model]
      fc2.weight [d_model, 4 d_model], fc2.bias [d_model]
    ln_f.weight [d_model], ln_f.bias [d_model]
  nn.Linear computes y = x @ weight.T + bias. LayerNorm eps = 1e-5, biased variance.
  GELU is the exact form 0.5 x (1 + erf(x / sqrt(2))). Attention scaling is 1 / sqrt(head_dim).
  The conv output at position t is bias + sum_{j=0..w-1} weight[c][j] * x[t - (w-1) + j][c],
  with x = 0 before position 0. The un-embedding reuses tok_emb (logits = x @ tok_emb.T).
"""


def ordered_tensors(model):
    yield model.tok_emb.weight
    yield model.pos_emb.weight
    for b in model.blocks:
        for t in (b.ln1.weight, b.ln1.bias, b.conv.weight, b.conv.bias, b.ln2.weight, b.ln2.bias,
                  b.attn.qkv.weight, b.attn.qkv.bias, b.attn.proj.weight, b.attn.proj.bias,
                  b.ln3.weight, b.ln3.bias, b.fc1.weight, b.fc1.bias, b.fc2.weight, b.fc2.bias):
            yield t
    yield model.ln_f.weight
    yield model.ln_f.bias
