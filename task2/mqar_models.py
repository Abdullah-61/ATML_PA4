"""Small decoder-only Transformer for MQAR with interchangeable attention operators.

Fixed architecture (identical for every method; ONLY the attention operator differs):
  2 pre-LN blocks, hidden 128, 4 heads x 32, MLP 4x (GELU), learned token embeddings, sinusoidal positions,
  256-token vocabulary, untied LM head.  Projections (qkv, out) are the same Linear layers for every operator.

A head `spec` is a list of (kind, n_heads) groups in head order, kinds:
  dense    causal softmax attention (SDPA is_causal)
  window   causal sliding window of W=64 previous positions incl. self (explicit boolean mask -> DENSE mask)
  dilated  64 positions at offsets {0,4,...,252} before the query (explicit boolean mask -> DENSE mask)
  linear   ELU+1 causal linear attention (quadratic masked form for training; recurrent state in the inference sweep)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from attn_ops import window_mask, dilated_mask, linear_attention_quadratic, linear_attention_recurrent, elu1

D_MODEL, N_HEAD, D_HEAD, N_LAYER, VOCAB, W_LOCAL = 128, 4, 32, 2, 256, 64

SPECS = {
    "dense": [("dense", 4)],
    "window": [("window", 4)],
    "linear": [("linear", 4)],
    "dilated": [("window", 2), ("dilated", 2)],          # B2: two local heads + two dilated heads per block
}


def sinusoidal(T, d, device):
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MHA(nn.Module):
    def __init__(self, spec, feat_dim=None, linear_impl="quadratic"):
        super().__init__()
        assert sum(n for _, n in spec) == N_HEAD
        self.spec, self.feat_dim, self.linear_impl = spec, feat_dim, linear_impl
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.out = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self._masks = {}

    def mask(self, kind, T, device):
        key = (kind, T, str(device))
        if key not in self._masks:
            self._masks[key] = window_mask(T, W_LOCAL, device) if kind == "window" else dilated_mask(T, 64, 4, device)
        return self._masks[key]

    def forward(self, x, override=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, N_HEAD, D_HEAD).permute(2, 0, 3, 1, 4)
        spec = [(override, N_HEAD)] if override else self.spec
        outs, h0 = [], 0
        for kind, n in spec:
            qs, ks, vs = q[:, h0:h0 + n], k[:, h0:h0 + n], v[:, h0:h0 + n]
            if kind == "dense":
                o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
            elif kind in ("window", "dilated"):
                o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=self.mask(kind, T, x.device))
            elif kind == "linear":
                if self.feat_dim:                                   # restricted feature dimension (state-size control)
                    qs, ks = qs[..., :self.feat_dim], ks[..., :self.feat_dim]
                fn = linear_attention_quadratic if self.linear_impl == "quadratic" else linear_attention_recurrent
                o = fn(qs, ks, vs) if not self.feat_dim else _linear_featdim(qs, ks, vs, self.linear_impl)
            else:
                raise ValueError(kind)
            outs.append(o); h0 += n
        o = torch.cat(outs, dim=1).transpose(1, 2).reshape(B, T, D_MODEL)
        return self.out(o)


def _linear_featdim(q, k, v, impl, eps=1e-6):
    """ELU+1 linear attention where q,k have r < d_head feature dims (value dim stays d_head)."""
    pq, pk = elu1(q.float()), elu1(k.float())
    T = q.shape[-2]
    if impl == "quadratic":
        a = torch.matmul(pq, pk.transpose(-1, -2)) * torch.ones(T, T, device=q.device).tril()
        return (torch.matmul(a, v.float()) / (a.sum(-1, keepdim=True) + eps)).to(q.dtype)
    kv = pk.unsqueeze(-1) * v.float().unsqueeze(-2)
    S, z = torch.cumsum(kv, 2), torch.cumsum(pk, 2)
    return (torch.einsum("bhlr,bhlrv->bhlv", pq, S) / ((pq * z).sum(-1, keepdim=True) + eps)).to(q.dtype)


class Block(nn.Module):
    def __init__(self, spec, **kw):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.attn = MHA(spec, **kw)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(), nn.Linear(4 * D_MODEL, D_MODEL))

    def forward(self, x, override=None):
        x = x + self.attn(self.ln1(x), override)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, spec, **kw):
        super().__init__()
        self.spec = spec
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList([Block(spec, **kw) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward_embeds(self, x, override=None):
        x = x + sinusoidal(x.shape[1], D_MODEL, x.device)
        for b in self.blocks:
            x = b(x, override)
        return self.ln_f(x)

    def forward(self, tokens, override=None):
        return self.head(self.forward_embeds(self.emb(tokens), override))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def state_report(spec, T=256, feat_dim=None, bytes_per=4):
    """Theoretical per-layer persistent memory (bytes, fp32) and attended key positions per query at length T
    for ONE layer of a model with head spec `spec`."""
    kv_cache = lambda n, ctx: 2 * ctx * D_HEAD * n * bytes_per
    out = dict(kv_cache_bytes=0, linear_state_bytes=0, attended_pairs_per_head={}, per_head_kind=[])
    for kind, n in spec:
        if kind == "dense":
            out["kv_cache_bytes"] += kv_cache(n, T); pairs = T * (T + 1) // 2
        elif kind == "window":
            out["kv_cache_bytes"] += kv_cache(n, min(T, W_LOCAL)); pairs = sum(min(i + 1, W_LOCAL) for i in range(T))
        elif kind == "dilated":
            out["kv_cache_bytes"] += kv_cache(n, min(T, 253)); pairs = sum(min(i // 4 + 1, 64) for i in range(T))
        else:
            r = feat_dim or D_HEAD
            out["linear_state_bytes"] += n * (r * D_HEAD + r) * bytes_per; pairs = T * (T + 1) // 2   # quadratic form used for training
        out["attended_pairs_per_head"][kind] = pairs
        out["per_head_kind"] += [kind] * n
    out["total_state_bytes"] = out["kv_cache_bytes"] + out["linear_state_bytes"]
    return out
