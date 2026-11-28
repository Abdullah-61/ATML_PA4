"""Attention operators shared by Part A (benchmarks) and Part B (MQAR models).

All operators take q, k, v of shape (B, H, L, d) and compute CAUSAL attention.
  dense_attention   explicit QK^T, causal mask, softmax, @V (materialises the L x L score matrix)
  tiled_attention   exact blockwise online-softmax forward (no full score matrix); backward = autograd
                    through the Python loop (stores per-tile intermediates; NOT a fused/optimised kernel)
  sdpa_attention    torch.nn.functional.scaled_dot_product_attention (backend selectable)
  masked_attention  SDPA with an explicit boolean mask (sliding window / dilated); the mask is DENSE
  linear_attention  ELU+1 causal linear attention, quadratic-masked and recurrent-state forms
"""
import math
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- dense reference
def causal_bool(L, device):
    return torch.ones(L, L, dtype=torch.bool, device=device).tril()


def dense_attention(q, k, v, mask=None):
    """Numerically stable dense causal attention.  `mask` (bool, True = allowed) overrides the causal mask.
    Rows with no allowed key return 0 (instead of NaN)."""
    L = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    allowed = causal_bool(L, q.device) if mask is None else mask
    s = s.masked_fill(~allowed, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))      # all-masked rows: avoid inf - inf
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = p / den.clamp(min=torch.finfo(p.dtype).tiny)               # all-masked rows -> 0
    return torch.matmul(p, v)


# ----------------------------------------------------------------------------- tiled online softmax
def tiled_attention(q, k, v, block_q=128, block_k=128):
    """Exact causal attention with online softmax (Dao et al. 2022, Alg. 1 forward).  Running max m,
    normaliser l and unnormalised accumulator o are kept in FP32 per query tile; K/V are visited tile by
    tile and tiles strictly above the diagonal are skipped.  The full L x L matrix is never formed."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outs = []
    for qs in range(0, L, block_q):
        qe = min(qs + block_q, L)
        qb = q[:, :, qs:qe]
        nq = qe - qs
        m = torch.full((B, H, nq), float("-inf"), device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, nq), device=q.device, dtype=torch.float32)
        o = torch.zeros((B, H, nq, d), device=q.device, dtype=torch.float32)
        qpos = torch.arange(qs, qe, device=q.device)[:, None]
        for ks in range(0, qe, block_k):                             # only tiles that intersect the causal region
            ke = min(ks + block_k, L)
            s = torch.matmul(qb, k[:, :, ks:ke].transpose(-1, -2)).float() * scale
            kpos = torch.arange(ks, ke, device=q.device)[None, :]
            s = s.masked_fill(kpos > qpos, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                            # exp(-inf - finite) = 0 on the first tile
            p = torch.exp(s - m_safe[..., None])
            l = alpha * l + p.sum(-1)
            o = alpha[..., None] * o + torch.matmul(p.to(v.dtype), v[:, :, ks:ke]).float()
            m = m_new
        outs.append((o / l.clamp(min=torch.finfo(torch.float32).tiny)[..., None]).to(q.dtype))
    return torch.cat(outs, dim=2)


# ----------------------------------------------------------------------------- SDPA
def sdpa_attention(q, k, v, backend=None):
    """PyTorch SDPA (causal).  backend in {None, 'flash', 'efficient', 'math', 'cudnn'} forces a backend."""
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}[backend]
    with sdpa_kernel([be]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def masked_attention(q, k, v, mask):
    """SDPA with an explicit boolean mask (broadcastable to (B,H,L,L)); True = may attend."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


# ----------------------------------------------------------------------------- masks (Part B)
def window_mask(L, W, device):
    i = torch.arange(L, device=device)[:, None]; j = torch.arange(L, device=device)[None, :]
    return (j <= i) & (j > i - W)


def dilated_mask(L, n_pos=64, stride=4, device="cpu"):
    """Key j is visible to query i iff i - j in {0, stride, 2*stride, ..., (n_pos-1)*stride} (and j >= 0)."""
    i = torch.arange(L, device=device)[:, None]; j = torch.arange(L, device=device)[None, :]
    off = i - j
    return (off >= 0) & (off % stride == 0) & (off <= (n_pos - 1) * stride)


def pair_counts(L, W=64, n_pos=64, stride=4):
    """Number of (query, key) pairs attended by one head, per mechanism."""
    i = torch.arange(L)
    return dict(dense=int((i + 1).sum()),
                window=int(torch.clamp(i + 1, max=W).sum()),
                dilated=int(torch.clamp(i // stride + 1, max=n_pos).sum()))


# ----------------------------------------------------------------------------- linear attention
def elu1(x):
    return F.elu(x) + 1.0


def linear_attention_quadratic(q, k, v, eps=1e-6):
    """Causal ELU+1 linear attention via the masked (L x L) form: (phi(Q) phi(K)^T o tril) V / normaliser.
    Mathematically identical to the recurrent form but MATERIALISES an L x L matrix (reported as such)."""
    pq, pk = elu1(q.float()), elu1(k.float())
    L = q.shape[-2]
    a = torch.matmul(pq, pk.transpose(-1, -2)) * causal_bool(L, q.device)
    num = torch.matmul(a, v.float())
    den = a.sum(-1, keepdim=True) + eps
    return (num / den).to(q.dtype)


def linear_attention_recurrent(q, k, v, eps=1e-6, chunk=None):
    """Recurrent state form  S_t = S_{t-1} + phi(k_t) v_t^T,  z_t = z_{t-1} + phi(k_t),
    a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps).  Implemented with cumulative sums of the per-token outer
    products, i.e. it MATERIALISES the (B,H,L,d,d) prefix tensor (reported); the persistent decoding state is
    only (B,H,d,d)+(B,H,d)."""
    pq, pk = elu1(q.float()), elu1(k.float())
    kv = pk.unsqueeze(-1) * v.float().unsqueeze(-2)                  # (B,H,L,d,dv)
    S = torch.cumsum(kv, dim=2)
    z = torch.cumsum(pk, dim=2)
    num = torch.einsum("bhld,bhldv->bhlv", pq, S)
    den = (pq * z).sum(-1, keepdim=True) + eps
    return (num / den).to(q.dtype)


def linear_state_bytes(H, d, dtype_bytes=4):
    """Persistent state per layer of causal linear attention: S (d x d) and z (d) per head."""
    return H * (d * d + d) * dtype_bytes
