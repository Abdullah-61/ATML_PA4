"""KV-cache quantisation with REAL bit-packing and exact byte accounting (Task 2C).

Group = 64 elements.  Asymmetric "offset" quantiser: per group an FP16 offset `mn` (= group minimum) and an FP16
scale s = (max-mn)/(2^b-1); code q = clip(round((x-mn)/s), 0, 2^b-1); x_hat = mn + s*q (round-half-even).
Metadata = 2 B scale + 2 B offset = 4 B per group (the handout's accounting).  Codes are bit-packed
(2 per byte for INT4, 4 per byte for INT2).

Layouts (both use complete 64-token blocks only; the trailing L mod 64 tokens stay FP16 for K and V):
  channel : keys grouped along the TOKEN axis, separately for each feature channel (KIVI-style K);
  token   : grouped along the feature axis (two 64-element groups per head vector for d_h = 128).
Values are always token-wise.
"""
import torch

GS = 64


def _pack(q, bits):
    if bits == 4:
        q = q.view(*q.shape[:-1], GS // 2, 2)
        return (q[..., 0] | (q[..., 1] << 4)).contiguous()
    if bits == 2:
        q = q.view(*q.shape[:-1], GS // 4, 4)
        return (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).contiguous()
    raise ValueError(bits)


def _unpack(p, bits):
    if bits == 4:
        return torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2)
    return torch.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=-1).flatten(-2)


def enc_groups(x, bits):
    """x (..., 64) -> (packed uint8 (..., 64*bits/8), scale fp16 (...), offset fp16 (...))."""
    xf = x.float()
    mn = xf.amin(-1, keepdim=True).half()
    sc = ((xf.amax(-1, keepdim=True) - mn.float()) / (2 ** bits - 1)).clamp(min=1e-4).half()
    q = torch.round((xf - mn.float()) / sc.float()).clamp(0, 2 ** bits - 1).to(torch.uint8)
    return _pack(q, bits), sc.squeeze(-1), mn.squeeze(-1)


def dec_groups(packed, sc, mn, bits):
    q = _unpack(packed, bits).float()
    return (mn.float().unsqueeze(-1) + sc.float().unsqueeze(-1) * q).half()


def enc_layer(K, V, layout, bits):
    """K, V: (B, Hkv, L, dh) FP16.  Returns a dict of the real serialised tensors."""
    B, H, L, dh = K.shape
    nb = L // GS; Lq = nb * GS
    Kq, Vq = K[:, :, :Lq].reshape(B, H, nb, GS, dh), V[:, :, :Lq].reshape(B, H, nb, GS, dh)
    kg = Kq.permute(0, 1, 2, 4, 3) if layout == "channel" else Kq.reshape(B, H, nb, GS, dh // GS, GS)
    vg = Vq.reshape(B, H, nb, GS, dh // GS, GS)
    out = dict(B=B, H=H, L=L, dh=dh, nb=nb, bits=bits, layout=layout)
    out["K"], out["V"] = enc_groups(kg, bits), enc_groups(vg, bits)
    out["K_res"], out["V_res"] = K[:, :, Lq:].clone(), V[:, :, Lq:].clone()
    return out


def dec_layer(e):
    B, H, L, dh, nb, bits = (e[k] for k in ("B", "H", "L", "dh", "nb", "bits"))
    k = dec_groups(*e["K"], bits)
    k = k.permute(0, 1, 2, 4, 3) if e["layout"] == "channel" else k
    k = k.reshape(B, H, nb * GS, dh)
    v = dec_groups(*e["V"], bits).reshape(B, H, nb * GS, dh)
    return torch.cat([k, e["K_res"]], 2), torch.cat([v, e["V_res"]], 2)


def layer_bytes(e):
    n = 0
    for key in ("K", "V"):
        n += sum(t.numel() * t.element_size() for t in e[key])
    return n + e["K_res"].numel() * 2 + e["V_res"].numel() * 2


def qdq_block(K, V, layout, bits):
    """Quantise-dequantise a (B,H,L,dh) pair through the real packer; returns (K_hat, V_hat, serialised bytes)."""
    e = enc_layer(K, V, layout, bits)
    kh, vh = dec_layer(e)
    return kh, vh, layer_bytes(e)


# ----------------------------------------------------------------------------- byte formulas (handout)
class Dims:
    def __init__(self, cfg):
        self.nl, self.hkv, self.dh = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
        self.channels = 2 * self.nl * self.hkv * self.dh                # stored KV channels

    def m16(self, L):                                                   # M16(L) = 4 nl Hkv dh L
        return 4 * self.nl * self.hkv * self.dh * L

    def mb(self, L, bits):                                              # Mb(L), group-64, 4 B metadata, FP16 tail
        return self.channels * ((L // GS) * (GS * bits // 8 + 4) + 2 * (L % GS))

    def fp16_token_bytes(self):
        return self.m16(1)
