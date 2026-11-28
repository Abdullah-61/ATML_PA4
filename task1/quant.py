"""Q1 / Q2 / Q3 weight-only PTQ.

Quantizer (identical for Q1, Q2, Q3): group-wise ASYMMETRIC uniform, group size 128 along the input
(column) axis, per-group min/max range extended to contain 0 (AWQ convention), round-half-to-even,
    s = (wmax - wmin) / (2^b - 1)   (stored as FP16, clamped >= 1e-5)
    z = round(-wmin / s) in [0, 2^b - 1]   (stored as uint8)
    q = clip(round(w / s) + z, 0, 2^b - 1),  w_hat = s * (q - z)
Columns are zero-padded to a multiple of the group size (a no-op for Qwen2.5-1.5B: 1536 and 8960 are
multiples of 128).

Q2 = AWQ-style: for each input-sharing group the per-input-channel scale s_j = mean|x_j|^alpha
(normalised by sqrt(max*min)), alpha searched on a 11-point grid minimising the quantised output
error on the calibration rows; W <- W diag(s), and 1/s is folded into the producer of the input.
"""
import numpy as np
import torch

from common import eligible_linears, GROUP_SIZE
from calib import input_key, layer_output_error

ALPHA_GRID = [round(0.1 * i, 1) for i in range(11)]


def qdq(W, bits, gs=GROUP_SIZE, return_codes=False):
    W = W.float()
    dout, din = W.shape
    pad = (-din) % gs
    Wp = torch.nn.functional.pad(W, (0, pad)) if pad else W
    G = Wp.reshape(dout, -1, gs)
    maxq = 2 ** bits - 1
    wmin = G.amin(-1, keepdim=True).clamp(max=0)   # range always contains 0 (AWQ convention)
    wmax = G.amax(-1, keepdim=True).clamp(min=0)
    scale = ((wmax - wmin) / maxq).clamp(min=1e-5).half().float()
    zero = torch.round(-wmin / scale).clamp(0, maxq)
    q = torch.clamp(torch.round(G / scale) + zero, 0, maxq)
    deq = (scale * (q - zero)).reshape(dout, -1)[:, :din]
    if return_codes:
        return deq, q.to(torch.uint8), scale.half(), zero.to(torch.uint8)
    return deq


def _scale_from(x_mean, alpha):
    s = x_mean.float().pow(alpha).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt()


@torch.no_grad()
def search_group(X, Ws, bits, x_mean, grid=ALPHA_GRID, gs=GROUP_SIZE):
    """X: (T, din) float32; Ws: list of (dout_j, din) float32 weights sharing that input; bits: list.
    Returns best scale vector, best alpha, and the relative output error for every grid point."""
    refs = [X @ W.T for W in Ws]
    den = sum(float(r.pow(2).sum()) for r in refs)
    errs = []
    for a in grid:
        s = _scale_from(x_mean, a)
        e = 0.0
        for W, r, b in zip(Ws, refs, bits):
            Wq = qdq(W * s[None, :], b, gs)
            e += float(((X / s[None, :]) @ Wq.T - r).pow(2).sum())
        errs.append(e / den)
    best = int(np.argmin(errs))
    return _scale_from(x_mean, grid[best]), grid[best], errs


@torch.no_grad()
def quantize_model(model, orig, stats, bits_map, awq, quantize=True, gs=GROUP_SIZE, grid=ALPHA_GRID):
    """Start from `orig` (CPU state dict of the FP16 model), write the (fake-)quantised weights into
    `model`.  awq=False -> Q1 (plain RTN).  quantize=False -> apply only the AWQ rescaling (+inverse
    compensation) without rounding, used to verify function preservation."""
    dev = next(model.parameters()).device
    lin = eligible_linears(model)
    L = len(model.model.layers)
    col = {n: None for n in lin}      # input-channel scale applied to W columns
    row = {n: None for n in lin}      # output-row scale (inverse compensation folded into producer)
    norm_div = {}                     # norm weight name -> divisor
    bias_div = {}                     # v_proj bias divisor
    log = dict(groups={}, verify={})
    P = lambda i, sub, n: f"model.layers.{i}.{sub}.{n}"
    for i in range(L):
        groups = [("qkv", [P(i, "self_attn", n) for n in ("q_proj", "k_proj", "v_proj")]),
                  ("gu", [P(i, "mlp", n) for n in ("gate_proj", "up_proj")]),
                  ("down", [P(i, "mlp", "down_proj")])]
        # o_proj can only be rescaled if the scale can be folded into v_proj rows (needs equal widths;
        # false for GQA models such as Qwen2.5-1.5B -> o_proj stays plain RTN, nothing to serialise)
        v, o = lin[P(i, "self_attn", "v_proj")], lin[P(i, "self_attn", "o_proj")]
        if v.out_features == o.in_features:
            groups.insert(1, ("o", [P(i, "self_attn", "o_proj")]))
        for gname, members in groups:
            key = input_key(members[0])
            if not awq:
                continue
            X = stats["X"][key].to(dev).float()
            Ws = [orig[m + ".weight"].to(dev).float() for m in members]
            s, alpha, errs = search_group(X, Ws, [bits_map[m] for m in members], stats["mean_abs"][key].to(dev), grid, gs)
            log["groups"][f"{i}.{gname}"] = dict(alpha=alpha, err_alpha0=errs[0], err_best=errs[int(np.argmin(errs))], errs=errs)
            for m in members:
                col[m] = s
            if gname == "qkv":
                norm_div[f"model.layers.{i}.input_layernorm.weight"] = s
            elif gname == "gu":
                norm_div[f"model.layers.{i}.post_attention_layernorm.weight"] = s
            elif gname == "o":
                row[P(i, "self_attn", "v_proj")] = 1.0 / s
                bias_div[P(i, "self_attn", "v_proj")] = s
            elif gname == "down":
                row[P(i, "mlp", "up_proj")] = 1.0 / s
            # verification in FP32 *before rounding*: (X/s) (W s)^T == X W^T
            ref = X @ Ws[0].T
            chk = (X / s[None, :]) @ (Ws[0] * s[None, :]).T
            log["verify"][f"{i}.{gname}"] = float((chk - ref).norm() / ref.norm())
    sd = dict(model.named_parameters())
    for n, s in norm_div.items():  # RMSNorm weight / s  (norm params stay FP16 and uncompressed in size)
        sd[n].data.copy_((orig[n].to(dev).float() / s).to(sd[n].dtype))
    for n, s in bias_div.items():
        b = lin[n].bias
        if b is not None:
            b.data.copy_((orig[n + ".bias"].to(dev).float() / s).to(b.dtype))
    errs = {}
    for n, l in lin.items():
        W0 = orig[n + ".weight"].to(dev).float()
        c, r = col[n], row[n]
        We = W0
        if c is not None:
            We = We * c[None, :]
        if r is not None:
            We = We * r[:, None]
        Wq = qdq(We, bits_map[n], gs) if quantize else We
        l.weight.data.copy_(Wq.to(l.weight.dtype))
        # effective-function error of this projection on the calibration rows
        X = stats["X"][input_key(n)].to(dev).float()
        Xs = X / c[None, :] if c is not None else X
        y = Xs @ Wq.to(l.weight.dtype).float().T
        if r is not None:
            y = y / r[None, :]
        ref = X @ W0.T
        errs[n] = float((y - ref).norm() / ref.norm().clamp(min=1e-12))
    log["out_err"] = errs
    return log
