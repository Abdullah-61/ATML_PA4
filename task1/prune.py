"""P1 (magnitude), P2 (Wanda), P3 (per-projection sparsities) and the 2:4 diagnostic.
All use the same *per-output-row* convention: in every row of W (dout x din) the k lowest-scoring
weights are set to zero; k = round(s * din).  Scores are always computed from the ORIGINAL weights."""
import numpy as np
import torch

from common import eligible_linears
from calib import input_key, layer_output_error


def score(W, kind, wanda_norm=None):
    S = W.float().abs()
    if kind == "wanda":
        S = S * wanda_norm.to(S.device)[None, :].float()
    return S


def row_mask(S, k):
    """Boolean keep-mask (True = keep), pruning the k lowest scores in every row."""
    if k <= 0:
        return torch.ones_like(S, dtype=torch.bool)
    drop = torch.topk(S, k, dim=1, largest=False).indices
    m = torch.ones_like(S, dtype=torch.bool)
    m.scatter_(1, drop, False)
    return m


def nm_mask(S, n=2, m=4):
    """Keep the n highest scores in each group of m contiguous input channels."""
    dout, din = S.shape
    assert din % m == 0
    g = S.view(dout, din // m, m)
    top = torch.topk(g, n, dim=2).indices
    keep = torch.zeros_like(g, dtype=torch.bool)
    keep.scatter_(2, top, True)
    return keep.view(dout, din)


@torch.no_grad()
def apply_pruning(model, orig, kind, k_per_proj=None, sparsity=None, stats=None, nm=None, keep_scores=False):
    """kind in {magnitude, wanda}.  Either a uniform `sparsity` or `k_per_proj` (name -> int per row).
    Returns per-projection report (achieved sparsity, calibration output error, score statistics)."""
    rep = {}
    for name, lin in eligible_linears(model).items():
        W0 = orig[name + ".weight"].to(lin.weight.device)
        dout, din = W0.shape
        norm = stats["wanda_norm"][input_key(name)] if (kind == "wanda") else None
        S = score(W0, kind, norm)
        if nm is not None:
            keep = nm_mask(S, *nm)
        else:
            k = k_per_proj[name] if k_per_proj is not None else int(round(sparsity * din))
            keep = row_mask(S, k)
        Wn = torch.where(keep, W0.float(), torch.zeros((), device=W0.device)).to(lin.weight.dtype)
        lin.weight.data.copy_(Wn)
        X = stats["X"][input_key(name)].to(W0.device).float() if stats is not None else None
        rep[name] = dict(n=W0.numel(), nnz=int((Wn != 0).sum()), zeroed=int((~keep).sum()),
                         sparsity=float((~keep).float().mean()),
                         out_err=layer_output_error(W0, Wn, X) if X is not None else None)
    return rep


def sparsity_report(rep):
    n = sum(r["n"] for r in rep.values()); z = sum(r["zeroed"] for r in rep.values())
    return dict(zeroed=z, total=n, achieved_sparsity=z / n)


@torch.no_grad()
def score_statistics(model, orig, stats, quantiles=(0.1, 0.5, 0.9, 0.99, 0.999)):
    """Per-projection diagnostics for RQ1: score distributions, magnitude/activation correlation,
    and overlap of the 50% magnitude and Wanda masks.  Also the OWL outlier ratio of Wanda scores."""
    out = {}
    for name, lin in eligible_linears(model).items():
        W = orig[name + ".weight"].to(lin.weight.device).float().abs()
        a = stats["wanda_norm"][input_key(name)].to(W.device)
        S = W * a[None, :]
        din = W.shape[1]
        k = din // 2
        mm, mw = row_mask(W, k), row_mask(S, k)
        flatW, flatS = W.flatten(), S.flatten()
        sub = torch.randperm(flatW.numel(), generator=torch.Generator().manual_seed(0))[:200_000].to(W.device)
        corr = np.corrcoef(torch.log(flatW[sub] + 1e-12).cpu().numpy(), torch.log(S.flatten()[sub] + 1e-12).cpu().numpy())[0, 1]
        out[name] = dict(
            mag_q={str(q): float(torch.quantile(flatW[sub], q)) for q in quantiles},
            wanda_q={str(q): float(torch.quantile(flatS[sub], q)) for q in quantiles},
            act_norm_q={str(q): float(torch.quantile(a, q)) for q in quantiles},
            act_norm_cv=float(a.std() / a.mean()),
            act_max_over_median=float(a.max() / a.median()),
            corr_logmag_logwanda=float(corr),
            corr_logmag_logact=float(np.corrcoef(torch.log(W.mean(0) + 1e-12).cpu().numpy(), torch.log(a + 1e-12).cpu().numpy())[0, 1]),
            mask_overlap_50=float((mm & mw).sum() / (mm | mw).sum()),    # Jaccard of KEPT sets
            owl_outlier_ratio_M5=float((S > 5 * S.mean()).float().mean()),
        )
    return out
