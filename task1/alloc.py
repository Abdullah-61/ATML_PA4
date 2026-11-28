"""Sensitivity measures and allocation rules for P3 (non-uniform sparsity) and Q3 (mixed precision).

Allocation unit = ONE PROJECTION (7 x n_blocks = 196 units for Qwen2.5-1.5B).  Probes use the first
`n_probe` sequences of the 128-sequence calibration manifest; hyper-parameters are selected on the
separate 32-sequence development manifest only (see run_task1.py `select`).

PRUNING sensitivity designs (all kept in the output, also the ones that are not selected):
  iso_loss   Delta NLL on the probe set when only this projection is Wanda-pruned at 50%
             (isolated ablation / first-order Taylor-style importance, cf. Molchanov 2019)
  owl        OWL outlier ratio of the Wanda scores, fraction of scores > M * mean (Yin 2024), M=5
  block_cos  ShortGPT block influence 1 - cos(h_in, h_out) of the enclosing block (Men 2025)
PRUNING rule  s_u = clip(s_target - lam * z_u + c, 0.10, 0.85), z = z-score of (log) sensitivity,
              c found by bisection so that sum_u s_u n_u = s_target * sum_u n_u, then per-row counts
              k_u = round(s_u d_in) with a greedy +/-1-row repair of the integer residual.

QUANT sensitivity designs:
  iso_loss   Delta NLL of quantising only this projection to b bits (RTN), b in {2,3,4}; 8-bit := 0
  rel_err    calibration relative output MSE of the RTN quantised projection, b in {2,3,4,8}
QUANT rule   minimise sum_u L_u(b_u)^gamma subject to total packed bytes <= budget, solved with a
             greedy marginal-benefit-per-byte (convex-hull) knapsack.
"""
import numpy as np
import torch

from common import eligible_linears, proj_type, layer_idx, packed_matrix_bytes, quant_model_bytes, SEED
from calib import input_key, layer_output_error
from evaluate import window_nll, ppl_from
from prune import row_mask, score
from quant import qdq

LO, HI = 0.10, 0.85


def probe_nll(model, seqs):
    s, c = window_nll(model, seqs)
    return float(s.sum() / c.sum())


# ----------------------------------------------------------------------------- pruning sensitivity
@torch.no_grad()
def prune_sensitivities(model, orig, stats, probe_seqs, probe_sparsity=0.5, log=print):
    lin = eligible_linears(model)
    dev = next(model.parameters()).device
    base = probe_nll(model, probe_seqs)
    iso, owl = {}, {}
    for j, (n, l) in enumerate(lin.items()):
        W0 = orig[n + ".weight"].to(dev)
        S = score(W0, "wanda", stats["wanda_norm"][input_key(n)])
        owl[n] = float((S > 5 * S.mean()).float().mean())
        keep = row_mask(S, int(round(probe_sparsity * W0.shape[1])))
        l.weight.data.copy_(torch.where(keep, W0, torch.zeros((), dtype=W0.dtype, device=dev)))
        iso[n] = probe_nll(model, probe_seqs) - base
        l.weight.data.copy_(W0)
        if j % 28 == 0:
            log(f"  prune probe {j}/{len(lin)} {n}: dNLL={iso[n]:.5f}")
    # block influence
    L = len(model.model.layers)
    cos = np.zeros(L); cnt = 0
    hooks, store = [], {}

    def mk(i):
        def hook(mod, args, kwargs, out):
            h_in = args[0] if args else kwargs["hidden_states"]
            h_out = out[0] if isinstance(out, tuple) else out
            c = torch.nn.functional.cosine_similarity(h_in.float(), h_out.float(), dim=-1).mean().item()
            store[i] = store.get(i, 0.0) + c
        return hook
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(mk(i), with_kwargs=True))
    nb = 0
    for b in range(0, len(probe_seqs), 8):
        model(input_ids=torch.stack(probe_seqs[b:b + 8]).to(dev), use_cache=False); nb += 1
    for h in hooks:
        h.remove()
    bi = {i: 1.0 - store[i] / nb for i in range(L)}
    block = {n: bi[layer_idx(n)] for n in lin}
    return dict(base_nll=base, iso_loss=iso, owl=owl, block_cos=block)


def _z(values, log_transform):
    v = np.array(values, dtype=np.float64)
    if log_transform:
        v = np.log(np.maximum(v, 1e-6))
    return (v - v.mean()) / (v.std() + 1e-12)


@torch.no_grad()
def allocate_sparsity(model, sens, target, lam, seed=SEED):
    """sens: name -> sensitivity (higher = more sensitive = prune less).  Returns per-projection k
    (zeros per row) with exactly the same eligible-zero count as uniform pruning at `target`."""
    lin = eligible_linears(model)
    names = list(lin)
    din = np.array([lin[n].weight.shape[1] for n in names]); dout = np.array([lin[n].weight.shape[0] for n in names])
    nw = din * dout
    z = _z([sens[n] for n in names], log_transform=True)
    base = target - lam * z
    goal = target * nw.sum()

    def total(c):
        return (np.clip(base + c, LO, HI) * nw).sum()
    lo, hi = -1.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) < goal else (lo, mid)
    s = np.clip(base + (lo + hi) / 2, LO, HI)
    kmin_a, kmax_a = np.ceil(LO * din).astype(np.int64), np.floor(HI * din).astype(np.int64)
    k = np.clip(np.round(s * din).astype(np.int64), kmin_a, kmax_a)
    Z = int((dout * np.round(target * din)).sum())          # zeros of the uniform P1/P2 baseline
    rng = np.random.RandomState(seed)
    for _ in range(100000):
        R = Z - int((k * dout).sum())
        if abs(R) < dout.min():
            break
        sign = 1 if R > 0 else -1
        ok = [u for u in range(len(names)) if dout[u] <= abs(R)
              and kmin_a[u] <= k[u] + sign <= kmax_a[u]]
        if not ok:
            break
        u = ok[rng.randint(len(ok))]
        k[u] += sign
    zeros = int((k * dout).sum())
    return dict(k={n: int(k[i]) for i, n in enumerate(names)},
                sparsity={n: float(k[i] / din[i]) for i, n in enumerate(names)},
                zeroed=zeros, uniform_zeroed=Z, residual=zeros - Z,
                achieved_global=zeros / nw.sum(), lam=lam)


# ----------------------------------------------------------------------------- quant sensitivity
@torch.no_grad()
def quant_sensitivities(model, orig, stats, probe_seqs, bits=(2, 3, 4, 8), loss_bits=(2, 3, 4), log=print):
    lin = eligible_linears(model)
    dev = next(model.parameters()).device
    base = probe_nll(model, probe_seqs)
    iso = {n: {} for n in lin}; rel = {n: {} for n in lin}
    for j, (n, l) in enumerate(lin.items()):
        W0 = orig[n + ".weight"].to(dev)
        X = stats["X"][input_key(n)].to(dev).float()
        for b in bits:
            Wq = qdq(W0, b).to(W0.dtype)
            rel[n][b] = layer_output_error(W0, Wq, X) ** 2
            if b in loss_bits:
                l.weight.data.copy_(Wq)
                iso[n][b] = max(probe_nll(model, probe_seqs) - base, 0.0)
                l.weight.data.copy_(W0)
        # b=8 assumed lossless w.r.t. probe noise; enforce monotone non-increasing in bits
        iso[n][8] = 0.0
        prev = float("inf")
        for b in sorted(iso[n]):
            iso[n][b] = min(iso[n][b], prev); prev = iso[n][b]
        if j % 28 == 0:
            log(f"  quant probe {j}/{len(lin)} {n}: dNLL@2/3/4={[round(iso[n][b], 4) for b in (2, 3, 4)]}")
    return dict(base_nll=base, iso_loss=iso, rel_err=rel)


def allocate_bits(model, loss, budget, gamma=1.0, bit_options=(2, 3, 4, 8), gs=128):
    """loss: name -> {bits: L}.  Greedy convex-hull knapsack under a packed-byte budget (which already
    includes the uncompressed parameters)."""
    import heapq
    lin = eligible_linears(model)
    names = list(lin)
    cost = {n: {b: packed_matrix_bytes(*lin[n].weight.shape, b, gs) for b in bit_options} for n in names}
    Lf = {n: {b: float(max(loss[n][b], 0.0)) ** gamma for b in bit_options} for n in names}
    cur = {n: bit_options[0] for n in names}
    used = quant_model_bytes(model, cur)
    assert used <= budget, "budget below the all-2-bit allocation"

    def best_step(n):
        b0 = cur[n]; cands = [b for b in bit_options if b > b0]
        if not cands:
            return None
        sl = [(Lf[n][b0] - Lf[n][b]) / (cost[n][b] - cost[n][b0]) for b in cands]
        j = int(np.argmax(sl))
        return sl[j], cands[j]
    heap = []
    for n in names:
        st = best_step(n)
        if st:
            heapq.heappush(heap, (-st[0], n, st[1]))
    while heap:
        negs, n, b = heapq.heappop(heap)
        if cur[n] >= b:
            continue
        add = cost[n][b] - cost[n][cur[n]]
        if used + add <= budget:
            cur[n] = b; used += add
            st = best_step(n)
            if st:
                heapq.heappush(heap, (-st[0], n, st[1]))
    # fill leftover budget with any feasible single-step upgrade, best slope first
    changed = True
    while changed:
        changed = False
        opts = []
        for n in names:
            nxt = [b for b in bit_options if b > cur[n]]
            if nxt:
                b = nxt[0]; add = cost[n][b] - cost[n][cur[n]]
                if used + add <= budget:
                    opts.append(((Lf[n][cur[n]] - Lf[n][b]) / add, n, b, add))
        if opts:
            _, n, b, add = max(opts); cur[n] = b; used += add; changed = True
    return cur, used
