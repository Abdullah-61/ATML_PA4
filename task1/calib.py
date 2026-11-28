"""Calibration pass: per-input-channel activation statistics over all calibration tokens, plus a fixed
random sample of input rows used for layer-output-error measurements and the AWQ scale search.
All statistics come from the *unchanged* dense model (one shared pass for Wanda, AWQ, sensitivities)."""
import numpy as np
import torch

from common import eligible_linears, SEED

# which captured input feeds each projection
INPUT_KEY = dict(q_proj="qkv", k_proj="qkv", v_proj="qkv", o_proj="o",
                 gate_proj="gu", up_proj="gu", down_proj="down")


def input_key(name):
    layer = name.split(".")[2]
    return f"{layer}.{INPUT_KEY[name.split('.')[-1]]}"


@torch.no_grad()
def collect(model, seqs, n_sample=2048, batch=8, seed=SEED):
    dev = next(model.parameters()).device
    lin = eligible_linears(model)
    first = {}  # input key -> module whose input we hook
    for n, m in lin.items():
        first.setdefault(input_key(n), m)
    n_rows = sum(len(s) for s in seqs)
    g = np.random.RandomState(seed)
    sel = np.sort(g.choice(n_rows, size=min(n_sample, n_rows), replace=False))
    sel_t = torch.from_numpy(sel)
    st = dict(sumsq={}, sumabs={}, X={}, n_tokens=n_rows, sample_rows=sel.tolist())
    state = dict(offset=0)

    def mk(key):
        def hook(mod, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            xf = x.float()
            if key not in st["sumsq"]:
                st["sumsq"][key] = torch.zeros(x.shape[-1], dtype=torch.float64, device=x.device)
                st["sumabs"][key] = torch.zeros(x.shape[-1], dtype=torch.float64, device=x.device)
                st["X"][key] = []
            st["sumsq"][key] += (xf.double() ** 2).sum(0)
            st["sumabs"][key] += xf.double().abs().sum(0)
            lo, hi = state["offset"], state["offset"] + x.shape[0]
            m = (sel_t >= lo) & (sel_t < hi)
            if m.any():
                st["X"][key].append(x[(sel_t[m] - lo).to(x.device)].cpu().half())
        return hook

    hs = [m.register_forward_pre_hook(mk(k)) for k, m in first.items()]
    # forward in batches of equal-length sequences (all calibration seqs have equal length)
    for b in range(0, len(seqs), batch):
        chunk = seqs[b:b + batch]
        assert len({len(s) for s in chunk}) == 1
        x = torch.stack(chunk).to(dev)
        model(input_ids=x, use_cache=False)
        state["offset"] += x.numel()
        # (hooks see every key within the same forward, offsets advance once per batch)
    for h in hs:
        h.remove()
    # NOTE: offset advances per batch, but each hook call within a batch starts at the same offset
    # because we only update it after the forward pass -- correct by construction.
    out = dict(n_tokens=n_rows, sample_rows=st["sample_rows"])
    out["wanda_norm"] = {k: v.sqrt().float() for k, v in st["sumsq"].items()}        # ||X_{j,:}||_2
    out["mean_abs"] = {k: (v / n_rows).float() for k, v in st["sumabs"].items()}      # E|x_j| (AWQ)
    out["X"] = {k: torch.cat(v) for k, v in st["X"].items()}  # fp16, (n_sample, d)
    return out


def layer_output_error(W_ref, W_new, X):
    """Relative Frobenius error of the projection output on calibration rows:
    ||X (W_ref - W_new)^T||_F / ||X W_ref^T||_F  (X: (T, din) float32 on same device)."""
    ref = X @ W_ref.float().T
    err = X @ (W_ref.float() - W_new.float()).T
    return float(err.norm() / ref.norm().clamp(min=1e-12))
