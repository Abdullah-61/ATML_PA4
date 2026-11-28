"""Quality + resource evaluation: perplexity (per-window NLL saved), HellaSwag (per-example candidate
scores saved), and latency / peak-memory measurement."""
import time
import numpy as np
import torch
import torch.nn.functional as F

from common import sync, get_device


@torch.no_grad()
def window_nll(model, windows, batch_tokens=2048):
    """Per-window (sum NLL, scored-token count).  Every window is an independent sequence; the first
    token is context only.  Returns arrays (sum_nll[float64], count[int])."""
    dev = next(model.parameters()).device
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    s = np.zeros(len(windows)); c = np.zeros(len(windows), dtype=np.int64)
    i = 0
    while i < len(order):
        L = len(windows[order[i]])
        j = i
        while j < len(order) and len(windows[order[j]]) == L and (j - i + 1) * L <= batch_tokens:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        x = torch.stack([windows[k] for k in idx]).to(dev)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        nll = nll.view(len(idx), -1).double().sum(1).cpu().numpy()
        for k, v in zip(idx, nll):
            s[k] = v; c[k] = L - 1
        i = j
    return s, c


def ppl_from(s, c):
    N = int(c.sum()); nll = float(s.sum() / N)
    return dict(ppl=float(np.exp(nll)), nll=nll, N=N)


def evaluate_ppl(model, windows):
    s, c = window_nll(model, windows)
    return ppl_from(s, c), s, c


# ----------------------------------------------------------------------------- HellaSwag
def _encode_pair(tok, ctx, cont):
    """lm-eval convention: continuation tokens are whole[len(ctx_enc):]; trailing context spaces move
    to the continuation."""
    n_sp = len(ctx) - len(ctx.rstrip())
    if n_sp:
        ctx, cont = ctx[:-n_sp], ctx[-n_sp:] + cont
    whole = tok(ctx + cont, add_special_tokens=False)["input_ids"]
    c_enc = tok(ctx, add_special_tokens=False)["input_ids"]
    return c_enc, whole[len(c_enc):]


@torch.no_grad()
def hellaswag_scores(model, tok, docs, batch=16):
    """Returns ll (n,4) summed continuation log-likelihoods, and acc / acc_norm.
    acc_norm divides by the *character* length of the ending (lm-eval `acc_norm`)."""
    dev = next(model.parameters()).device
    reqs = []
    for di, d in enumerate(docs):
        for ci, ch in enumerate(d["choices"]):
            c_enc, k_enc = _encode_pair(tok, d["query"], " " + ch)
            reqs.append((di, ci, c_enc, k_enc))
    ll = np.zeros((len(docs), 4))
    order = sorted(range(len(reqs)), key=lambda i: len(reqs[i][2]) + len(reqs[i][3]))
    for b in range(0, len(order), batch):
        chunk = [reqs[i] for i in order[b:b + batch]]
        seqs = [(c + k)[-1024:] for _, _, c, k in chunk]
        ml = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), ml, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        logits = model(input_ids=x.to(dev), use_cache=False).logits.float()
        lp = torch.log_softmax(logits, -1)
        for i, (di, ci, c, k) in enumerate(chunk):
            s = seqs[i]; n_k = len(k)
            tgt = torch.tensor(s[len(s) - n_k:], device=dev)
            pos = torch.arange(len(s) - n_k - 1, len(s) - 1, device=dev)
            ll[di, ci] = lp[i, pos, tgt].sum().item()
    gold = np.array([d["gold"] for d in docs])
    clen = np.array([[len(c) for c in d["choices"]] for d in docs])
    corr = (ll.argmax(1) == gold); corr_n = ((ll / clen).argmax(1) == gold)
    return dict(acc=float(corr.mean()), acc_norm=float(corr_n.mean()), n=len(docs)), ll, corr, corr_n


# ----------------------------------------------------------------------------- latency / memory
def _timeit(fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    sync(); ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t) * 1e3)
    return dict(median_ms=float(np.median(ts)), mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)), reps=reps, all_ms=ts)


@torch.no_grad()
def measure_resources(model, prefill_lens=(512, 2048), decode_tokens=64, reps=5, prompt_len=128):
    """Dense-FP16 execution timing (pruned / fake-quantised models still run dense kernels).
    prefill: batch 1, fixed shape; decode: `decode_tokens` single-token steps with KV cache after a
    `prompt_len` prefill (prefill excluded from the decode time)."""
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(0)
    V = model.config.vocab_size
    out = {}
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    for L in prefill_lens:
        x = torch.randint(0, V, (1, L), generator=g).to(dev)
        out[f"prefill_{L}"] = _timeit(lambda: model(input_ids=x, use_cache=False), reps=reps)

    p = torch.randint(0, V, (1, prompt_len), generator=g).to(dev)

    def decode():
        o = model(input_ids=p, use_cache=True)
        pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync(); t = time.perf_counter()
        for _ in range(decode_tokens):
            o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync(); return (time.perf_counter() - t) * 1e3
    decode(); ts = [decode() for _ in range(reps)]
    out[f"decode_{decode_tokens}"] = dict(median_ms=float(np.median(ts)), mean_ms=float(np.mean(ts)),
                                          std_ms=float(np.std(ts)), reps=reps, per_token_ms=float(np.median(ts) / decode_tokens))
    if dev.type == "cuda":
        out["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    else:
        out["peak_alloc_gib"] = None
    out["device"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    out["note"] = "dense FP16 kernels; zeros / fake-quantised weights give no kernel-level saving"
    return out
