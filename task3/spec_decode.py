"""Exact speculative sampling (Leviathan et al., 2023), written for this assignment.  Batch size 1.

Round (gamma_eff = min(gamma, remaining-1) proposals):
  1. DRAFT   feeds its pending tokens (1 or 2) and then its own proposals one at a time -> q_1..q_g, d_i ~ q_i
  2. TARGET  one forward over [pending token, d_1..d_g]                                  -> p_1..p_{g+1}
  3. ACCEPT  d_i accepted iff u_i < min(1, p_i(d_i)/q_i(d_i)); first rejection at i -> sample from the normalised
             positive residual [p_i - q_i]_+ ; if all g accepted -> BONUS token ~ p_{g+1}
  4. ROLLBACK target cache cropped to (n + a), draft cache to min(n + g - 1, n + a); the token that was just emitted
             (residual / bonus) is always left pending (not in either cache), so both caches represent EXACTLY the
             returned continuation.
Temperature 1 / top-p 1 (full-vocabulary softmax in FP32).
"""
import contextlib, math, time
import torch
from transformers import DynamicCache

from t3_common import sync


def verify_tokens(p, q, d, gen, residual="correct"):
    """p: (g+1,V) target probabilities, q: (g,V) draft probabilities, d: (g,) proposals (long).
    Returns (a, y): number of accepted proposals and the one extra token (residual sample or bonus).
    residual='p' is the deliberately WRONG sampler used as a negative control (samples p instead of [p-q]_+)."""
    g = d.shape[0]
    if g == 0:
        return 0, int(torch.multinomial(p[0], 1, generator=gen))
    idx = torch.arange(g, device=p.device)
    ratio = p[idx, d] / q[idx, d].clamp_min(1e-30)
    u = torch.rand(g, generator=gen, device=p.device)
    rej = u >= ratio                                         # accept iff u < min(1, ratio)  (u < 1 always)
    a = int(torch.where(rej.any(), rej.int().argmax(), torch.tensor(g, device=p.device)))   # one host sync per round
    if a == g:
        return a, int(torch.multinomial(p[g], 1, generator=gen))
    if residual == "p":
        return a, int(torch.multinomial(p[a], 1, generator=gen))
    r = (p[a] - q[a]).clamp_min(0)
    s = r.sum()
    r = r / s if float(s) > 0 else p[a]
    return a, int(torch.multinomial(r, 1, generator=gen))


# ----------------------------------------------------------------------------- toy exactness check
def toy_tables(seed=0, V=3):
    g = torch.Generator().manual_seed(seed)
    P = torch.rand(V + 1, V, generator=g) + 0.1
    Q = torch.rand(V + 1, V, generator=g) + 0.1
    return P / P.sum(-1, keepdim=True), Q / Q.sum(-1, keepdim=True)


def toy_generate(P, Q, gamma, length, gen, residual="correct"):
    V = P.shape[1]
    state = lambda seq: (seq[-1] + 1) if seq else 0          # first-order Markov chain; row 0 = start distribution
    x, stats = [], dict(rounds=0, proposed=0, accepted=0, full=0, one_token=0)
    while len(x) < length:
        r = length - len(x)
        g = min(gamma, r - 1)
        d, qs = [], []
        for _ in range(g):
            q = Q[state(x + d)]
            d.append(int(torch.multinomial(q, 1, generator=gen))); qs.append(q)
        ps = torch.stack([P[state(x + d[:i])] for i in range(g + 1)])
        a, y = verify_tokens(ps, torch.stack(qs) if g else torch.zeros(0, V), torch.tensor(d, dtype=torch.long), gen, residual)
        x += d[:a] + [y]
        stats["rounds"] += 1; stats["proposed"] += g; stats["accepted"] += a
        stats["full"] += int(g > 0 and a == g); stats["one_token"] += int(a + 1 == 1)
    return x, stats


def toy_chi2(n=100_000, gamma=2, length=3, residual="correct", seed=6304, V=3):
    """Empirical frequency of every length-`length` sequence vs the exact target joint probability (Pearson chi^2)."""
    from scipy.stats import chisquare
    import itertools
    P, Q = toy_tables(0, V)
    gen = torch.Generator().manual_seed(seed)
    counts = {s: 0 for s in itertools.product(range(V), repeat=length)}
    agg = dict(rounds=0, proposed=0, accepted=0, full=0, one_token=0)
    for _ in range(n):
        x, st = toy_generate(P, Q, gamma, length, gen, residual)
        counts[tuple(x)] += 1
        for k in agg:
            agg[k] += st[k]
    exact = {}
    for s in counts:
        pr, prev = 1.0, None
        for t in s:
            pr *= float(P[0 if prev is None else prev + 1, t]); prev = t
        exact[s] = pr
    keys = sorted(counts)
    obs = [counts[k] for k in keys]
    tot = sum(exact[k] for k in keys)                      # float32 tables: renormalise so expected counts sum to n exactly
    exp = [exact[k] / tot * n for k in keys]
    chi2, pval = chisquare(obs, exp)
    return dict(gamma=gamma, n=n, residual=residual, chi2=float(chi2), p_value=float(pval), dof=len(keys) - 1, min_expected=min(exp),
                table=[dict(seq="".join(map(str, k)), observed=o, expected=e, exact_prob=exact[k], empirical_prob=o / n) for k, o, e in zip(keys, obs, exp)],
                **{f"stat_{k}": v for k, v in agg.items()})


# ----------------------------------------------------------------------------- LM sampler
class Timers:
    """CUDA-event spans; read after the generation finishes (no extra synchronisation inside the loop)."""
    def __init__(self):
        self.spans = {}

    @contextlib.contextmanager
    def span(self, key):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); yield; e.record()
        self.spans.setdefault(key, []).append((s, e))

    def totals(self):
        sync()
        return {k: sum(s.elapsed_time(e) for s, e in v) for k, v in self.spans.items()}


def _fwd(model, ids, cache, last_only=False):
    x = torch.tensor([ids], device=model.device)
    kw = dict(logits_to_keep=1) if last_only else {}
    return model(input_ids=x, past_key_values=cache, use_cache=True, **kw).logits[0]


@torch.no_grad()
def speculative_generate(target, draft, prompt_ids, max_new, gamma, gen, eos, stop_on_eos=True, log_rounds=False):
    """Returns dict(tokens, stats).  `eos`: set of stop ids.  Output (when stop_on_eos) ends at the first EOS (inclusive)."""
    torch.cuda.reset_peak_memory_stats()
    T = Timers()
    x = list(prompt_ids)
    tc, dc = DynamicCache(), DynamicCache()
    sync(); t_start = time.perf_counter()
    with T.span("prefill_target"):
        _fwd(target, x[:-1], tc, last_only=True)
    with T.span("prefill_draft"):
        _fwd(draft, x[:-1], dc, last_only=True)
    out, rounds = [], []
    st = dict(rounds=0, proposed=0, accepted=0, examined=0, draft_passes=0, target_passes=0, eos_hit=False, wasted_after_eos=0)
    finished = False
    while len(out) < max_new and not finished:
        n = len(x)
        r = max_new - len(out)
        g = min(gamma, r - 1)
        d, qs = [], []
        with T.span("draft"):
            if g > 0:
                pending = x[dc.get_seq_length():]
                lg = _fwd(draft, pending, dc)[-1]
                for i in range(g):
                    q = torch.softmax(lg.float(), -1)
                    tok = int(torch.multinomial(q, 1, generator=gen))      # host sync (proposal needed as next input)
                    d.append(tok); qs.append(q)
                    if i < g - 1:
                        lg = _fwd(draft, [tok], dc)[-1]
                st["draft_passes"] += g
        with T.span("target"):
            lgp = _fwd(target, x[tc.get_seq_length():] + d, tc)             # pending (= [x[-1]]) + proposals
            p = torch.softmax(lgp.float(), -1)
            st["target_passes"] += 1
        with T.span("accept"):
            a, y = verify_tokens(p, torch.stack(qs) if g else p[:0], torch.tensor(d, device=p.device, dtype=torch.long), gen)
        new = d[:a] + [y]
        with T.span("rollback"):
            if stop_on_eos:
                for j, t in enumerate(new):
                    if t in eos:
                        st["wasted_after_eos"] += len(new) - j - 1
                        new = new[:j + 1]; finished = True; st["eos_hit"] = True
                        break
            x += new; out += new
            tc.crop(n + min(a, len(new)))                                    # keep x_old[:n] + accepted drafts
            if g > 0:
                dc.crop(min(n + g - 1, n + a, dc.get_seq_length()))
        st["rounds"] += 1; st["proposed"] += g; st["accepted"] += a
        st["examined"] += a + (1 if a < g else 0)
        if log_rounds:
            rounds.append((g, a))
    sync()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    tm = T.totals()
    st.update(n_tokens=len(out), total_ms=total_ms, peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20,
              **{f"ms_{k}": v for k, v in tm.items()}, finished_eos=bool(st["eos_hit"]), truncated=(len(out) >= max_new and not st["eos_hit"]))
    st["ms_host_other"] = total_ms - sum(tm.get(k, 0.0) for k in ("prefill_target", "prefill_draft", "draft", "target", "accept", "rollback"))
    if log_rounds:
        st["round_log"] = rounds
    return dict(tokens=out, stats=st, cache_lens=(tc.get_seq_length(), dc.get_seq_length()), final_x=x, caches=(tc, dc))


@torch.no_grad()
def target_only_generate(target, prompt_ids, max_new, gen, eos, stop_on_eos=True):
    torch.cuda.reset_peak_memory_stats()
    T = Timers()
    x = list(prompt_ids); tc = DynamicCache()
    sync(); t_start = time.perf_counter()
    with T.span("prefill_target"):
        _fwd(target, x[:-1], tc, last_only=True)
    out = []; hit = False
    with T.span("decode"):
        while len(out) < max_new:
            lg = _fwd(target, x[tc.get_seq_length():], tc)[-1]
            tok = int(torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=gen))
            x.append(tok); out.append(tok)
            if stop_on_eos and tok in eos:
                hit = True; break
    sync()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    tm = T.totals()
    return dict(tokens=out, stats=dict(n_tokens=len(out), total_ms=total_ms, target_passes=len(out), peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20,
                                       finished_eos=hit, truncated=(len(out) >= max_new and not hit), **{f"ms_{k}": v for k, v in tm.items()}))


# ----------------------------------------------------------------------------- real-model correctness tests
@torch.no_grad()
def cache_tests(target, draft, tok, prompts, eos, log=print):
    """(1) split-prefill equivalence; (2) rollback: after speculative generation both caches equal a fresh forward over
    the tokens they claim to hold; (3) draft == target gives 100% acceptance; (4) variable gamma / 1-token / full rounds."""
    from t3_common import chat_ids, seeded_gen
    res = dict(split_prefill=[], rollback=[], same_model=[], rounds=[])
    for k, pr in enumerate(prompts):
        ids = chat_ids(tok, pr)
        for name, m in (("target", target), ("draft", draft)):
            full = m(input_ids=torch.tensor([ids], device=m.device)).logits[0, -1].float()
            c = DynamicCache(); _fwd(m, ids[:-1], c, last_only=True)
            inc = _fwd(m, ids[-1:], c)[-1].float()
            c2 = DynamicCache(); _fwd(m, ids[:len(ids) // 2], c2, last_only=True); _fwd(m, ids[len(ids) // 2:-1], c2, last_only=True)
            inc2 = _fwd(m, ids[-1:], c2)[-1].float()
            res["split_prefill"].append(dict(model=name, prompt=k, max_abs_diff_one_split=float((full - inc).abs().max()), max_abs_diff_two_splits=float((full - inc2).abs().max()),
                                             argmax_equal=bool(full.argmax() == inc.argmax() == inc2.argmax())))
        for gamma in (1, 2, 4):
            gen = seeded_gen(1000 + k * 10 + gamma)
            o = speculative_generate(target, draft, ids, 24, gamma, gen, eos, stop_on_eos=False, log_rounds=True)
            seq = o["final_x"]
            t_len, d_len = o["cache_lens"]
            ok_t = t_len == len(seq) - 1
            ok_d = d_len <= len(seq) - 1
            # cached keys/values must equal those of a fresh forward over exactly the tokens the cache claims to hold
            diffs = {}
            for name, m, cch, L in (("target", target, o["caches"][0], t_len), ("draft", draft, o["caches"][1], d_len)):
                fresh = DynamicCache(); _fwd(m, seq[:L], fresh, last_only=True)
                nl = len(fresh.layers)
                diffs[name] = max(float((fresh.layers[i].keys - cch.layers[i].keys).abs().max()) for i in (0, nl // 2, nl - 1))
                diffs[name + "_scale"] = max(float(fresh.layers[i].keys.abs().max()) for i in (0, nl // 2, nl - 1))
            res["rollback"].append(dict(prompt=k, gamma=gamma, target_cache_len=t_len, draft_cache_len=d_len, seq_len=len(seq), target_len_ok=ok_t, draft_len_ok=ok_d,
                                        rounds=o["stats"]["rounds"], n_tokens=len(o["tokens"]),
                                        max_key_diff_vs_fresh_target=diffs["target"], max_key_diff_vs_fresh_draft=diffs["draft"],
                                        max_key_abs_target=diffs["target_scale"], max_key_abs_draft=diffs["draft_scale"]))
            res["rounds"] += o["stats"]["round_log"]
    # draft == target => all proposals accepted
    for k, pr in enumerate(prompts[:2]):
        ids = chat_ids(tok, pr)
        o = speculative_generate(target, target, ids, 24, 4, seeded_gen(5 + k), eos, stop_on_eos=False)
        s = o["stats"]
        res["same_model"].append(dict(prompt=k, accepted=s["accepted"], proposed=s["proposed"], rate=s["accepted"] / max(s["proposed"], 1)))
    from collections import Counter
    c = Counter((g, a) for g, a in res["rounds"])
    res["round_type_counts"] = {f"gamma{g}_accepted{a}": v for (g, a), v in sorted(c.items())}
    res["has_full_accept_round"] = any(g > 0 and a == g for g, a in res["rounds"])
    res["has_one_token_round"] = any(a == 0 for g, a in res["rounds"])
    res["has_gamma0_final_round"] = any(g == 0 for g, a in res["rounds"])
    res.pop("rounds")
    return res
