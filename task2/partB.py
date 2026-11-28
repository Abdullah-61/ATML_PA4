"""Part B: associative recall (MQAR) -- training, evaluation, controls and inference sweep.

Protocol (fixed): AdamW peak LR 8e-4, wd 0.01, batch 32, 4,500 updates, 200 linear warm-up updates then linear
decay to 15% of peak, global-norm clipping 1.0, dev checkpoints at 500/1000/1500/2000/3000/4500, seeds 6304-6306.
Training sequences come from the staff generator (`make_example('train', ...)`); each seed uses a disjoint index
range; dev/test are the frozen staff files.  Task = query-position classification over the 64 value ids
(128..191): cross-entropy on the logits restricted to those 64 classes at the K query positions only.
"""
import gzip, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F

from mqar_models import MQARModel, SPECS, n_params, state_report, D_MODEL, N_HEAD, D_HEAD, W_LOCAL
from attn_ops import pair_counts

STEPS, BATCH, WARM, PEAK, WD, FLOOR = 4500, 32, 200, 8e-4, 0.01, 0.15
CKPTS = [500, 1000, 1500, 2000, 3000, 4500]
SEEDS = [6304, 6305, 6306]
VAL_LO, VAL_HI = 128, 192
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]
TRAIN_SPAN = STEPS * BATCH

# name -> (attention kind, train K, train regime)
RUNS = {}
for K in (4, 8, 16):
    RUNS[f"dense_K{K}_mixed"] = ("dense", K, "mixed")
    RUNS[f"window_K{K}_near"] = ("window", K, "near")
    RUNS[f"linear_K{K}_mixed"] = ("linear", K, "mixed")
RUNS["dense_K16_near"] = ("dense", 16, "near")
RUNS["window_K16_mixed"] = ("window", 16, "mixed")
RUNS["dilated_K4_mixed"] = ("dilated", 4, "mixed")
RUNS["dilated_K16_mixed"] = ("dilated", 16, "mixed")


def curriculum_mixed_fraction(u, c):
    """Fraction of mixed-regime examples in the batch at update u (the rest are near-only): 0 until `near_only_until`,
    linear ramp to 1 at `mixed_by`, then 1."""
    a, b = c["near_only_until"], c["mixed_by"]
    return 0.0 if u <= a else (1.0 if u >= b else (u - a) / (b - a))


def batch_at(pool, u, curriculum):
    sl = slice((u - 1) * BATCH, u * BATCH)
    if not curriculum:
        return pool[0][sl], pool[1][sl], pool[2][sl]
    nm = int(round(BATCH * curriculum_mixed_fraction(u, curriculum)))
    parts = [[t[sl][:nm] for t in pool["mixed"][:3]], [t[sl][:BATCH - nm] for t in pool["near"][:3]]]
    return tuple(torch.cat([parts[0][i], parts[1][i]]) for i in range(3))


def reachable_fraction(pool, curriculum, w=64):
    """Realised fraction of supervised queries with source-query distance < w, per training phase (diagnostic for the report)."""
    out = {}
    for name, (lo, hi) in dict(phase1_near_only=(1, curriculum["near_only_until"]), ramp=(curriculum["near_only_until"] + 1, curriculum["mixed_by"]),
                               phase3_mixed=(curriculum["mixed_by"] + 1, STEPS)).items():
        if hi < lo:
            continue
        tot = reach = 0
        for u in range(lo, hi + 1, max((hi - lo) // 50, 1)):
            d = pool["mixed"][3][(u - 1) * BATCH:u * BATCH]; n = pool["near"][3][(u - 1) * BATCH:u * BATCH]
            nm = int(round(BATCH * curriculum_mixed_fraction(u, curriculum)))
            dd = torch.cat([d[:nm], n[:BATCH - nm]])
            tot += dd.numel(); reach += int((dd < w).sum())
        out[name] = reach / max(tot, 1)
    return out


def lr_at(u):
    """u = 1-based optimizer update index."""
    if u <= WARM:
        return PEAK * u / WARM
    return PEAK * (1.0 - (1.0 - FLOOR) * (u - WARM) / (STEPS - WARM))


# ----------------------------------------------------------------------------- data
def _gen(args):
    sys.path.insert(0, args[0])
    from mqar_generator import make_example
    split, K, regime, lo, hi = args[1:]
    toks, qp, an, ds = [], [], [], []
    for i in range(lo, hi):
        e = make_example(split, K, regime, i)
        toks.append(e["tokens"]); qp.append(e["query_positions"]); an.append(e["answer_ids"]); ds.append(e["distances"])
    return np.array(toks, np.int16), np.array(qp, np.int16), np.array(an, np.int16), np.array(ds, np.int16)


def make_pool(scripts_dir, split, K, regime, start, count, workers=4):
    chunk = (count + workers * 4 - 1) // (workers * 4)
    jobs = [(scripts_dir, split, K, regime, a, min(a + chunk, start + count)) for a in range(start, start + count, chunk)]
    with Pool(workers) as p:
        parts = p.map(_gen, jobs)
    return [torch.from_numpy(np.concatenate([x[i] for x in parts]).astype(np.int64)) for i in range(4)]


def load_frozen(data_dir, name):
    recs = [json.loads(l) for l in gzip.open(os.path.join(data_dir, "data", "mqar", f"mqar_{name}.jsonl.gz"), "rt")]
    cells = {}
    for r in recs:
        cells.setdefault((r["K"], r["regime"]), []).append(r)
    out = {}
    for key, rs in cells.items():
        out[key] = dict(tokens=torch.tensor([r["tokens"] for r in rs]), qpos=torch.tensor([r["query_positions"] for r in rs]),
                        ans=torch.tensor([r["answer_ids"] for r in rs]), dist=torch.tensor([r["distances"] for r in rs]),
                        src=torch.tensor([r["source_positions"] for r in rs]), ids=[r["id"] for r in rs])
    return out


# ----------------------------------------------------------------------------- loss / eval
def query_logits(model, tokens, qpos, override=None):
    logits = model(tokens, override)                                      # (N,T,256)
    sel = logits.gather(1, qpos.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))   # (N,K,256) at query positions only
    return sel[..., VAL_LO:VAL_HI]                                        # 64 value classes


def qloss(model, tokens, qpos, ans, override=None):
    lg = query_logits(model, tokens, qpos, override)
    return F.cross_entropy(lg.reshape(-1, VAL_HI - VAL_LO), (ans - VAL_LO).reshape(-1))


@torch.no_grad()
def evaluate(model, cell, device, override=None, bs=256):
    model.eval()
    N = cell["tokens"].shape[0]
    corr, loss = [], []
    for i in range(0, N, bs):
        t, q, a = (cell[k][i:i + bs].to(device) for k in ("tokens", "qpos", "ans"))
        lg = query_logits(model, t, q, override).float()
        tgt = a - VAL_LO
        corr.append((lg.argmax(-1) == tgt).cpu())
        loss.append(F.cross_entropy(lg.reshape(-1, VAL_HI - VAL_LO), tgt.reshape(-1), reduction="none").view(tgt.shape).cpu())
    model.train()
    return torch.cat(corr), torch.cat(loss)


def summarize(corr, loss, dist):
    out = dict(acc=float(corr.float().mean()), loss=float(loss.mean()), n_queries=int(corr.numel()), n_seq=int(corr.shape[0]))
    out["bins"] = {}
    for lo, hi in BINS:
        m = (dist >= lo) & (dist < hi)
        out["bins"][f"[{lo},{hi})"] = dict(acc=float(corr[m].float().mean()) if m.any() else None, n=int(m.sum()))
    return out


# ----------------------------------------------------------------------------- training
def build(kind, feat_dim=None, spec=None):
    return MQARModel(spec or SPECS[kind], feat_dim=feat_dim)


def train_run(name, kind, K, regime, seed, pool, dev, test, device, out_dir, log=print, spec=None, feat_dim=None, save=True, curriculum=None):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(kind, feat_dim, spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=WD)
    curve, dev_curve = [], []
    t0 = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    run_loss, run_n = 0.0, 0
    for u in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(u)
        bt, bq, ba = batch_at(pool, u, curriculum)
        loss = qloss(model, bt.to(device), bq.to(device), ba.to(device))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.detach(); run_n += 1
        if u % 50 == 0:
            curve.append((u, float(run_loss) / run_n, lr_at(u))); run_loss, run_n = 0.0, 0
        if u in CKPTS:
            row = dict(step=u)
            for reg in ("near", "far", "mixed"):
                c, l = evaluate(model, dev[(K, reg)], device)
                row[f"dev_{reg}_acc"], row[f"dev_{reg}_loss"] = float(c.float().mean()), float(l.mean())
            dev_curve.append(row)
            tl = curve[-1][1] if curve else float(run_loss) / max(run_n, 1)
            log(f"    {name} s{seed} u={u} train_loss={tl:.4f} dev_mixed_acc={row['dev_mixed_acc']:.3f} near={row['dev_near_acc']:.3f} far={row['dev_far_acc']:.3f}")
    torch.cuda.synchronize()
    res = dict(name=name, kind=kind, K_train=K, regime_train=regime, seed=seed, n_params=n_params(model), train_seconds=time.perf_counter() - t0,
               peak_train_mem_mb=torch.cuda.max_memory_allocated() / 2**20, train_curve=curve, dev_curve=dev_curve,
               final_train_loss=(curve[-1][1] if curve else float('nan')), spec=spec or SPECS[kind], feat_dim=feat_dim,
               curriculum=curriculum, reachable_fraction=(reachable_fraction(pool, curriculum) if curriculum else None))
    if save:
        torch.save(model.state_dict(), f"{out_dir}/ckpt_{name}_s{seed}.pt")
    # final-test evaluation on every (K, regime) cell; per-query arrays are kept for bootstrap / heatmaps
    arrays, test_res, ctrl_res = {}, {}, {}
    for (Kt, reg), cell in sorted(test.items()):
        c, l = evaluate(model, cell, device)
        test_res[f"K{Kt}_{reg}"] = summarize(c, l, cell["dist"])
        arrays[f"K{Kt}_{reg}_correct"] = c.numpy(); arrays[f"K{Kt}_{reg}_loss"] = l.numpy().astype(np.float32)
        if kind == "dense":                                            # isolation control: W=64 mask at test time only
            c2, l2 = evaluate(model, cell, device, override="window")
            ctrl_res[f"K{Kt}_{reg}"] = summarize(c2, l2, cell["dist"])
            arrays[f"K{Kt}_{reg}_windowmask_correct"] = c2.numpy()
    res["test"], res["test_windowmask_control"] = test_res, ctrl_res
    np.savez_compressed(f"{out_dir}/arrays_{name}_s{seed}.npz", **arrays)
    json.dump(res, open(f"{out_dir}/run_{name}_s{seed}.json", "w"))
    return res


# ----------------------------------------------------------------------------- inference sweep + theory
@torch.no_grad()
def inference_sweep(device, lengths=(256, 1024, 4096, 8192), B=2, reps=10, warm=3, log=print):
    rows = []
    for name, spec_kind, impl in [("dense_sdpa", "dense", "quadratic"), ("window_dense_mask", "window", "quadratic"),
                                  ("dilated_dense_mask", "dilated", "quadratic"), ("linear_quadratic_form", "linear", "quadratic"),
                                  ("linear_recurrent_prefix", "linear", "recurrent")]:
        torch.manual_seed(0)
        model = MQARModel(SPECS[spec_kind])
        for blk in model.blocks:
            blk.attn.linear_impl = impl
        model = model.to(device).eval()
        for T in lengths:
            row = dict(method=name, T=T, B=B, status="ok")
            try:
                x = torch.randn(B, T, D_MODEL, device=device)
                for _ in range(warm):
                    model.forward_embeds(x)
                torch.cuda.synchronize(); ts = []
                for _ in range(reps):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); model.forward_embeds(x); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
                for blk in model.blocks:
                    blk.attn._masks.clear()
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                model.forward_embeds(x); torch.cuda.synchronize()
                row.update(ms_median=float(np.median(ts)), ms_mean=float(np.mean(ts)), ms_std=float(np.std(ts)),
                           peak_alloc_mb=(torch.cuda.max_memory_allocated() - base) / 2**20)
            except Exception as ex:
                row["status"] = "OOM" if "out of memory" in str(ex).lower() else f"error: {str(ex).splitlines()[0][:120]}"
                torch.cuda.empty_cache()
            rows.append(row)
        log(f"  [B sweep] {name} done")
        del model
    return rows


def theory(T=256):
    d = dict(T=T, pair_counts_per_head=pair_counts(T))
    d["states"] = {k: state_report(s, T) for k, s in SPECS.items()}
    d["receptive_field_window_2layers"] = 2 * (W_LOCAL - 1)
    return d
