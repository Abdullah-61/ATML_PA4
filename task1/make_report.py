"""Builds tables, figures, paired bootstrap intervals and qualitative cases from <out>/ (written by
run_task1.py) into <out>/report/.  Contains no hard-coded numbers."""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SEED

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
OUT = a.out; REP = f"{OUT}/report"; os.makedirs(REP, exist_ok=True)
J = lambda p: json.load(open(p))

conds = {os.path.basename(p)[:-5]: J(p) for p in glob.glob(f"{OUT}/conditions/*.json")}
arr = {n: dict(np.load(f"{OUT}/conditions/{n}.npz")) for n in conds}
base = conds["baseline"]
rng = np.random.RandomState(SEED)


def ppl_of(s, c, idx=None):
    idx = slice(None) if idx is None else idx
    return float(np.exp(s[idx].sum() / c[idx].sum()))


def boot_ppl(a_name, b_name, key, B=a.boot):
    """paired bootstrap over whole windows: pooled NLL recomputed, then exponentiated. Returns diff b-a."""
    sa, ca, sb, cb = arr[a_name][f"{key}_nll"], arr[a_name][f"{key}_cnt"], arr[b_name][f"{key}_nll"], arr[b_name][f"{key}_cnt"]
    n = len(sa); d = []
    for _ in range(B):
        i = rng.randint(0, n, n); d.append(ppl_of(sb, cb, i) - ppl_of(sa, ca, i))
    pt = ppl_of(sb, cb) - ppl_of(sa, ca)
    return pt, np.percentile(d, 2.5), np.percentile(d, 97.5)


def boot_hs(a_name, b_name, key, B=a.boot):
    ca, cb = arr[a_name][key], arr[b_name][key]; n = min(len(ca), len(cb)); ca, cb = ca[:n].astype(float), cb[:n].astype(float)
    d = []
    for _ in range(B):
        i = rng.randint(0, n, n); d.append(cb[i].mean() - ca[i].mean())
    return float(cb.mean() - ca.mean()), np.percentile(d, 2.5), np.percentile(d, 97.5), n


# ---------------------------------------------------------------- 1. summary
order = ["baseline"] + [f"P{k}_s{s}" for s in (25, 50, 75) for k in (1, 2)] + ["P3_s50", "P3_s75", "S24_wanda_2to4"] \
    + [f"Q{k}_b{b}" for b in (8, 4, 3) for k in (1, 2)] + ["Q3_int4budget", "Q3_int3budget", "AWQ_rescale_only_b4"]
order = [n for n in order if n in conds]
rows = []
for n in order:
    c = conds[n]; st = c["storage"]
    d_hs = ""
    if n != "baseline":
        d, lo, hi, m = boot_hs("baseline", n, "hs_correct_norm")
        d_hs = f"{d:+.4f} [{lo:+.4f},{hi:+.4f}] (n={m})"
    dw = boot_ppl("baseline", n, "wikitext2") if n != "baseline" else (0, 0, 0)
    dc = boot_ppl("baseline", n, "c4val") if n != "baseline" else (0, 0, 0)
    rows.append(dict(
        condition=n, wiki_ppl=c["ppl"]["wikitext2"]["ppl"], wiki_dppl=f"{dw[0]:+.3f} [{dw[1]:+.3f},{dw[2]:+.3f}]",
        c4_ppl=c["ppl"]["c4val"]["ppl"], c4_dppl=f"{dc[0]:+.3f} [{dc[1]:+.3f},{dc[2]:+.3f}]", dev_ppl=c["ppl"]["dev"]["ppl"],
        N_wiki=c["ppl"]["wikitext2"]["N"], nll_wiki=c["ppl"]["wikitext2"]["nll"],
        hs_acc=c["hellaswag"]["acc"], hs_acc_norm=c["hellaswag"]["acc_norm"], hs_n=c["hellaswag"]["n"], d_acc_norm_vs_base=d_hs,
        eligible_sparsity=c["info"].get("achieved_sparsity", ""), packed_bytes=st.get("packed_bytes", ""),
        sparse16_bytes=st["sparse_bytes"], dense_fp16_bytes=st["dense_fp16_bytes"], nominal_bits=st.get("nominal_bits", ""),
        eff_bits=st.get("effective_bits_incl_metadata", ""), mean_out_err=c.get("out_err_mean", ""),
        compress_s=c["compress_time_s"], peak_gib=c["resources"].get("peak_alloc_gib"),
        prefill512_ms=c["resources"].get("prefill_512", {}).get("median_ms"), prefill2048_ms=c["resources"].get("prefill_2048", {}).get("median_ms"),
        decode64_ms=c["resources"].get("decode_64", {}).get("median_ms")))
import pandas as pd
df = pd.DataFrame(rows); df.to_csv(f"{REP}/summary.csv", index=False)
with open(f"{REP}/summary.md", "w") as f:
    try:
        f.write(df.to_markdown(index=False, floatfmt=".4g"))
    except ImportError:
        f.write(df.to_string())

# ---------------------------------------------------------------- 2. matched comparisons
cmp_rows = []
pairs = [("P2_s50", "P3_s50"), ("P2_s75", "P3_s75"), ("Q2_b4", "Q3_int4budget"), ("Q2_b3", "Q3_int3budget"),
         ("P1_s50", "P2_s50"), ("P1_s75", "P2_s75"), ("Q1_b4", "Q2_b4"), ("Q1_b3", "Q2_b3"), ("P2_s50", "S24_wanda_2to4")]
for x, y in pairs:
    if x not in conds or y not in conds:
        continue
    r = dict(pair=f"{y} - {x}")
    for key in ("wikitext2", "c4val"):
        d, lo, hi = boot_ppl(x, y, key); r[f"d_ppl_{key}"] = f"{d:+.3f} [{lo:+.3f},{hi:+.3f}]"
    for k in ("hs_correct", "hs_correct_norm"):
        d, lo, hi, n = boot_hs(x, y, k); r[f"d_{k}"] = f"{d:+.4f} [{lo:+.4f},{hi:+.4f}] n={n}"
    cmp_rows.append(r)
pd.DataFrame(cmp_rows).to_csv(f"{REP}/paired_bootstrap.csv", index=False)
open(f"{REP}/paired_bootstrap.md", "w").write(pd.DataFrame(cmp_rows).to_string(index=False))

# ---------------------------------------------------------------- 3. quality vs resource plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, axx in zip(("wikitext2", "c4val"), ax):
    for tag, lab, mk in (("P1", "magnitude", "o"), ("P2", "Wanda", "s"), ("P3", "Wanda non-uniform", "^")):
        xs = [(int(n.split("_s")[1]) / 100, conds[n]["ppl"][key]["ppl"]) for n in conds if n.startswith(tag + "_s")]
        xs.sort()
        if xs:
            axx.plot(*zip(*xs), marker=mk, label=lab)
    axx.axhline(base["ppl"][key]["ppl"], ls="--", c="gray", label="FP16"); axx.set_yscale("log")
    axx.set_xlabel("eligible-weight sparsity"); axx.set_ylabel(f"{key} perplexity"); axx.legend()
fig.tight_layout(); fig.savefig(f"{REP}/pruning_quality.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, axx in zip(("wikitext2", "c4val"), ax):
    for tag, lab, mk in (("Q1", "Q1 RTN", "o"), ("Q2", "Q2 AWQ-style", "s"), ("Q3", "Q3 mixed", "^")):
        xs = [(conds[n]["storage"]["packed_bytes"] / 2 ** 30, conds[n]["ppl"][key]["ppl"]) for n in conds if n.startswith(tag + "_")]
        xs.sort()
        if xs:
            axx.plot(*zip(*xs), marker=mk, ls="" if tag == "Q3" else "-", label=lab)
    axx.axhline(base["ppl"][key]["ppl"], ls="--", c="gray", label="FP16"); axx.set_yscale("log")
    axx.set_xlabel("packed model size incl. metadata (GiB)"); axx.set_ylabel(f"{key} perplexity"); axx.legend()
fig.tight_layout(); fig.savefig(f"{REP}/quant_quality.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 4. sensitivity + allocation maps
PT = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def grid_of(d):
    L = 1 + max(int(k.split(".")[2]) for k in d)
    M = np.full((L, 7), np.nan)
    for k, v in d.items():
        M[int(k.split(".")[2]), PT.index(k.split(".")[-1])] = v
    return M


def heat(ax, M, title, cmap="viridis", fmt=None):
    im = ax.imshow(M, aspect="auto", cmap=cmap); ax.set_xticks(range(7)); ax.set_xticklabels([p[:-5] for p in PT], rotation=45)
    ax.set_ylabel("block"); ax.set_title(title); plt.colorbar(im, ax=ax)


sp = f"{OUT}/selection/sensitivities.json"
if os.path.exists(sp):
    S = J(sp)
    fig, ax = plt.subplots(1, 3, figsize=(15, 6))
    for axx, k in zip(ax, ("iso_loss", "owl", "block_cos")):
        M = grid_of(S["prune"][k]); heat(axx, np.log10(np.maximum(M, 1e-6)) if k == "iso_loss" else M, f"prune sensitivity: {k}" + (" (log10 dNLL)" if k == "iso_loss" else ""))
    fig.tight_layout(); fig.savefig(f"{REP}/sensitivity_prune.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(15, 6))
    for axx, b in zip(ax, ("2", "3", "4")):
        M = grid_of({n: v[b] for n, v in S["quant"]["iso_loss"].items()}); heat(axx, np.log10(np.maximum(M, 1e-6)), f"quant sensitivity: dNLL @ {b}-bit (log10)")
    fig.tight_layout(); fig.savefig(f"{REP}/sensitivity_quant.png", dpi=150); plt.close(fig)
fp = f"{OUT}/selection/frozen.json"
if os.path.exists(fp):
    Fz = J(fp)
    fig, ax = plt.subplots(1, 4, figsize=(18, 6))
    heat(ax[0], grid_of(Fz["P3"]["0.5"]["sparsity"]), f"P3 sparsity @50% ({Fz['P3']['0.5']['design']}, lam={Fz['P3']['0.5']['lam']})", "magma")
    heat(ax[1], grid_of(Fz["P3"]["0.75"]["sparsity"]), f"P3 sparsity @75% ({Fz['P3']['0.75']['design']}, lam={Fz['P3']['0.75']['lam']})", "magma")
    heat(ax[2], grid_of(Fz["Q3"]["4"]["bits_map"]), f"Q3 bits, INT4 budget ({Fz['Q3']['4']['design']}, g={Fz['Q3']['4']['gamma']})", "plasma")
    heat(ax[3], grid_of(Fz["Q3"]["3"]["bits_map"]), f"Q3 bits, INT3 budget ({Fz['Q3']['3']['design']}, g={Fz['Q3']['3']['gamma']})", "plasma")
    fig.tight_layout(); fig.savefig(f"{REP}/allocation_maps.png", dpi=150); plt.close(fig)
    with open(f"{REP}/matched_budget_checks.md", "w") as f:
        for t in ("0.5", "0.75"):
            z = Fz["P3"][t]; f.write(f"P3 @{t}: zeroed {z['zeroed']} vs uniform {z['uniform_zeroed']} (residual {z['residual']} weights)\n")
        for b in ("4", "3"):
            z = Fz["Q3"][b]; f.write(f"Q3 INT{b} budget: packed {z['packed_bytes']} B <= {z['budget']} B (slack {z['budget'] - z['packed_bytes']} B)\n")

# ---------------------------------------------------------------- 5. calibration error vs held-out
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); pts = []
for n in order:
    c = conds[n]
    if "out_err_mean" in c and n != "baseline":
        pts.append((n, c["out_err_mean"], c["ppl"]["dev"]["ppl"], c["ppl"]["wikitext2"]["ppl"], c["ppl"]["c4val"]["ppl"]))
if pts:
    from scipy.stats import spearmanr
    names, e, dv, w, c4 = map(np.array, zip(*pts))
    e, dv, w, c4 = e.astype(float), dv.astype(float), w.astype(float), c4.astype(float)
    ax[0].scatter(e, w); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("mean calib. layer-output rel. error"); ax[0].set_ylabel("WikiText-2 ppl")
    ax[1].scatter(dv, w); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("dev ppl (selection criterion)"); ax[1].set_ylabel("WikiText-2 ppl")
    for i, nm in enumerate(names):
        ax[0].annotate(nm, (e[i], w[i]), fontsize=6)
    fig.tight_layout(); fig.savefig(f"{REP}/calib_vs_heldout.png", dpi=150)
    with open(f"{REP}/calib_vs_heldout.md", "w") as f:
        f.write(f"Spearman(calib out-err, wiki ppl) = {spearmanr(e, w)[0]:.3f}\nSpearman(dev ppl, wiki ppl) = {spearmanr(dv, w)[0]:.3f}\n"
                f"Spearman(dev ppl, c4 ppl) = {spearmanr(dv, c4)[0]:.3f}\n(all conditions pooled -> dominated by the sparsity/bit-width ordering; see per-family numbers in summary.csv)\n")
    # selection-candidate view: does dev rank candidates the same way test does for the chosen vs uniform?
plt.close(fig)

# ---------------------------------------------------------------- 6. RQ1 score statistics
sp = f"{OUT}/score_stats.json"
if os.path.exists(sp):
    St = J(sp); rows = []
    for pt in PT:
        v = [x for k, x in St.items() if k.endswith(pt)]
        rows.append(dict(proj=pt, act_norm_cv=np.mean([x["act_norm_cv"] for x in v]), act_max_over_median=np.mean([x["act_max_over_median"] for x in v]),
                         corr_logmag_logwanda=np.mean([x["corr_logmag_logwanda"] for x in v]), kept_set_jaccard_mag_vs_wanda_50=np.mean([x["mask_overlap_50"] for x in v]),
                         owl_outlier_ratio=np.mean([x["owl_outlier_ratio_M5"] for x in v])))
    pd.DataFrame(rows).to_csv(f"{REP}/score_stats_by_projection.csv", index=False)

# ---------------------------------------------------------------- 7. qualitative cases
with open(f"{REP}/qualitative.md", "w") as f:
    cfgs = [n for n in ("baseline", "P1_s50", "P2_s50", "P3_s50", "Q1_b3", "Q2_b3", "Q3_int3budget") if n in conds]
    n_hs = min(arr[n]["hs_ll"].shape[0] for n in cfgs)
    meta = J(f"{OUT}/meta.json"); rows_idx = meta["provenance"].get("hellaswag_rows", list(range(n_hs)))
    gold = None
    if "Q3_int3budget" in conds and "Q2_b3" in conds:
        d = arr["Q3_int3budget"]["hs_correct_norm"][:n_hs].astype(int) - arr["Q2_b3"]["hs_correct_norm"][:n_hs].astype(int)
        flip = list(np.argsort(-np.abs(d))[:3])
    else:
        flip = []
    fixed = list(range(4)) + [int(i) for i in flip if i >= 4]       # 4 fixed first IDs + 3 largest Q2->Q3 flips
    f.write("Fixed HellaSwag items (first four manifest positions + largest Q2->Q3 changes). Entries: summed log-likelihood per ending; * = argmax; acc_norm pick uses ll/char-length.\n\n")
    for i in fixed:
        f.write(f"### item {i} (HF row {rows_idx[i] if i < len(rows_idx) else '?'}), gold ending = {int(arr[cfgs[0]]['hs_gold'][i])}\n")
        for n in cfgs:
            ll = arr[n]["hs_ll"][i]; f.write(f"- {n}: " + ", ".join(f"{'*' if j == ll.argmax() else ''}{v:.2f}" for j, v in enumerate(ll)) +
                                             f" | correct={bool(arr[n]['hs_correct'][i])} norm_correct={bool(arr[n]['hs_correct_norm'][i])}\n")
        f.write("\n")
print("report written to", REP)
