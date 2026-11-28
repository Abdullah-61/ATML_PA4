"""Task 2 report artefacts: tables (markdown/csv) and figures built ONLY from saved results.  No interpretation is written.

  python make_report2.py --in results2 --out results2/report
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BINS = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]


def md(df, path, floatfmt=".4g"):
    df.to_csv(path.replace(".md", ".csv"), index=False)
    try:
        open(path, "w").write(df.to_markdown(index=False, floatfmt=floatfmt))
    except Exception:
        open(path, "w").write(df.to_string(index=False))


# ================================================================== Part A
def report_a(inp, out):
    p = f"{inp}/partA/partA.json"
    if not os.path.exists(p):
        return
    R = json.load(open(p))
    json.dump(R["meta"], open(f"{out}/A_meta.json", "w"), indent=1)
    c = pd.DataFrame(R["correctness"])
    md(c, f"{out}/A_correctness_full.md")
    cols = [k for k in ("dtype", "L", "method", "status", "fwd_rel_l2", "fwd_max_abs", "dq_rel_l2", "dk_rel_l2", "dv_rel_l2") if k in c]
    md(c[cols], f"{out}/A_error_vs_fp32_reference.md")
    md(pd.DataFrame(R["causality"]), f"{out}/A_causality.md")
    md(pd.DataFrame(R["edge_cases"]), f"{out}/A_edge_cases.md")
    md(pd.DataFrame(R["tile_sweep"]), f"{out}/A_tile_sweep.md")
    b = pd.DataFrame(R["benchmark"])
    md(b, f"{out}/A_benchmark_full.md")
    be = b[b.status != "ok"].groupby(["method", "dtype", "status"]).L.apply(lambda s: ",".join(map(str, s))).reset_index()
    md(be, f"{out}/A_backend_unsupported_table.md")
    bk = b[b.status == "ok"].groupby(["method", "dtype"]).backend.agg(lambda s: ",".join(sorted(set(s)))).reset_index()
    md(bk, f"{out}/A_backend_dispatched.md")
    for dtype in ("fp16", "fp32"):
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
        for m, g in b[(b.dtype == dtype) & (b.status == "ok")].groupby("method"):
            for a, col, ttl in zip(ax, ("fwd_ms_median", "fwdbwd_ms_median", "fwd_peak_alloc_mb", "fwdbwd_peak_alloc_mb"),
                                   ("forward ms", "forward+backward ms", "forward peak alloc MB", "fwd+bwd peak alloc MB")):
                a.plot(g.L, g[col], marker="o", label=m); a.set_title(f"{ttl} ({dtype})"); a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("L")
        ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/A_latency_memory_{dtype}.png", dpi=130); plt.close()
    e = c[(c.status == "ok") & c.get("fwd_rel_l2", pd.Series(dtype=float)).notna()] if "fwd_rel_l2" in c else None
    if e is not None and len(e):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for a, dtype in zip(ax, ("fp16", "fp32")):
            for m, g in e[e.dtype == dtype].groupby("method"):
                a.plot(g.L, g.fwd_rel_l2, marker="o", label=m)
            a.set_yscale("log"); a.set_xscale("log", base=2); a.set_title(f"forward rel-L2 error vs FP32 dense ({dtype})")
        ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/A_error_vs_length.png", dpi=130); plt.close()


# ================================================================== Part B
def load_b(inp):
    runs = []
    for p in sorted(glob.glob(f"{inp}/partB/run_*_s*.json")):
        runs.append(json.load(open(p)))
    return runs


def report_b(inp, out):
    runs = load_b(inp)
    if not runs:
        return
    rows = []
    for r in runs:
        for cell, t in r["test"].items():
            K, reg = int(cell.split("_")[0][1:]), cell.split("_")[1]
            row = dict(model=r["name"], seed=r["seed"], K_test=K, regime_test=reg, acc=t["acc"], loss=t["loss"], n_queries=t["n_queries"], kind="trained")
            for b in BINS:
                row[f"acc{b}"] = t["bins"][b]["acc"]
            rows.append(row)
        for cell, t in r.get("test_windowmask_control", {}).items():
            K, reg = int(cell.split("_")[0][1:]), cell.split("_")[1]
            row = dict(model=r["name"] + "+testtime_W64", seed=r["seed"], K_test=K, regime_test=reg, acc=t["acc"], loss=t["loss"], n_queries=t["n_queries"], kind="mask_control")
            for b in BINS:
                row[f"acc{b}"] = t["bins"][b]["acc"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/B_test_all_seeds.csv", index=False)
    agg = df.groupby(["model", "K_test", "regime_test"]).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), loss_mean=("loss", "mean"), n_seeds=("seed", "nunique")).reset_index()
    md(agg, f"{out}/B_test_accuracy_by_K_regime.md")
    pivot = agg.pivot_table(index="model", columns=["K_test", "regime_test"], values="acc_mean")
    pivot.to_csv(f"{out}/B_accuracy_matrix.csv")
    flat = pivot.round(3).copy(); flat.columns = [f"K{k}_{r}" for k, r in flat.columns]; md(flat.reset_index(), f"{out}/B_accuracy_matrix.md")
    bins = df.groupby(["model", "K_test"])[[f"acc{b}" for b in BINS]].mean().reset_index()
    md(bins, f"{out}/B_accuracy_by_distance_bin.md")
    # trained-at-K annotation + parameter counts + training cost
    meta = pd.DataFrame([dict(model=r["name"], seed=r["seed"], kind=r["kind"], K_train=r["K_train"], regime_train=r["regime_train"], n_params=r["n_params"],
                              train_seconds=r["train_seconds"], peak_train_mem_mb=r["peak_train_mem_mb"], final_train_loss=r["final_train_loss"]) for r in runs])
    md(meta.groupby(["model", "K_train", "regime_train", "kind"]).agg(n_params=("n_params", "first"), train_s_mean=("train_seconds", "mean"), peak_mem_mb=("peak_train_mem_mb", "mean"),
                                                                         final_train_loss=("final_train_loss", "mean"), seeds=("seed", "nunique")).reset_index(), f"{out}/B_training_cost.md")
    # learning curves
    names = sorted({r["name"] for r in runs})
    fig, ax = plt.subplots(2, (len(names) + 1) // 2, figsize=(3.6 * ((len(names) + 1) // 2), 6.5), squeeze=False)
    for a, n in zip(ax.ravel(), names):
        for r in [x for x in runs if x["name"] == n]:
            c = np.array(r["train_curve"]); a.plot(c[:, 0], c[:, 1], alpha=0.6, label=f"s{r['seed']}")
        a.set_title(n, fontsize=8); a.set_xlabel("update"); a.set_ylabel("train CE")
    ax.ravel()[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{out}/B_learning_curves_train.png", dpi=130); plt.close()
    fig, ax = plt.subplots(2, (len(names) + 1) // 2, figsize=(3.6 * ((len(names) + 1) // 2), 6.5), squeeze=False)
    for a, n in zip(ax.ravel(), names):
        for reg, ls in (("near", "-"), ("far", "--"), ("mixed", ":")):
            for r in [x for x in runs if x["name"] == n]:
                a.plot([d["step"] for d in r["dev_curve"]], [d[f"dev_{reg}_acc"] for d in r["dev_curve"]], ls, alpha=0.6, color={"near": "C0", "far": "C3", "mixed": "C2"}[reg])
        a.set_title(n + " (dev acc: near blue/far red/mixed green)", fontsize=6); a.set_ylim(0, 1.02)
    plt.tight_layout(); plt.savefig(f"{out}/B_learning_curves_dev_acc.png", dpi=130); plt.close()
    # accuracy by pairs: near/far/mixed per K
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, reg in zip(ax, ("near", "far", "mixed")):
        g = agg[agg.regime_test == reg]
        for m, gg in g.groupby("model"):
            a.errorbar(gg.K_test, gg.acc_mean, yerr=gg.acc_std.fillna(0), marker="o", label=m, capsize=2, lw=1)
        a.axhline(1 / 64, color="k", ls=":", lw=0.8); a.set_xscale("log", base=2); a.set_xticks([4, 8, 16]); a.set_xticklabels([4, 8, 16]); a.set_title(f"test accuracy, {reg}"); a.set_xlabel("K (pairs)")
    ax[0].legend(fontsize=5); plt.tight_layout(); plt.savefig(f"{out}/B_accuracy_vs_K.png", dpi=130); plt.close()
    # distance x load heatmap (rows = model, trained-K shown in the label)
    models = sorted(df[df.kind == "trained"].model.unique())
    ktr = {r["name"]: r["K_train"] for r in runs}
    fig, ax = plt.subplots(1, 3, figsize=(15, 0.45 * len(models) + 2), sharey=True)
    for a, K in zip(ax, (4, 8, 16)):
        M = np.array([[df[(df.model == m) & (df.K_test == K) & (df.regime_test == "mixed")][f"acc{b}"].mean() for b in BINS] for m in models], dtype=float)
        im = a.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto"); a.set_xticks(range(4)); a.set_xticklabels(BINS, fontsize=7); a.set_title(f"test K={K}, mixed set")
        for i in range(len(models)):
            for j in range(4):
                a.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=6)
    ax[0].set_yticks(range(len(models))); ax[0].set_yticklabels([f"{m} (trained K={ktr[m]})" for m in models], fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.02); plt.savefig(f"{out}/B_distance_by_load_heatmap.png", dpi=130, bbox_inches="tight"); plt.close()
    # train-versus-test mask control
    ctrl = agg[agg.model.str.contains("testtime_W64")]
    md(ctrl, f"{out}/B_mask_control_dense_testtime_W64.md")
    # theory + inference sweep
    if os.path.exists(f"{inp}/partB/theory.json"):
        th = json.load(open(f"{inp}/partB/theory.json"))
        rows = []
        for k, s in th["states"].items():
            rows.append(dict(method=k, kv_cache_bytes_per_layer=s["kv_cache_bytes"], linear_state_bytes_per_layer=s["linear_state_bytes"], total_state_bytes_per_layer=s["total_state_bytes"],
                             **{f"pairs_per_head[{kk}]": vv for kk, vv in s["attended_pairs_per_head"].items()}))
        md(pd.DataFrame(rows), f"{out}/B_theory_state_and_pairs_T256.md")
    if os.path.exists(f"{inp}/partB/inference_sweep.json"):
        sw = pd.DataFrame(json.load(open(f"{inp}/partB/inference_sweep.json")))
        md(sw, f"{out}/B_inference_sweep_measured.md")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for m, g in sw[sw.status == "ok"].groupby("method"):
            ax[0].plot(g["T"], g.ms_median, marker="o", label=m); ax[1].plot(g["T"], g.peak_alloc_mb, marker="o", label=m)
        for a, t in zip(ax, ("forward ms (2-layer model)", "peak allocated MB")):
            a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(t); a.set_xlabel("T")
        ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/B_inference_sweep.png", dpi=130); plt.close()


def report_b3(inp, out):
    """Curriculum intervention vs the two window baselines (same test sequences; bootstrap over sequences)."""
    runs = [r for r in load_b(inp) if r["name"].startswith("b3_")]
    if not runs:
        return
    name = runs[0]["name"]
    base = {"window_K16_mixed": "baseline (trained on mixed)", "window_K16_near": "near-only reference (trained on near only)"}
    rng = np.random.RandomState(6304)
    rows = []
    seeds = sorted({r["seed"] for r in runs})
    for ref, label in base.items():
        for reg in ("near", "far", "mixed"):
            per = []
            for s in seeds:
                try:
                    a = np.load(f"{inp}/partB/arrays_{name}_s{s}.npz")[f"K16_{reg}_correct"].mean(1)
                    b = np.load(f"{inp}/partB/arrays_{ref}_s{s}.npz")[f"K16_{reg}_correct"].mean(1)
                except Exception:
                    continue
                per.append((a, b))
            if not per:
                continue
            A = np.mean([p[0] for p in per], 0); Bv = np.mean([p[1] for p in per], 0)
            idx = rng.randint(0, len(A), (2000, len(A)))
            d = (A[idx] - Bv[idx]).mean(1)
            rows.append(dict(intervention=name, reference=f"{ref} ({label})", test_set=f"K16_{reg}", intervention_acc=float(A.mean()), reference_acc=float(Bv.mean()),
                             diff=float(A.mean() - Bv.mean()), ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)), n_seeds=len(per), n_sequences=len(A),
                             per_seed_diff=str([round(float(p[0].mean() - p[1].mean()), 4) for p in per])))
    md(pd.DataFrame(rows), f"{out}/B3_vs_baselines.md")
    base_n = [r for r in load_b(inp) if r["name"] == "window_K16_mixed"]
    res = dict(intervention=name, n_params=runs[0]["n_params"], baseline_n_params=base_n[0]["n_params"] if base_n else None,
               curriculum=runs[0].get("curriculum"), realised_reachable_query_fraction_per_phase=runs[0].get("reachable_fraction"),
               extra_persistent_state_bytes_per_layer=0, spec=runs[0]["spec"], seeds=seeds,
               final_dev_acc_by_seed={r["seed"]: r["dev_curve"][-1] for r in runs})
    p = f"{inp}/partB/b3_prediction_and_spec.json"
    if os.path.exists(p):
        res["prediction_and_spec_as_run"] = json.load(open(p))
    json.dump(res, open(f"{out}/B3_resources_and_protocol.json", "w"), indent=1, default=str)


# ================================================================== Part C
def boot_diff(a, b, n=2000, seed=6304):
    rng = np.random.RandomState(seed); N = len(a)
    idx = rng.randint(0, N, (n, N))
    d = (a[idx].mean(1) - b[idx].mean(1))
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def report_c(inp, out):
    p = f"{inp}/partC/per_prompt_policy.jsonl"
    if not os.path.exists(p):
        return
    df = pd.DataFrame([json.loads(l) for l in open(p)])
    df["em"] = df.correct.astype(float)
    df["em_given_ref_correct"] = np.where(df.ref_correct, df.em, np.nan)
    pols = ["ref", "sinkrecent", "qaware", "int4_tok", "int4_chk", "hybrid"]
    main = df.groupby("policy").agg(n=("id", "nunique"), exact_match=("em", "mean"), em_given_ref_correct=("em_given_ref_correct", "mean"), nll_mean_per_token=("nll_mean", "mean"),
                                    kl_last_mean=("kl_last", "mean"), kl_teacher_forced_mean=("kl_tf_mean", "mean"), evidence_retained=("evidence_retained_frac", "mean"),
                                    stored_bytes_mean=("stored_bytes", "mean"), frac_of_fp16=("frac_of_fp16", "mean"), budget_bytes_mean=("budget_bytes", "mean"),
                                    n_fp16_positions=("n_fp16", "mean")).reindex(pols).reset_index()
    md(main, f"{out}/C_matched_budget_table.md")
    for fac in ("target_tokens", "position", "distractors"):
        g = df.groupby([fac, "policy"]).agg(exact_match=("em", "mean"), nll=("nll_mean", "mean"), kl_last=("kl_last", "mean"), evidence=("evidence_retained_frac", "mean"), n=("id", "nunique")).reset_index()
        md(g, f"{out}/C_breakdown_by_{fac}.md")
    ct = df.groupby(["target_tokens", "position", "distractors", "policy"]).em.mean().unstack().reset_index()
    md(ct, f"{out}/C_cell_grid_descriptive.md")
    # paired bootstrap on prompts (2,000 resamples) for the principal differences
    piv = df.pivot(index="id", columns="policy", values="em")
    nll = df.pivot(index="id", columns="policy", values="nll_mean")
    kl = df.pivot(index="id", columns="policy", values="kl_last")
    pairs = [("qaware", "sinkrecent"), ("int4_chk", "int4_tok"), ("hybrid", "qaware"), ("hybrid", "int4_chk"), ("qaware", "int4_chk"),
             ("sinkrecent", "ref"), ("qaware", "ref"), ("int4_tok", "ref"), ("int4_chk", "ref"), ("hybrid", "ref")]
    rows = []
    for a, b in pairs:
        r = dict(comparison=f"{a} - {b}")
        for name, T in (("exact_match", piv), ("nll_mean", nll), ("kl_last", kl)):
            d, lo, hi = boot_diff(T[a].values.astype(float), T[b].values.astype(float))
            r[name] = d; r[name + "_ci_lo"] = lo; r[name + "_ci_hi"] = hi
        rows.append(r)
    md(pd.DataFrame(rows), f"{out}/C_paired_bootstrap_2000.md")
    # reconstruction errors (INT4 layouts)
    rec = df[df.policy.isin(["int4_tok", "int4_chk"])].groupby("policy").agg(recon_err_K=("recon_err_K", "mean"), recon_err_V=("recon_err_V", "mean")).reset_index()
    md(rec, f"{out}/C_reconstruction_error.md")
    # systems
    sysd = df.groupby("policy").agg(prefill_ms=("prefill_ms", "mean"), score_ms=("score_ms", "mean"), build_ms=("build_ms", "mean"), suffix_prefill_ms=("prefill_suffix_ms", "mean"), gen_ms=("gen_ms", "mean"),
                                    n_gen=("n_gen", "mean"), peak_alloc_mb=("peak_alloc_mb", "mean"), peak_over_baseline_mb=("peak_over_baseline_mb", "mean"),
                                    packed_stored_mb=("stored_bytes", lambda s: s.mean() / 2**20), fp16_tensor_alloc_mb=("fp16_tensor_bytes_allocated", lambda s: s.mean() / 2**20),
                                    shared_decode_component_mb=("decode_time_component_bytes_fp16", lambda s: s.mean() / 2**20), total_live_end_mb=("total_live_bytes_end", lambda s: s.mean() / 2**20)).reindex(pols).reset_index()
    md(sysd, f"{out}/C_systems_cost.md")
    lens = df.groupby("target_tokens").agg(L_total_mean=("L_total", "mean"), L_total_min=("L_total", "min"), L_total_max=("L_total", "max"), L_ctx_mean=("L_ctx", "mean")).reset_index()
    md(lens, f"{out}/C_actual_token_lengths.md")
    hy = df[df.policy == "hybrid"][["id", "extra_fp16", "int2_groups", "fp16_residual", "n_fp16", "stored_bytes", "budget_bytes"]]
    md(hy.describe().reset_index(), f"{out}/C_hybrid_allocation_summary.md")
    # figure: accuracy by factor
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a, fac in zip(ax, ("target_tokens", "position", "distractors")):
        g = df.groupby([fac, "policy"]).em.mean().unstack()[pols]
        g.plot.bar(ax=a, rot=0, width=0.85); a.set_ylabel("exact match"); a.set_title(f"by {fac}"); a.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(f"{out}/C_accuracy_by_factor.png", dpi=130); plt.close()
    if os.path.exists(f"{inp}/partC/c1_validation.json"):
        md(pd.DataFrame(json.load(open(f"{inp}/partC/c1_validation.json"))), f"{out}/C1_validation.md")
    if os.path.exists(f"{inp}/partC/aligned_generations.json"):
        al = json.load(open(f"{inp}/partC/aligned_generations.json"))
        lines = []
        for a_ in al:
            lines.append(f"### {a_['id']}  gold={a_['gold']}  evidence tokens={a_['evidence_tokens']}  context tokens={a_['L_ctx']}")
            lines += [f"- {p}: `{t}`" for p, t in a_["gens"].items()]
            lines += [f"- FP16 positions kept ({p}): {r}" for p, r in a_["fp16_positions"].items()]
        open(f"{out}/C_aligned_generations.md", "w").write("\n".join(lines))
    if os.path.exists(f"{inp}/partC/codec_bench.json"):
        cb = pd.DataFrame(json.load(open(f"{inp}/partC/codec_bench.json")))
        md(cb, f"{out}/C_codec_benchmark.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results2"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or f"{a.inp}/report"; os.makedirs(out, exist_ok=True)
    for f in (report_a, report_b, report_b3, report_c):
        try:
            f(a.inp, out)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f.__name__, e)
    print("report written to", out)


if __name__ == "__main__":
    main()
