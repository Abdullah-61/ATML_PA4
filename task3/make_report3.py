"""Task 3 report artefacts: tables (markdown/csv) and figures from saved results only.  No interpretation is written.

  python make_report3.py --in results3 --out results3/report
"""
import argparse, collections, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma, c, v):
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi

POS_BINS = [(1, 16, "[1,16]"), (17, 32, "[17,32]"), (33, 64, "[33,64]"), (65, 192, "[65,192] (long)")]


def md(df, path, floatfmt=".4g"):
    df.to_csv(path.replace(".md", ".csv"), index=False)
    try:
        open(path, "w").write(df.to_markdown(index=False, floatfmt=floatfmt))
    except Exception:
        open(path, "w").write(df.to_string(index=False))


def jl(p):
    import gzip
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        return [json.loads(l) for l in gzip.open(p + ".gz", "rt")]
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def pos_bin(p):
    for lo, hi, n in POS_BINS:
        if lo <= p <= hi:
            return n


def boot_mean_ci(x, n=2000, seed=6304):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.RandomState(seed)
    m = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_boot(a, b, n=2000, seed=6304):
    """a, b aligned per prompt; returns mean difference and 95% CI from resampling prompts."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return boot_mean_ci(d, n, seed)


# ================================================================== sampler tests
def report_tests(inp, out):
    p = f"{inp}/tests/sampler_tests.json"
    if not os.path.exists(p):
        return
    t = json.load(open(p))
    rows = [dict(test=k, gamma=v["gamma"], n=v["n"], residual=v["residual"], chi2=v["chi2"], dof=v["dof"], p_value=v["p_value"], min_expected=v["min_expected"],
                 proposed=v["stat_proposed"], accepted=v["stat_accepted"], rounds=v["stat_rounds"]) for k, v in t["toy"].items()]
    md(pd.DataFrame(rows), f"{out}/T_sampler_chi2.md")
    md(pd.DataFrame(t["toy"]["correct_gamma2"]["table"]), f"{out}/T_sampler_joint_sequences_gamma2.md")
    md(pd.DataFrame(t["toy"]["negative_control_gamma2"]["table"]), f"{out}/T_sampler_joint_sequences_negative_control.md")
    r = t["real"]
    md(pd.DataFrame(r["split_prefill"]), f"{out}/T_split_prefill.md")
    md(pd.DataFrame(r["rollback"]), f"{out}/T_rollback_cache_tests.md")
    md(pd.DataFrame(r["same_model"]), f"{out}/T_same_model_acceptance.md")
    md(pd.DataFrame([dict(k=k, count=v) for k, v in r["round_type_counts"].items()]), f"{out}/T_round_types_observed.md")
    json.dump(dict(passes=t["passes"], full_accept=r["has_full_accept_round"], one_token=r["has_one_token_round"], gamma0_final=r["has_gamma0_final_round"]),
              open(f"{out}/T_sampler_pass_flags.json", "w"), indent=1)


# ================================================================== training
def report_train(inp, out):
    rows, curves = [], {}
    for m in ("off_policy", "on_policy"):
        for s in (6304, 6305):
            p = f"{inp}/train/train_{m}_s{s}.json"
            if not os.path.exists(p):
                continue
            d = json.load(open(p)); su = d["summary"]
            tot_cost = sum(su["cost_ms"].values()) / 1000.0
            rows.append(dict(method=m, seed=s, updates=su["n_updates"], skipped_overflow=su["skipped_overflow_updates"], scored_math=su["scored_tokens"]["math"],
                             scored_short=su["scored_tokens"]["short"], presentations=su["n_presentations"], truncated_at_quota=su["n_truncated_presentations"],
                             resp_len_mean=su["response_len_mean"], eos_terminated=su["termination_counts"]["eos"], cap_terminated=su["termination_counts"]["cap"],
                             lora_params=su["lora_params"], base_params=su["student_params_base"], peak_mem_mb=su["peak_mem_mb"], train_wall_s=su["train_seconds"],
                             teacher_rollout_s=su["cost_ms"]["teacher_rollout_ms"] / 1000, student_rollout_s=su["cost_ms"]["student_rollout_ms"] / 1000,
                             teacher_scoring_s=su["cost_ms"]["teacher_scoring_ms"] / 1000, student_fwd_bwd_s=su["cost_ms"]["student_fwd_bwd_ms"] / 1000,
                             optimizer_s=su["cost_ms"]["optimizer_ms"] / 1000, adapter_merge_ms=su["merge"]["merge_ms"], backbone_load_ms=su["merge"]["backbone_load_ms"],
                             merge_max_abs_logit_diff=max(c["max_abs_logit_diff"] for c in su["merge"]["check"]),
                             merge_argmax_agree=float(np.mean([c["argmax_agree"] for c in su["merge"]["check"]])), total_cost_s=tot_cost + su["merge"]["merge_ms"] / 1000))
            curves[(m, s)] = d["updates"]
    if not rows:
        return
    md(pd.DataFrame(rows), f"{out}/D_training_summary.md")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for (m, s), u in curves.items():
        x = [a["scored_total"]["math"] + a["scored_total"]["short"] for a in u]
        ax[0].plot(x, [a["mean_kl_per_token"] for a in u], label=f"{m} s{s}", lw=1)
        ax[1].plot([a["elapsed_s"] for a in u], [a["mean_kl_per_token"] for a in u], lw=1)
    ax[0].set_xlabel("teacher-scored response tokens"); ax[1].set_xlabel("wall-clock s (rollouts included for on-policy)")
    for a in ax:
        a.set_ylabel("training KL(pT||q) per token (update mean)"); a.set_yscale("log")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/D_training_curves.png", dpi=130); plt.close()
    md(pd.DataFrame([dict(method=m, seed=s, **{k: v for k, v in a.items() if k != "scored_total"}) for (m, s), u in curves.items() for a in u]), f"{out}/D_training_updates_full.md")


# ================================================================== distribution alignment
def report_banks(inp, out):
    rows = jl(f"{inp}/eval/bank_metrics.jsonl")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["pos_bin"] = df.position.map(pos_bin)
    df["draft_group"] = df.draft.str.replace(r"_s\d+$", "", regex=True)
    metrics = ["fkl", "rkl", "tv", "agree", "exp_accept"]
    full = df.groupby(["bank", "draft"])[metrics].mean().reset_index(); full["n_prefixes"] = df.groupby(["bank", "draft"]).size().values
    md(full, f"{out}/D_bank_metrics_overall.md")
    md(df.groupby(["bank", "draft", "domain"])[metrics].mean().reset_index(), f"{out}/D_bank_metrics_by_domain.md")
    md(df.groupby(["bank", "draft", "pos_bin"])[metrics].mean().reset_index(), f"{out}/D_bank_metrics_by_position.md")
    md(df.groupby(["bank", "draft", "domain", "pos_bin"])[metrics].mean().reset_index(), f"{out}/D_bank_metrics_by_domain_position.md")
    # seed dispersion of the trained students (mean over the two seeds, and their spread)
    g = df[df.draft != "original"].groupby(["bank", "draft_group", "draft"])[metrics].mean().reset_index()
    md(g.groupby(["bank", "draft_group"])[metrics].agg(["mean", lambda x: x.max() - x.min()]).reset_index(), f"{out}/D_bank_metrics_seed_dispersion.md")
    # paired bootstrap over prompts, same prefix IDs: on-policy minus off-policy, and each minus original
    prompts = sorted(df.prompt_id.unique())
    rows2 = []
    for bank in sorted(df.bank.unique()):
        pv = df[df.bank == bank].pivot_table(index="prompt_id", columns="draft", values=["tv", "fkl"], aggfunc="mean")
        for met in ("tv", "fkl"):
            for seed in (6304, 6305):
                for a, b in ((f"on_policy_s{seed}", f"off_policy_s{seed}"), (f"off_policy_s{seed}", "original"), (f"on_policy_s{seed}", "original")):
                    if a in pv[met] and b in pv[met]:
                        m, lo, hi = paired_boot(pv[met][a].values, pv[met][b].values)
                        rows2.append(dict(bank=bank, metric=met, seed=seed, comparison=f"{a} - {b}", diff=m, ci_lo=lo, ci_hi=hi, n_prompts=len(pv)))
    md(pd.DataFrame(rows2), f"{out}/D_bank_paired_bootstrap.md")
    # aligned prefix-level disagreements: fixed rule = 3 highest-TV prefixes of the ORIGINAL draft per domain on the teacher bank
    sel = df[(df.bank == "teacher") & (df.draft == "original")].sort_values("tv", ascending=False).groupby("domain").head(3)[["prompt_id", "domain", "position", "tv"]]
    pivot = df[df.bank == "teacher"].pivot_table(index=["prompt_id", "position"], columns="draft", values="tv").reset_index()
    md(sel.merge(pivot, on=["prompt_id", "position"], suffixes=("_original", "")), f"{out}/D_aligned_prefix_disagreements.md")
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a, met in zip(ax, ("tv", "fkl", "exp_accept")):
        pv = full.pivot(index="bank", columns="draft", values=met)
        pv.plot.bar(ax=a, rot=30, width=0.85, legend=False); a.set_title(met)
    ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{out}/D_bank_metrics_overall.png", dpi=130); plt.close()
    # target-vs-speculative consistency
    cons = pd.DataFrame(jl(f"{inp}/eval/consistency_samples.jsonl"))
    if len(cons):
        res = []
        for dom in ["all"] + sorted(cons.domain.unique()):
            c = cons if dom == "all" else cons[cons.domain == dom]
            pv = c.groupby(["prompt_id", "kind"])[["mean_logp", "mean_entropy", "length"]].mean().reset_index().pivot(index="prompt_id", columns="kind")
            for met in ("mean_logp", "mean_entropy", "length"):
                m, lo, hi = paired_boot(pv[met]["speculative"].values, pv[met]["target"].values)
                res.append(dict(domain=dom, metric=met, speculative_minus_target=m, ci_lo=lo, ci_hi=hi, n_prompts=len(pv),
                                target_mean=float(pv[met]["target"].mean()), speculative_mean=float(pv[met]["speculative"].mean())))
        md(pd.DataFrame(res), f"{out}/D_target_vs_speculative_consistency.md")
    # course-bank (teacher) vs own spec-bank statistics at matched prefix-bank construction
    tb = df[(df.draft == "original") & df.bank.isin(["teacher", "exact_spec_original_gamma4"])].groupby(["bank", "domain"])[metrics + ["teacher_entropy"]].mean().reset_index()
    md(tb, f"{out}/D_teacher_vs_exact_spec_bank_original_draft.md")


# ================================================================== accuracy
def report_accuracy(inp, out):
    rows = jl(f"{inp}/eval/accuracy.jsonl")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["decoding"] = np.where(df["sample"], "temperature1_sample", "greedy")
    agg = df.groupby(["model", "decoding", "domain"]).agg(n=("correct", "size"), correct=("correct", "mean"), extractable=("extractable", "mean"), truncated=("truncated", "mean"),
                                                          mean_tokens=("n_tokens", "mean"), format_compliant=("format_compliant", "mean")).reset_index()
    md(agg, f"{out}/D_standalone_accuracy.md")
    pr = df[df.decoding == "greedy"].pivot_table(index="prompt_id", columns="model", values="correct", aggfunc="mean")
    res = []
    for a in [c for c in pr.columns if c not in ("original", "target_1.5B")]:
        m, lo, hi = paired_boot(pr[a].values, pr["original"].values)
        res.append(dict(model=a, vs="original", greedy_accuracy_diff=m, ci_lo=lo, ci_hi=hi, n_prompts=len(pr)))
    md(pd.DataFrame(res), f"{out}/D_accuracy_paired_vs_original_greedy.md")


# ================================================================== speculative benchmark
def report_bench(inp, out, results_root):
    rows = jl(f"{inp}/bench/spec_benchmark.jsonl")
    if not rows:
        return
    recs = []
    for r in rows:
        s, t = r["spec"], r["target_only"]
        rec = dict(draft=r["draft"], gamma=r["gamma"], rep=r["rep"], prompt_id=r["prompt_id"], domain=r["domain"], order=r["order"], prompt_len=r["prompt_len"],
                   n_tok=s["n_tokens"], t_n_tok=t["n_tokens"], spec_ms=s["total_ms"], tgt_ms=t["total_ms"], tps_spec=s["n_tokens"] / s["total_ms"] * 1000, tps_tgt=t["n_tokens"] / t["total_ms"] * 1000,
                   accepted=s["accepted"], proposed=s["proposed"], examined=s["examined"], rounds=s["rounds"], draft_passes=s["draft_passes"], target_passes=s["target_passes"],
                   eos=s["finished_eos"], trunc=s["truncated"], peak_spec=s["peak_mem_mb"], peak_tgt=t["peak_mem_mb"], wasted_after_eos=s["wasted_after_eos"],
                   **{k: s.get(k, 0.0) for k in ("ms_prefill_target", "ms_prefill_draft", "ms_draft", "ms_target", "ms_accept", "ms_rollback", "ms_host_other")})
        rec["out_len_bin"] = "1-8" if rec["n_tok"] <= 8 else ("9-32" if rec["n_tok"] <= 32 else "33-64")
        recs.append(rec)
    df = pd.DataFrame(recs)
    df["ratio"] = df.tps_spec / df.tps_tgt
    df["draft_group"] = df.draft.str.replace(r"_s\d+$", "", regex=True)

    def summarize(g):
        return pd.Series(dict(
            n=len(g), accepted_per_examined=g.accepted.sum() / max(g.examined.sum(), 1), accepted_per_proposed=g.accepted.sum() / max(g.proposed.sum(), 1),
            mean_accepted_per_verification=g.accepted.sum() / max(g.rounds.sum(), 1), tokens_per_verification=g.n_tok.sum() / max(g.rounds.sum(), 1),
            target_passes_per_output_token=g.target_passes.sum() / g.n_tok.sum(), draft_passes_per_output_token=g.draft_passes.sum() / g.n_tok.sum(),
            tps_spec=g.n_tok.sum() / g.spec_ms.sum() * 1000, tps_target_only=g.t_n_tok.sum() / g.tgt_ms.sum() * 1000, speedup_ratio_of_totals=(g.n_tok.sum() / g.spec_ms.sum()) / (g.t_n_tok.sum() / g.tgt_ms.sum()),
            mean_prompt_ratio=g.ratio.mean(), eos_frac=g.eos.mean(), truncated_frac=g.trunc.mean(), wasted_draft_tokens_after_eos=g.wasted_after_eos.sum(),
            peak_mem_spec_mb=g.peak_spec.max(), peak_mem_target_only_mb=g.peak_tgt.max(), spec_latency_ms=g.spec_ms.mean(), target_latency_ms=g.tgt_ms.mean()))
    main = df.groupby(["draft", "gamma"]).apply(summarize, include_groups=False).reset_index()
    md(main, f"{out}/S_speculative_main.md")
    md(df.groupby(["draft", "gamma", "domain"]).apply(summarize, include_groups=False).reset_index(), f"{out}/S_speculative_by_domain.md")
    md(df.groupby(["draft", "gamma", "out_len_bin"]).apply(summarize, include_groups=False).reset_index(), f"{out}/S_speculative_by_output_length.md")
    df.to_csv(f"{out}/S_per_generation.csv", index=False)
    # per-round time decomposition (ms per round and share of generation time)
    dec = df.groupby(["draft", "gamma"]).apply(lambda g: pd.Series(dict(
        rounds=g.rounds.sum(), draft_ms_per_round=g.ms_draft.sum() / g.rounds.sum(), target_ms_per_round=g.ms_target.sum() / g.rounds.sum(),
        accept_ms_per_round=g.ms_accept.sum() / g.rounds.sum(), rollback_ms_per_round=g.ms_rollback.sum() / g.rounds.sum(),
        prefill_ms_per_request=(g.ms_prefill_target.sum() + g.ms_prefill_draft.sum()) / len(g), host_other_ms_per_request=g.ms_host_other.sum() / len(g),
        share_draft=g.ms_draft.sum() / g.spec_ms.sum(), share_target=g.ms_target.sum() / g.spec_ms.sum(), share_accept=g.ms_accept.sum() / g.spec_ms.sum(),
        share_rollback=g.ms_rollback.sum() / g.spec_ms.sum(), share_prefill=(g.ms_prefill_target.sum() + g.ms_prefill_draft.sum()) / g.spec_ms.sum(),
        share_host_other=g.ms_host_other.sum() / g.spec_ms.sum())), include_groups=False).reset_index()
    md(dec, f"{out}/S_round_time_decomposition.md")
    # paired bootstrap over prompts (mean of the two repetitions per prompt)
    pp = df.groupby(["draft", "gamma", "prompt_id"]).agg(ratio=("ratio", "mean"), acc=("accepted", "sum"), exm=("examined", "sum"), prop=("proposed", "sum")).reset_index()
    pp["acc_rate"] = pp.acc / pp.exm.clip(lower=1)
    res = []
    for g in (2, 4):
        sub = pp[pp.gamma == g]
        for d in sub.draft.unique():
            m, lo, hi = boot_mean_ci(sub[sub.draft == d].ratio.values)
            res.append(dict(gamma=g, comparison=f"{d}: spec/target throughput ratio (per prompt)", diff=m, ci_lo=lo, ci_hi=hi, n_prompts=int((sub.draft == d).sum())))
        pv = sub.pivot(index="prompt_id", columns="draft", values=["ratio", "acc_rate"])
        for met, name in (("ratio", "throughput ratio"), ("acc_rate", "accepted/examined")):
            for seed in (6304, 6305):
                for a, b in ((f"on_policy_s{seed}", f"off_policy_s{seed}"), (f"off_policy_s{seed}", "original"), (f"on_policy_s{seed}", "original")):
                    m, lo, hi = paired_boot(pv[met][a].values, pv[met][b].values)
                    res.append(dict(gamma=g, comparison=f"{name}: {a} - {b}", diff=m, ci_lo=lo, ci_hi=hi, n_prompts=len(pv)))
    md(pd.DataFrame(res), f"{out}/S_paired_bootstrap.md")
    # analytical vs measured speedup
    iso = json.load(open(f"{inp}/bench/isolated_costs.json"))["original"]
    isod = pd.DataFrame(iso)
    md(isod, f"{out}/S_isolated_decode_costs.md")
    cost = []
    for L in sorted(isod.cache_len.unique()):
        t1 = isod[(isod.model == "target") & (isod.cache_len == L) & (isod.n_tokens == 1)].ms_median.iloc[0]
        d1 = isod[(isod.model == "draft") & (isod.cache_len == L) & (isod.n_tokens == 1)].ms_median.iloc[0]
        for g in (2, 4):
            vt = isod[(isod.model == "target") & (isod.cache_len == L) & (isod.n_tokens == g + 1)].ms_median.iloc[0]
            c, v = d1 / t1, vt / t1
            for d, gg in main[main.gamma == g].groupby("draft"):
                a = float(gg.accepted_per_examined.iloc[0])
                cost.append(dict(cache_len=L, gamma=g, draft=d, c=c, v_gamma=v, alpha_hat=a, predicted_S=predicted_speedup(a, g, c, v), measured_S=float(gg.speedup_ratio_of_totals.iloc[0]),
                                 break_even_alpha=break_even_alpha(g, c, v)))
    md(pd.DataFrame(cost), f"{out}/S_predicted_vs_measured_speedup.md")
    # fixed-64 no-EOS diagnostic
    d2 = []
    for r in jl(f"{inp}/bench/fixed64_noeos.jsonl"):
        s, t = r["spec"], r["target_only"]
        d2.append(dict(draft=r["draft"], gamma=r["gamma"], prompt_id=r["prompt_id"], n=s["n_tokens"], accepted=s["accepted"], examined=s["examined"], proposed=s["proposed"], spec_ms=s["total_ms"], tgt_ms=t["total_ms"]))
    if d2:
        x = pd.DataFrame(d2).groupby(["draft", "gamma"]).apply(lambda g: pd.Series(dict(n=len(g), tokens=g.n.sum(), accepted_per_examined=g.accepted.sum() / g.examined.sum(),
                     speedup_ratio_of_totals=(g.n.sum() / g.spec_ms.sum()) / (g.n.sum() / g.tgt_ms.sum()))), include_groups=False).reset_index()
        md(x, f"{out}/S_fixed64_noeos_diagnostic.md")
    # merged vs unmerged
    um = json.load(open(f"{inp}/bench/unmerged_vs_merged.json")) if os.path.exists(f"{inp}/bench/unmerged_vs_merged.json") else []
    if um:
        u = pd.DataFrame([dict(draft=r["draft"], tps_spec=r["spec"]["n_tokens"] / r["spec"]["total_ms"] * 1000, ms_draft=r["spec"]["ms_draft"], rounds=r["spec"]["rounds"],
                               acc=r["spec"]["accepted"], exm=r["spec"]["examined"], n=r["spec"]["n_tokens"], ms=r["spec"]["total_ms"]) for r in um])
        md(u.groupby("draft").apply(lambda g: pd.Series(dict(n=len(g), tokens_per_s=g.n.sum() / g.ms.sum() * 1000, draft_ms_per_round=g.ms_draft.sum() / g.rounds.sum(),
                                                             accepted_per_examined=g.acc.sum() / g.exm.sum())), include_groups=False).reset_index(), f"{out}/S_merged_vs_unmerged_adapter.md")
    # deployment break-even
    tr = pd.read_csv(f"{out}/D_training_summary.csv") if os.path.exists(f"{out}/D_training_summary.csv") else None
    if tr is not None:
        sav = df.groupby(["draft", "gamma"]).apply(lambda g: pd.Series(dict(saving_ms_per_request=(g.tgt_ms - g.spec_ms).mean())), include_groups=False).reset_index()
        rows3 = []
        for _, r in sav.iterrows():
            t = tr[(tr.method + "_s" + tr.seed.astype(str)) == r.draft]
            up = float(t.total_cost_s.iloc[0]) if len(t) else 0.0
            orig = sav[(sav.draft == "original") & (sav.gamma == r.gamma)].saving_ms_per_request.iloc[0]
            inc = r.saving_ms_per_request - orig
            rows3.append(dict(draft=r.draft, gamma=r.gamma, upfront_cost_s=up, saving_ms_per_request_vs_target_only=r.saving_ms_per_request,
                              requests_to_amortise_vs_target_only=(up * 1000 / r.saving_ms_per_request) if r.saving_ms_per_request > 0 and up > 0 else None,
                              incremental_saving_vs_original_draft_ms=inc if r.draft != "original" else None,
                              requests_to_amortise_vs_original=(up * 1000 / inc) if r.draft != "original" and inc > 0 and up > 0 else None))
        md(pd.DataFrame(rows3), f"{out}/S_deployment_breakeven.md")
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a, met, ttl in zip(ax, ("accepted_per_examined", "speedup_ratio_of_totals", "target_passes_per_output_token"), ("accepted / examined", "speculative / target-only throughput", "target passes per output token")):
        pv = main.pivot(index="gamma", columns="draft", values=met); pv.plot.bar(ax=a, rot=0, width=0.85, legend=False); a.set_title(ttl)
    ax[1].axhline(1.0, color="k", lw=0.7); ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{out}/S_speculative_main.png", dpi=130); plt.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", default="results3"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or f"{a.inp}/report"; os.makedirs(out, exist_ok=True)
    for f in (report_tests, report_train, report_banks, report_accuracy, lambda i, o: report_bench(i, o, i)):
        try:
            f(a.inp, out)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", getattr(f, "__name__", "bench"), e)
    print("report written to", out)


if __name__ == "__main__":
    main()
