"""PA4 Task 1 driver.  Resumable: every condition is cached in <out>/conditions/<name>.json(.npz).

    python run_task1.py --data-dir /path/to/atml-pa4-datasets --out results          # official manifests
    python run_task1.py --fallback-public --out results                              # seeded stand-ins
    python run_task1.py --tiny --out /tmp/smoke                                      # CPU smoke test

Order (enforced): baseline -> P1/P2 -> probes (calibration set) -> SELECTION ON THE DEV MANIFEST ONLY
(frozen to selection/frozen.json) -> P3/Q1/Q2/Q3/2:4 test evaluations.
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import calib as K
import prune as P
import quant as Q
import alloc as A
import evaluate as E

SPARSITIES = [0.25, 0.50, 0.75]
BITS = [8, 4, 3]


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        os.makedirs(f"{self.out}/conditions", exist_ok=True); os.makedirs(f"{self.out}/selection", exist_ok=True)
        C.set_seed()
        t = time.perf_counter()
        if a.tiny:
            self.model, self.tok, self.data = make_tiny()
            dtype_note = "float32 (tiny smoke test)"
        else:
            if a.data_dir and not a.revision:   # pin the checkpoint to the revision locked by setup_data.py
                a.revision = __import__("data").model_revision_from(a.data_dir)
            self.model, self.tok = C.load_model(a.model, torch.float16, a.device, a.revision)
            self.data = __import__("data").load_all(self.tok, a.data_dir, a.fallback_public)
            dtype_note = "float16"
        self.log(f"model+data loaded in {time.perf_counter() - t:.0f}s")
        self.orig = C.snapshot(self.model)
        self.enum = C.check_enumeration(self.model)
        self.hs = self.data["hellaswag"]
        self.meta = dict(model=a.model, revision=a.revision, dtype=dtype_note, seed=C.SEED,
                         torch=torch.__version__, device=E.get_device() if hasattr(E, "get_device") else "?",
                         gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                         attn=getattr(self.model.config, "_attn_implementation", "?"),
                         enumeration=self.enum, provenance=self.data["provenance"])
        try:
            import transformers; self.meta["transformers"] = transformers.__version__
        except Exception:
            pass
        C.save_json(self.meta, f"{self.out}/meta.json")
        # calibration statistics (one shared pass: Wanda norms, AWQ means, sampled rows)
        t = time.perf_counter(); E.sync()
        C.restore(self.model, self.orig)
        self.stats = K.collect(self.model, self.data["calib"], n_sample=a.n_sample)
        E.sync(); self.calib_time = time.perf_counter() - t
        self.log(f"calibration pass: {self.calib_time:.1f}s, {self.stats['n_tokens']} tokens")
        C.save_json(dict(calib_time_s=self.calib_time, n_tokens=self.stats["n_tokens"],
                         sample_rows=self.stats["sample_rows"]), f"{self.out}/calibration.json")
        self.budgets = {}

    def log(self, *x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    # ------------------------------------------------------------------ evaluation of one condition
    def run_condition(self, name, build, hs_n, extra=None):
        jp, zp = f"{self.out}/conditions/{name}.json", f"{self.out}/conditions/{name}.npz"
        if os.path.exists(jp):
            self.log(f"[cached] {name}"); return C.load_json(jp)
        self.log(f"=== {name}")
        C.restore(self.model, self.orig)
        E.sync(); t = time.perf_counter()
        info = build() or {}
        E.sync(); ctime = time.perf_counter() - t
        rec = dict(name=name, compress_time_s=ctime, **(extra or {}))
        arrays = {}
        for key in ("wikitext2", "c4val", "dev"):
            wins = self.data[key] if key != "dev" else self.data["dev"]
            m, s, c = E.evaluate_ppl(self.model, wins)
            rec.setdefault("ppl", {})[key] = m; arrays[f"{key}_nll"] = s; arrays[f"{key}_cnt"] = c
        hs, ll, corr, corr_n = E.hellaswag_scores(self.model, self.tok, self.hs[:hs_n])
        rec["hellaswag"] = hs; arrays["hs_ll"] = ll; arrays["hs_correct"] = corr; arrays["hs_correct_norm"] = corr_n
        arrays["hs_gold"] = np.array([d["gold"] for d in self.hs[:hs_n]])
        rec["storage"] = self.storage(info)
        rec["resources"] = E.measure_resources(self.model, reps=self.a.reps, decode_tokens=self.a.decode_tokens,
                                               prefill_lens=self.a.prefill_lens)
        rec["info"] = {k: v for k, v in info.items() if k != "out_err"}
        rec["out_err"] = info.get("out_err")
        if rec["out_err"]:
            v = np.array(list(rec["out_err"].values())); rec["out_err_mean"] = float(v.mean())
        np.savez(zp, **arrays)
        C.save_json(rec, jp)
        self.log(f"    wiki {rec['ppl']['wikitext2']['ppl']:.3f}  c4 {rec['ppl']['c4val']['ppl']:.3f}  "
                 f"dev {rec['ppl']['dev']['ppl']:.3f}  HS acc {hs['acc']:.4f}/{hs['acc_norm']:.4f} (n={hs['n']})")
        return rec

    def storage(self, info):
        s = dict(dense_fp16_bytes=C.dense_fp16_bytes(self.model), **{f"sparse_{k}": v for k, v in C.sparse_model_bytes(self.model).items()})
        if "bits_map" in info:
            nb, eb = C.avg_bits_per_eligible_weight(self.model, info["bits_map"])
            s.update(packed_bytes=C.quant_model_bytes(self.model, info["bits_map"]), nominal_bits=nb, effective_bits_incl_metadata=eb)
        s["uncompressed_bytes"] = C.uncompressed_bytes(self.model)
        return s

    # ------------------------------------------------------------------ builders
    def prune_builder(self, kind, sparsity=None, k=None, nm=None):
        def b():
            rep = P.apply_pruning(self.model, self.orig, kind, k_per_proj=k, sparsity=sparsity, stats=self.stats, nm=nm)
            r = P.sparsity_report(rep)
            return dict(out_err={n: v["out_err"] for n, v in rep.items()}, per_proj_sparsity={n: v["sparsity"] for n, v in rep.items()}, **r)
        return b

    def quant_builder(self, bits_map, awq, quantize=True):
        def b():
            log = Q.quantize_model(self.model, self.orig, self.stats, bits_map, awq, quantize=quantize)
            return dict(out_err=log["out_err"], bits_map=bits_map, awq_alpha={k: v["alpha"] for k, v in log["groups"].items()},
                        awq_verify_max_rel=max(log["verify"].values()) if log["verify"] else None,
                        awq_group_err={k: (v["err_alpha0"], v["err_best"]) for k, v in log["groups"].items()})
        return b

    def dev_ppl_of(self, build):
        C.restore(self.model, self.orig)
        info = build()
        m, _, _ = E.evaluate_ppl(self.model, self.data["dev"])
        return m["ppl"], info

    # ------------------------------------------------------------------ main flow
    def run(self):
        a = self.a
        full = a.hs_full
        base = self.run_condition("baseline", lambda: {}, full)
        # score-distribution diagnostics (RQ1)
        sp = f"{self.out}/score_stats.json"
        if not os.path.exists(sp):
            C.restore(self.model, self.orig)
            C.save_json(P.score_statistics(self.model, self.orig, self.stats), sp)
        for s in SPARSITIES:
            for kind, tag in (("magnitude", "P1"), ("wanda", "P2")):
                self.run_condition(f"{tag}_s{int(s * 100)}", self.prune_builder(kind, sparsity=s),
                                   full if s == 0.5 else a.hs_sub, dict(kind=kind, target_sparsity=s))
        # budgets: packed bytes of uniform AWQ INT4 / INT3 (same as Q1 storage)
        C.restore(self.model, self.orig)
        self.budgets = {b: C.quant_model_bytes(self.model, C.uniform_bits(self.model, b)) for b in BITS}
        C.save_json(self.budgets, f"{self.out}/selection/budgets.json")
        frozen = self.select()
        # ---- everything below may touch the test splits
        for s in (0.5, 0.75):
            f = frozen["P3"][str(s)]
            self.run_condition(f"P3_s{int(s * 100)}", self.prune_builder("wanda", k=f["k"]), full if s == 0.5 else a.hs_sub,
                               dict(kind="wanda_nonuniform", target_sparsity=s, design=f["design"], lam=f["lam"],
                                    allocation=f["sparsity"]))
        for b in BITS:
            for tag, awq in (("Q1", False), ("Q2", True)):
                self.run_condition(f"{tag}_b{b}", self.quant_builder(C.uniform_bits(self.model, b), awq),
                                   full if b in (4, 3) else a.hs_sub, dict(kind=tag, bits=b))
        for b in (4, 3):
            f = frozen["Q3"][str(b)]
            self.run_condition(f"Q3_int{b}budget", self.quant_builder(f["bits_map"], True), full,
                               dict(kind="mixed", budget_bytes=self.budgets[b], design=f["design"], gamma=f["gamma"],
                                    bits_map=f["bits_map"]))
        self.run_condition("S24_wanda_2to4", self.prune_builder("wanda", nm=(2, 4)), a.hs_sub, dict(kind="wanda_2:4"))
        # function-preservation check of the AWQ rescaling (no rounding)
        self.run_condition("AWQ_rescale_only_b4", self.quant_builder(C.uniform_bits(self.model, 4), True, quantize=False), a.hs_sub,
                           dict(kind="awq_rescale_no_rounding"))
        self.log("done")

    # ------------------------------------------------------------------ dev-only selection
    def select(self):
        fp = f"{self.out}/selection/frozen.json"
        if os.path.exists(fp):
            self.log("[cached] frozen selection"); return C.load_json(fp)
        a = self.a
        probe = self.data["calib"][:a.n_probe]
        t0 = time.perf_counter()
        C.restore(self.model, self.orig)
        ps = A.prune_sensitivities(self.model, self.orig, self.stats, probe, log=self.log)
        C.restore(self.model, self.orig)
        qs = A.quant_sensitivities(self.model, self.orig, self.stats, probe, log=self.log)
        probe_time = time.perf_counter() - t0
        C.save_json(dict(prune=ps, quant={k: v for k, v in qs.items()}, probe_time_s=probe_time,
                         probe_sequence_count=a.n_probe), f"{self.out}/selection/sensitivities.json")
        frozen = dict(P3={}, Q3={}, probe_time_s=probe_time, rule="min dev perplexity; dev manifest only")
        cand_log = dict(P3=[], Q3=[])
        C.restore(self.model, self.orig)
        for tgt in (0.5, 0.75):
            best = None
            for design in ("iso_loss", "owl", "block_cos"):
                for lam in a.lam_grid:
                    al = A.allocate_sparsity(self.model, ps[design], tgt, lam)
                    ppl, _ = self.dev_ppl_of(self.prune_builder("wanda", k=al["k"]))
                    cand_log["P3"].append(dict(target=tgt, design=design, lam=lam, dev_ppl=ppl, residual=al["residual"],
                                               min_s=min(al["sparsity"].values()), max_s=max(al["sparsity"].values())))
                    self.log(f"  P3 {tgt} {design} lam={lam}: dev ppl {ppl:.3f}")
                    if best is None or ppl < best[0]:
                        best = (ppl, design, lam, al)
            frozen["P3"][str(tgt)] = dict(design=best[1], lam=best[2], dev_ppl=best[0], k=best[3]["k"], sparsity=best[3]["sparsity"],
                                          zeroed=best[3]["zeroed"], uniform_zeroed=best[3]["uniform_zeroed"], residual=best[3]["residual"])
        for b in (4, 3):
            best = None
            for design in ("iso_loss", "rel_err"):
                for gamma in a.gamma_grid:
                    bm, used = A.allocate_bits(self.model, qs[design], self.budgets[b], gamma)
                    assert used <= self.budgets[b]
                    ppl, _ = self.dev_ppl_of(self.quant_builder(bm, True))
                    cand_log["Q3"].append(dict(budget_bits=b, design=design, gamma=gamma, dev_ppl=ppl, bytes=used,
                                               budget=self.budgets[b], hist={str(x): sum(1 for v in bm.values() if v == x) for x in (2, 3, 4, 8)}))
                    self.log(f"  Q3 int{b}-budget {design} gamma={gamma}: dev ppl {ppl:.3f} ({used}/{self.budgets[b]} B)")
                    if best is None or ppl < best[0]:
                        best = (ppl, design, gamma, bm, used)
            frozen["Q3"][str(b)] = dict(design=best[1], gamma=best[2], dev_ppl=best[0], bits_map=best[3], packed_bytes=best[4],
                                        budget=self.budgets[b])
        C.save_json(cand_log, f"{self.out}/selection/candidates.json")
        C.save_json(frozen, fp)
        self.log(f"selection frozen ({C.file_sha(fp)}), {time.perf_counter() - t0:.0f}s")
        return frozen


# ----------------------------------------------------------------------------- tiny smoke-test model
class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [(ord(c) * 7) % 900 + 3 for c in text]}


def make_tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(C.SEED)
    cfg = Qwen2Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).float().eval()
    # make activations non-uniform so Wanda/AWQ have something to find
    with torch.no_grad():
        for l in C.eligible_linears(model).values():
            l.weight.mul_(1 + 2 * torch.rand(1, l.weight.shape[1]))
    g = torch.Generator().manual_seed(1)
    r = lambda n, L: [torch.randint(3, 900, (L,), generator=g) for _ in range(n)]
    tok = FakeTok()
    docs = []
    rng = np.random.RandomState(0)
    for i in range(64):
        ctx = "".join(rng.choice(list("abcdefgh "), 40))
        docs.append(dict(id=i, query="Topic: " + ctx, choices=["".join(rng.choice(list("abcdefgh "), 12 + j)) for j in range(4)], gold=int(rng.randint(4))))
    data = dict(calib=r(16, 64), dev=r(4, 64), wikitext2=r(4, 64), c4val=r(4, 64), hellaswag=docs,
                provenance=dict(source="tiny random model smoke test"))
    return model, tok, data


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir"); p.add_argument("--fallback-public", action="store_true"); p.add_argument("--tiny", action="store_true")
    p.add_argument("--out", default="results"); p.add_argument("--model", default=C.MODEL_ID); p.add_argument("--revision", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-sample", type=int, default=2048, help="calibration rows kept per layer input")
    p.add_argument("--n-probe", type=int, default=32, help="calibration sequences used by sensitivity probes")
    p.add_argument("--lam-grid", type=float, nargs="+", default=[0.03, 0.06, 0.12])
    p.add_argument("--gamma-grid", type=float, nargs="+", default=[1.0, 0.5])
    p.add_argument("--reps", type=int, default=5); p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--prefill-lens", type=int, nargs="+", default=[512, 2048])
    p.add_argument("--hs-full", type=int, default=2000); p.add_argument("--hs-sub", type=int, default=512)
    a = p.parse_args()
    if a.tiny:
        a.n_sample, a.n_probe, a.reps, a.decode_tokens, a.prefill_lens, a.hs_full, a.hs_sub = 256, 4, 2, 4, [64, 128], 32, 16
    return a


if __name__ == "__main__":
    Runner(parse()).run()
