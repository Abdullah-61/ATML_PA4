"""PA4 Task 3 driver.  Stages (each resumable by its output files):
  setup  data/revisions/tokenizer check/course prefix banks
  tests  toy chi-square + real-model cache tests for the exact sampler
  train  off-policy and on-policy LoRA distillation, seeds 6304/6305, merge + merge check
  eval   banks (teacher/original/spec/own-student), distribution metrics, consistency check, standalone accuracy
  bench  speculative benchmark (gamma 2,4; 2 reps), no-EOS diagnostic, isolated costs, unmerged-adapter timing
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t3_common as C
import spec_decode as SD
import distill as D
import evaluate3 as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--out", default="results3")
    ap.add_argument("--stages", default="setup,tests,train,eval,bench"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/log.txt", "a")

    def log(*s):
        m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(m, flush=True); logf.write(m + "\n"); logf.flush()

    repo = a.data_dir
    stages = a.stages.split(",")
    smoke = a.smoke
    sd = C.import_setup_data(repo)
    data = C.load_task3_data(repo, sd)
    rev = data["revisions"]
    test_prompts = data["test_prompts"]
    if smoke:
        test_prompts = data["math_test"][:3] + data["short_test"][:2] + data["short_test"][30:33]
    quota = dict(math=600, short=200) if smoke else dict(math=30_000, short=10_000)
    D.set_quota(quota)
    tt, td = C.load_tokenizers(rev)
    tok = tt
    eos = C.eos_ids(tok)
    C.save_json(dict(revisions=rev, smoke=smoke, torch=torch.__version__, gpu=torch.cuda.get_device_name(0), n_test=len(test_prompts),
                     domains={d: sum(p["domain"] == d or (d == "math" and p["domain"] == "math") for p in data["test_prompts"]) for d in ("math", "short_familiar", "short_shifted")},
                     n_math_train=len(data["math_train"]), n_short_train=len(data["short_train"])), f"{out}/meta.json")

    # ------------------------------------------------------------------ setup
    if "setup" in stages:
        log("== setup: tokenizer agreement")
        chk = C.check_tokenizers(tt, td, [p["prompt"] for p in data["test_prompts"][:60]] + [p["prompt"] for p in data["short_train"][:30]] + ["Example 123", "A complicated example with 𝜋"])
        C.save_json(chk, f"{out}/setup/tokenizer_check.json"); log("tokenizer check", chk["ok"], chk["n_checked"])
        assert chk["ok"], chk["mismatches"][:3]
        bank = os.path.join(repo, "data", "prefix_banks", "prefix_banks_locked.jsonl.gz")
        if not os.path.exists(bank):
            log("== setup: generating course prefix banks (teacher, original_draft)")
            t = time.time(); tgt, dr = C.load_models(rev)
            times = E.make_course_banks(tgt, dr, tok, test_prompts, bank)
            C.save_json(dict(seconds=time.time() - t, per_bank_ms=times, note="own re-implementation of setup_data.py --prefix-banks (staff script incompatible with transformers 4.57.1 generate())"),
                        f"{out}/setup/prefix_bank_generation_time.json")
            del tgt, dr; torch.cuda.empty_cache()
        for k in ("model_target", "model_draft", "gsm8k"):
            pass

    # ------------------------------------------------------------------ tests
    if "tests" in stages and not os.path.exists(f"{out}/tests/sampler_tests.json"):
        log("== tests: toy chi-square")
        n = 4000 if smoke else 100_000
        toy = {}
        for name, kw in (("correct_gamma2", dict(gamma=2)), ("negative_control_gamma2", dict(gamma=2, residual="p")), ("correct_gamma1", dict(gamma=1)), ("correct_gamma3", dict(gamma=3))):
            toy[name] = SD.toy_chi2(n=n, **kw); r = toy[name]
            log(f"   toy {name}: chi2={r['chi2']:.2f} p={r['p_value']:.4g} min_expected={r['min_expected']:.1f}")
        tgt, dr = C.load_models(rev)
        log("== tests: real-model cache tests")
        real = SD.cache_tests(tgt, dr, tok, [p["prompt"] for p in data["test_prompts"][:3]] + [data["short_test"][0]["prompt"]], eos)
        C.save_json(dict(toy=toy, real=real, passes=dict(
            correct_not_rejected=all(toy[k]["p_value"] >= 0.01 for k in toy if k.startswith("correct")),
            negative_control_rejected=toy["negative_control_gamma2"]["p_value"] < 0.01,
            min_expected_ge_10=all(toy[k]["min_expected"] >= 10 for k in toy))), f"{out}/tests/sampler_tests.json")
        del tgt, dr; torch.cuda.empty_cache()

    # ------------------------------------------------------------------ train
    if "train" in stages:
        teacher = C.load_models(rev, draft=False)[0]
        pools = (data["math_train"], data["short_train"])
        for seed in C.SEEDS:
            tp = None
            for method in ("off_policy", "on_policy"):
                tag = f"{method}_s{seed}"
                if os.path.exists(f"{out}/train/train_{tag}.json"):
                    continue
                log(f"== train {tag}")
                if method == "off_policy":
                    log("   preparing frozen teacher-response collection")
                    tp = D.build_teacher_pool(teacher, tok, pools, seed, log)
                    C.save_json(dict(cost=tp[1], pool=tp[0]), f"{out}/train/teacher_pool_s{seed}.json")
                student = C.fresh_draft(rev)
                summary, _ = D.train_run(method, seed, student, teacher, tok, pools[0], pools[1], f"{out}/train", log, teacher_pool=tp, rev=rev)
                log(f"   done {tag}: updates={summary['n_updates']} skipped={summary['skipped_overflow_updates']} time={summary['train_seconds']:.0f}s")
                del student; torch.cuda.empty_cache()
        del teacher; torch.cuda.empty_cache()

    names = ["original"] + [f"{m}_s{s}" for m in ("off_policy", "on_policy") for s in C.SEEDS]

    def load_drafts(which):
        ds = {}
        for n in which:
            m = C.fresh_draft(rev)
            if n != "original":
                D.merge_adapter(m, torch.load(f"{out}/train/adapter_{n}.pt"))
            ds[n] = m
        return ds

    # ------------------------------------------------------------------ eval
    if "eval" in stages and not os.path.exists(f"{out}/eval/done.json"):
        os.makedirs(f"{out}/eval", exist_ok=True)
        teacher = C.load_models(rev, draft=False)[0]
        drafts = load_drafts(names)
        bank_path = os.path.join(repo, "data", "prefix_banks", "prefix_banks_locked.jsonl.gz")
        import gzip
        course = [json.loads(l) for l in gzip.open(bank_path, "rt")]
        if smoke:
            ok = {p["id"] for p in test_prompts}; course = [r for r in course if r["prompt_id"] in ok] or course
        for r in course:
            r["producer"] = r["bank"]
        banks = {"teacher": [r for r in course if r["bank"] == "teacher"], "original_draft": [r for r in course if r["bank"] == "original_draft"]}
        log("== eval: exact-speculative bank (original draft, gamma=4)")
        t0 = time.time(); sseqs, sstats = E.generate_spec_bank_sequences(teacher, drafts["original"], tok, test_prompts, 4, 192)
        banks["exact_spec_original_gamma4"] = E.bank_records(test_prompts, sseqs, "exact_spec_original_gamma4", 6304, "original_draft+target(spec g=4)")
        C.save_json(dict(seconds=time.time() - t0, stats=sstats), f"{out}/eval/spec_bank_generation.json")
        for n in names[1:]:
            log(f"== eval: own-policy bank of {n}")
            seqs, ms = E.generate_bank_sequences(drafts[n], tok, test_prompts, 192, 6304 + 31, 8)
            banks[f"own_{n}"] = E.bank_records(test_prompts, seqs, f"own_{n}", 6304 + 31, n)
        with open(f"{out}/eval/banks.jsonl", "w") as f:
            for b, recs in banks.items():
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        rows = []
        for b, recs in banks.items():
            log(f"== eval: metrics on bank {b} ({len(recs)} prefixes)")
            rows += E.bank_metrics(teacher, drafts, tok, recs, log)
        with open(f"{out}/eval/bank_metrics.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        log("== eval: target-vs-speculative consistency samples")
        n_rep = 1 if smoke else 2
        cons = []
        for rep in range(n_rep):
            tseqs, _ = E.generate_bank_sequences(teacher, tok, test_prompts, 192, 9000 + rep * 100, 8)
            sq, _ = E.generate_spec_bank_sequences(teacher, drafts["original"], tok, test_prompts, 4, 192, seed0=9500 + rep * 100)
            for kind, seqs in (("target", tseqs), ("speculative", sq)):
                for r in E.sequence_stats_under_target(teacher, tok, test_prompts, seqs):
                    r.update(kind=kind, rep=rep); cons.append(r)
        with open(f"{out}/eval/consistency_samples.jsonl", "w") as f:
            for r in cons:
                f.write(json.dumps(r) + "\n")
        log("== eval: standalone accuracy")
        acc = []
        for sample in (False, True):
            acc += E.accuracy_eval(teacher, tok, test_prompts, sample, name="target_1.5B")
            for n, m in drafts.items():
                acc += E.accuracy_eval(m, tok, test_prompts, sample, name=n)
        with open(f"{out}/eval/accuracy.jsonl", "w") as f:
            for r in acc:
                f.write(json.dumps(r) + "\n")
        C.save_json(dict(done=True), f"{out}/eval/done.json")
        del teacher, drafts; torch.cuda.empty_cache()

    # ------------------------------------------------------------------ bench
    if "bench" in stages and not os.path.exists(f"{out}/bench/done.json"):
        os.makedirs(f"{out}/bench", exist_ok=True)
        target = C.load_models(rev, draft=False)[0]

        class LazyDrafts:                       # only ONE draft resident at a time, so peak-memory numbers are comparable across drafts
            def __init__(self):
                self.cur, self.m = None, None

            def __getitem__(self, n):
                if n != self.cur:
                    self.m = None; torch.cuda.empty_cache()
                    self.m = load_drafts([n])[n]; self.cur = n
                return self.m
        drafts = LazyDrafts()
        log("== bench: warm setup")
        ws = E.warm_setup(target, drafts["original"], tok, test_prompts, eos)
        C.save_json(ws, f"{out}/bench/warm_setup.json")
        log("== bench: isolated decode costs")
        iso = {n: E.isolated_costs(target, drafts[n], tok, data["math_test"][0]["prompt"], lengths=(64, 256) if smoke else (64, 256, 512, 1024)) for n in ("original",)}
        C.save_json(iso, f"{out}/bench/isolated_costs.json")
        reps = [0] if smoke else [0, 1]
        f = open(f"{out}/bench/spec_benchmark.jsonl", "w")
        for rep in reps:
            order = names[(2 * rep) % len(names):] + names[:(2 * rep) % len(names)]          # rotate draft order between repetitions
            gam = [2, 4] if rep % 2 == 0 else [4, 2]
            for g in gam:
                for n in order:
                    log(f"== bench: rep {rep} gamma {g} draft {n}")
                    for r in E.bench_block(target, drafts[n], tok, test_prompts, g, rep, n, cap=64, spec_first_parity=g, log=log):
                        f.write(json.dumps(r) + "\n")
                    f.flush()
        diag = open(f"{out}/bench/fixed64_noeos.jsonl", "w")
        math24 = data["math_test"][:(3 if smoke else 24)]
        for g in (2, 4):
            for n in names:
                for r in E.bench_block(target, drafts[n], tok, math24, g, 0, n, cap=64, stop_on_eos=False, spec_first_parity=g):
                    diag.write(json.dumps(r) + "\n")
        diag.close(); f.close()
        log("== bench: unmerged adapter wrapper timing")
        unm = []
        for n in names[1:2] + names[3:4]:
            m = C.fresh_draft(rev); D.load_adapter_into(m, torch.load(f"{out}/train/adapter_{n}.pt"))
            for variant, dm in (("merged", drafts[n]), ("unmerged_wrapper", m)):
                for r in E.bench_block(target, dm, tok, test_prompts[:(3 if smoke else 24)], 4, 0, f"{n}:{variant}", cap=64):
                    unm.append(r)
            del m
        C.save_json(unm, f"{out}/bench/unmerged_vs_merged.json")
        C.save_json(dict(done=True), f"{out}/bench/done.json")
    log("finished")


if __name__ == "__main__":
    main()
