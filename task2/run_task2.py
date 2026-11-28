"""PA4 Task 2 driver.  Resumable: finished runs are skipped.

  python run_task2.py --data-dir /path/to/atml-pa4-datasets --out results2 --stages A,B,C,codec
  python run_task2.py ... --stages b3        # intervention; refuses to run until b3_prediction.md holds a written prediction
  python run_task2.py ... --smoke            # tiny pipeline check (few steps, few prompts)
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partA, partB, partC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results2")
    ap.add_argument("--stages", default="A,B,C,codec")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of run names (stage B)")
    ap.add_argument("--b3-dir", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log_f = open(f"{a.out}/log.txt", "a")

    def log(*s):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    stages = a.stages.split(",")
    repo = a.data_dir if os.path.isdir(os.path.join(a.data_dir, "scripts")) else os.path.join(a.data_dir, "..")
    scripts = os.path.join(repo, "scripts")
    if a.smoke:
        partB.STEPS, partB.CKPTS, partB.TRAIN_SPAN = 60, [20, 40, 60], 60 * partB.BATCH
        partA.LENGTHS = [256, 512]
    meta = dict(seed=6304, smoke=a.smoke, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                stages=stages, repo=repo)
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)

    # ------------------------------------------------------------------ A
    if "A" in stages and not os.path.exists(f"{a.out}/partA/partA.json"):
        log("== Part A"); partA.run(f"{a.out}/partA", 6304, log)

    # ------------------------------------------------------------------ B
    if "B" in stages or "b3" in stages:
        sys.path.insert(0, scripts)
        import mqar_generator
        # invariant checks of the supplied generator (handout: verify before training)
        mqar_generator.make_example("test", 16, "far", 0)
        dev, test = partB.load_frozen(repo, "development"), partB.load_frozen(repo, "test")
        for cell in test.values():
            assert cell["tokens"].shape[0] == (1024 if not a.smoke else 1024)
        os.makedirs(f"{a.out}/partB", exist_ok=True)
        json.dump(partB.theory(256), open(f"{a.out}/partB/theory.json", "w"), indent=1)
        runs = dict(partB.RUNS)
        extra = {}
        if "b3" in stages:
            pred = open(os.path.join(a.b3_dir, "b3_prediction.md")).read()
            line = [l for l in pred.splitlines() if l.startswith("PREDICTION:")]
            if not a.smoke and (not line or "TODO" in line[0] or len(line[0]) < 40):
                sys.exit("b3: write your prediction in b3_prediction.md (a line starting 'PREDICTION:') BEFORE running the intervention")
            spec = json.load(open(os.path.join(a.b3_dir, "b3_spec.json")))
            if a.smoke and spec.get("curriculum"):
                spec["curriculum"] = dict(near_only_until=20, mixed_by=40)
            extra = {spec.get("name", "b3_intervention_K16_mixed"): ("custom", spec.get("K", 16), spec.get("regime", "mixed"), spec)}
            os.makedirs(f"{a.out}/partB", exist_ok=True)
            json.dump(dict(prediction_text=(line[0] if line else None), spec=spec), open(f"{a.out}/partB/b3_prediction_and_spec.json", "w"), indent=1)
            runs = {}
        if "B" in stages and not extra and not a.smoke:
            pass
        todo = {}
        if "B" in stages:
            todo.update({k: v + (None,) for k, v in runs.items()})
        todo.update(extra)
        if a.only:
            todo = {k: v for k, v in todo.items() if k in a.only.split(",")}
        pools = {}
        for seed in partB.SEEDS if not a.smoke else partB.SEEDS[:1]:
            for name, (kind, K, regime, spec) in sorted(todo.items(), key=lambda kv: (kv[1][1], kv[1][2], kv[0])):
                if os.path.exists(f"{a.out}/partB/run_{name}_s{seed}.json"):
                    continue
                cur = spec.get("curriculum") if spec else None
                key = (seed, K, "curriculum" if cur else regime)
                if key not in pools:
                    pools.clear()
                    if cur:
                        pools[key] = dict(near=partB.make_pool(scripts, "train", K, "near", (seed - 6304) * 200_000, partB.TRAIN_SPAN),
                                          mixed=partB.make_pool(scripts, "train", K, "mixed", (seed - 6304) * 200_000, partB.TRAIN_SPAN))
                    else:
                        pools[key] = partB.make_pool(scripts, "train", K, regime, (seed - 6304) * 200_000, partB.TRAIN_SPAN)
                log(f"== B {name} seed {seed}")
                if kind == "custom":
                    r = partB.train_run(name, "custom", K, regime, seed, pools[key], dev, test, "cuda", f"{a.out}/partB", log,
                                        spec=[tuple(x) for x in spec["spec"]], feat_dim=spec.get("feat_dim"), curriculum=cur)
                else:
                    r = partB.train_run(name, kind, K, regime, seed, pools[key], dev, test, "cuda", f"{a.out}/partB", log)
                log(f"   -> {name} s{seed}: test mixed acc @K{K} = {r['test'][f'K{K}_mixed']['acc']:.3f}  near={r['test'][f'K{K}_near']['acc']:.3f} far={r['test'][f'K{K}_far']['acc']:.3f}")
        if "B" in stages and not os.path.exists(f"{a.out}/partB/inference_sweep.json"):
            log("== B inference sweep")
            json.dump(partB.inference_sweep("cuda", (256, 1024) if a.smoke else (256, 1024, 4096, 8192)), open(f"{a.out}/partB/inference_sweep.json", "w"), indent=1)

    # ------------------------------------------------------------------ C
    if "C" in stages and not os.path.exists(f"{a.out}/partC/aligned_generations.json"):
        log("== Part C")
        partC.run(repo, f"{a.out}/partC", limit=6 if a.smoke else None, log=log)
    if "codec" in stages and not os.path.exists(f"{a.out}/partC/codec_bench.json"):
        os.makedirs(f"{a.out}/partC", exist_ok=True)
        log("== Part C5 codec bench"); partC.bench_codec(f"{a.out}/partC", log=log)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
