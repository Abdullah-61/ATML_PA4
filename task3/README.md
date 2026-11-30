# Task 3: Exact speculative decoding and draft distillation

Target / teacher `Qwen/Qwen2.5-1.5B-Instruct`, draft / student `Qwen/Qwen2.5-0.5B-Instruct`.
Saved results: [`../results/task3/`](../results/task3) (tables and figures in `report/`).

```bash
python run_task3.py --data-dir /path/to/atml-pa4-datasets --out results3 --stages setup,tests,train,eval,bench
python make_report3.py --in results3 --out results3/report
```

| file | role |
|---|---|
| `spec_decode.py` | `verify_tokens` (accept / positive-residual / bonus), batch-1 speculative sampler with explicit cache rollback and per-round CUDA-event timers (draft, target, accept, rollback, prefill), target-only sampler, 3-symbol Markov chi-square test with a wrong-residual negative control, real-model cache tests |
| `distill.py` | LoRA wrapper (r=8, alpha=16, q/k/v/o, FP32 adapters on an FP16 frozen backbone), seeded prompt schedule, teacher / student rollout sampling, forward-KL training loop (one update per >= 256 teacher-scored tokens, FP16 autocast, dynamic loss scaling, clip 1.0), adapter merge and merged-vs-unmerged logit check |
| `evaluate3.py` | prefix banks and distribution metrics (forward KL, reverse KL, TV, greedy agreement, expected acceptance), consistency samples, accuracy extractors, speculative benchmark blocks, isolated decode costs, analytical speedup and break-even helpers |
| `t3_common.py`, `run_task3.py`, `make_report3.py` | data/model loading, driver, tables and figures |

## Protocol summary
* Training: 40,000 teacher-scored response tokens per (method, seed) = 30,000 math (GSM8K train, cap 192) + 10,000 short-form (cap 32),
  temperature 1, top-p 1, seeds 6304 / 6305; category of each presentation is the one furthest behind its token quota, prompts follow a seeded
  round-robin permutation. Off-policy: a frozen teacher-response collection is generated first (batches of 8 math / 32 short prompts) and
  consumed in order; on-policy: each response is sampled from the current student (batch 1) before it is scored. Every presentation
  (source id, rollout seed, response ids, termination, scored tokens, truncation flag) is saved in `train/presentations_*.jsonl`.
* Evaluation prompts: the 120 held-out prompts (60 GSM8K test, 30 familiar and 30 shifted-template short-form).
  Banks: course teacher / original-draft banks (re-generated, see below), exact-speculative bank (this repo's sampler, original draft,
  gamma = 4), and an own-policy bank for each trained student; every draft is scored on every bank at identical prefixes.
* Benchmark: gamma in {2, 4}, 2 paired repetitions, 64-new-token cap with EOS handling, draft order rotated between repetitions,
  target-only reference timed adjacent to each speculative generation (order alternated per prompt), one draft resident at a time.
  Extras: 24-prompt fixed-64-token no-EOS diagnostic, isolated decode costs, merged vs unmerged adapter timing.

## Implementation notes and deviations
* The course `setup_data.py --prefix-banks` raises on `transformers==4.57.1` (`generator` is not a `generate()` argument). The
  teacher / original-draft banks come from `evaluate3.make_course_banks` (same prompts, same position-sampling rule and record schema,
  global-RNG seeding per batch), so they are not byte-identical to what the staff script would write.
* The chi-square test uses 100,000 fixed-seed length-3 sequences on a 3-symbol first-order Markov toy; with length 3, gamma = 3 is
  truncated to 2 proposals in the first round, so its stream coincides with gamma = 2.
* The wrapper-based LoRA is not PEFT. Unmerged-adapter timing (`bench/unmerged_vs_merged.json`) times this wrapper, not PEFT.
* Standalone accuracy uses caps of 512 (math) and 32 (extraction) tokens with greedy and temperature-1 decoding; the math extractor takes
  `\boxed{}` if present, otherwise the last number. Speculative generations are never used to rank standalone accuracy.
* The decode loop is the Hugging Face eager path with one Python-level forward per proposal, so draft and target step times on this
  T4 are close (see `report/S_isolated_decode_costs.md`); all speed numbers are specific to this implementation and GPU.

## Sampling note

`model.generate()` inherits `repetition_penalty: 1.1` from the Qwen2.5-Instruct `generation_config.json` unless it is overridden. Every `generate()` call in `distill.py` and `evaluate3.py` passes `repetition_penalty=1.0` (and, for greedy decoding, `temperature/top_p/top_k=None`) so that Hugging Face sampling matches the pure temperature-1 distribution used by the student-written speculative and target-only samplers.
