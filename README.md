# ATML PA4 (Fall 2026): Compression, Attention/KV memory, Speculative decoding

Code, saved results and report-table generators for PA4 (EE-5102 / CS-6304). All runs used a single Tesla T4
(Kaggle script kernels; Task 2 B3 on a Colab T4).

| Task | Contents | Code | Saved results |
|---|---|---|---|
| 1 | Pruning (P1 magnitude, P2 Wanda, P3 sensitivity-allocated) and quantization (Q1 RTN, Q2 AWQ-style, Q3 mixed precision) of `Qwen/Qwen2.5-1.5B` | [`task1/`](task1/README.md) | [`results/task1/`](results/task1) |
| 2 | Exact attention operators, MQAR associative recall, KV-cache compression of `Qwen/Qwen2.5-1.5B-Instruct` | [`task2/`](task2/README.md) | [`results/task2/`](results/task2) |
| 3 | Exact speculative sampling, LoRA draft distillation (off-policy vs on-policy), speculative benchmark | [`task3/`](task3/README.md) | [`results/task3/`](results/task3) |

Each `results/taskN/report/` folder holds the tables (`.md`, `.csv`) and figures, generated from the saved results by
`make_report*.py`.

## Reproduction

Data: the course repository `atml-pa4-datasets` (https://github.com/AbDu11aHHH/atml-pa4-datasets). No raw data is committed.
Seed 6304; Task 2 seeds 6304-6306; Task 3 training seeds 6304/6305. Runs are resumable.

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets && pip install -r requirements.txt
cd task1 && python run_task1.py --data-dir ../atml-pa4-datasets --out results && python make_report.py --out results
cd task2 && python run_task2.py --data-dir ../atml-pa4-datasets --out results2 --stages A,B,C,codec && python make_report2.py --in results2
cd task2 && python run_task2.py --data-dir ../atml-pa4-datasets --out results2 --stages b3   # needs a written PREDICTION line in b3_prediction.md
cd task3 && python run_task3.py --data-dir ../atml-pa4-datasets --out results3 && python make_report3.py --in results3
```

Approximate T4 runtime: Task 1 1.7 h, Task 2 1.3 h, Task 3 5 h. `kaggle/build*.py` build the Kaggle kernels used (replace
`YOUR_KAGGLE_USERNAME`). Model checkpoints and LoRA adapters (`*.pt`) are not committed; large `*.jsonl` results are gzipped.

## Deviations

* Task 1: Q2 has no clipping search; Wanda statistics come from the dense model in one calibration pass.
* Task 2: window/dilated attention use dense boolean masks and linear attention the masked quadratic form, so their measured
  memory is not an efficient-kernel result; KV quantization is evaluated by dequantizing real packed tensors into an FP16 cache.
* Task 3: the course `setup_data.py --prefix-banks` fails under `transformers==4.57.1`, so `evaluate3.make_course_banks`
  re-implements it. LoRA is implemented by hand (no PEFT).
* Task 3: `generate()` inherits `repetition_penalty: 1.1` from the Qwen2.5-Instruct `generation_config.json`. An earlier run
  therefore sampled with a penalty that the speculative sampler did not use. Both `generate()` calls now pass
  `repetition_penalty=1.0` and all of Task 3 was rerun; `results/task3` contains only the rerun.

## Attribution

The MQAR generator, frozen data and KV-retrieval prompts are the course's. `task1/data.py` re-implements the
`lm-evaluation-harness` HellaSwag preprocessing (MIT). Algorithms follow the cited papers (Wanda, AWQ, OWL, FlashAttention,
Zoology, SnapKV, KIVI, Leviathan et al., DistillSpec, GKD, LoRA).
