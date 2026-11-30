# ATML PA4 (Fall 2026): Compression, Attention/KV memory, Speculative decoding

Code, saved results and report-table generators for PA4 (EE-5102 / CS-6304). All runs used a single Tesla T4
(Kaggle script kernels; Task 2 B3 on a Colab T4).

| Task | Contents | Code | Saved results |
|---|---|---|---|
| 1 | Pruning (P1 magnitude, P2 Wanda, P3 sensitivity-allocated) and quantization (Q1 RTN, Q2 AWQ-style, Q3 mixed precision) of `Qwen/Qwen2.5-1.5B` | [`task1/`](task1/README.md) | [`results/task1/`](results/task1) |
| 2 | Exact attention operators, MQAR associative recall, KV-cache compression of `Qwen/Qwen2.5-1.5B-Instruct` | [`task2/`](task2/README.md) | [`results/task2/`](results/task2) |
| 3 | Exact speculative sampling, LoRA draft distillation (off-policy vs on-policy), speculative benchmark | [`task3/`](task3/README.md) | [`results/task3/`](results/task3) |

Notebooks [`task1.ipynb`](task1.ipynb), [`task2.ipynb`](task2.ipynb), [`task3.ipynb`](task3.ipynb) show the saved tables and
figures per research question. Each `results/taskN/report/` folder holds the tables (`.md`, `.csv`) and figures, generated from the saved results by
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
