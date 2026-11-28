# Task 1: Model compression of `Qwen/Qwen2.5-1.5B`

Pruning (P1 per-row magnitude, P2 per-row Wanda, P3 non-uniform sparsity from a sensitivity measure) and weight-only quantization
(Q1 RTN, Q2 AWQ-style activation-aware scaling, Q3 mixed precision from a sensitivity measure), evaluated on WikiText-2 / C4
perplexity (50,000 scored tokens each) and HellaSwag, with resource accounting, paired bootstrap intervals and qualitative cases.
Saved results: [`../results/task1/`](../results/task1) (tables and figures in `report/`).

```bash
python run_task1.py --data-dir /path/to/atml-pa4-datasets --out results   # official locked data (after setup_data.py --public)
python make_report.py --out results                                      # tables, figures, paired bootstrap
python run_task1.py --tiny --out /tmp/smoke                              # random 3-layer model, plumbing check only
```
The run is resumable (each condition is cached in `results/conditions/`). The checkpoint revision is pinned from the data
repo's lock file and recorded in `results/meta.json` with torch / transformers / device / attention backend / dataset provenance.

| file | role |
|---|---|
| `common.py` | model load/restore, eligible-projection enumeration (7 x 28 = 196, embeddings/norms/biases/head excluded, tied weights counted once), storage accounting, bit packer |
| `data.py` | loader for the course `public_locked/*.jsonl.gz` files (counts, overlap and window invariants asserted) plus a seeded fallback used only for `--fallback-public` |
| `calib.py` | one calibration pass over the 128 x 512 manifest: Wanda norms, AWQ mean-abs, sampled input rows |
| `prune.py` | P1 / P2 / 2:4 masks and score diagnostics |
| `quant.py` | shared asymmetric group-128 quantizer, Q1 RTN, Q2 scale search + fold-in |
| `alloc.py` | P3 / Q3 sensitivity probes and allocation rules |
| `evaluate.py` | perplexity (per-window NLL saved), HellaSwag (`acc`, `acc_norm`, per-example scores saved), latency / peak memory |
| `run_task1.py`, `make_report.py` | pipeline and report generator |

## Conventions (fixed across all conditions)
* Perplexity: each 512-token window is an independent sequence whose first token is context only; exactly 50,000 targets scored.
* HellaSwag: `lm-eval` v1 preprocessing, continuation `" " + ending`, `acc` on summed log-likelihood, `acc_norm` by character length;
  2,000 examples for the baseline, the three 50% pruning methods and INT4/INT3 Q1-Q3, the first 512 elsewhere.
* Pruning: per output row, `k = round(s * d_in)`, scores from the original weights; Wanda norms from the dense model's activations.
* Quantizer: asymmetric, group 128 along input columns, range extended to contain 0, round-half-even, FP16 scale + uint8 zero-point
  per group, bit-packed per matrix; evaluation uses the fake-quantized weights, `packed_bytes` is computed analytically and the
  packer is round-trip tested. Sparse storage model: one mask bit per weight + 16 bits per non-zero.
* P3 / Q3: allocation unit = one projection (196 units). Sensitivities come from the calibration split; hyper-parameters are chosen
  on the 32-sequence development manifest only and frozen to `selection/frozen.json` before test-split evaluation; all candidates,
  including unselected ones, are kept in `selection/candidates.json`. P3 matches the P1/P2 zero count exactly; Q3 matches the packed-byte
  budget of uniform INT4 / INT3 including metadata and uncompressed parameters.

## Known limitations (do not claim otherwise)
* Q2 reproduces AWQ's activation-aware per-channel scaling with an alpha grid search and algebraic fold-in; it has **no weight-clipping search**,
  measures loss on the grouped linear outputs rather than the full block output, and `o_proj` cannot be folded into `v_proj` for this
  GQA model (it stays plain RTN).
* Wanda statistics come from one pass of the dense model, not the layer-by-layer sequential pass of the original method.
* The 75%-sparsity P3 allocation reuses the sensitivities probed at 50%. Isolated probes ignore interactions between layers.
* Latency / peak memory use dense FP16 kernels for every condition: zeros and fake-quantized weights get no kernel saving and no
  2:4 sparse-tensor-core claim is made.
