# Task 2: Attention operators, associative recall, KV-cache memory

Saved results: [`../results/task2/`](../results/task2) (`partA/`, `partB/`, `partC/`, tables and figures in `report/`).

```bash
python run_task2.py --data-dir /path/to/atml-pa4-datasets --out results2 --stages A,B,C,codec
python make_report2.py --in results2 --out results2/report
# B3 intervention (separate stage; see below)
python run_task2.py --data-dir ... --out results2 --stages b3
```

| file | role |
|---|---|
| `attn_ops.py` | dense causal attention, exact tiled online-softmax attention (Python loop, autograd backward), SDPA wrappers with forced backends, window / dilated masks, ELU+1 linear attention (quadratic-masked and recurrent-prefix forms) |
| `partA.py` | A1-A3: error vs a dense FP32 reference (forward and dq/dk/dv), causality perturbation test, extreme-score and all-masked-row edge cases, tile-size sweep, 10 warmed repetitions of forward and forward+backward timing, peak allocated/reserved memory, dispatched SDPA backend detected from CUDA kernel names |
| `mqar_models.py`, `partB.py` | 2-layer pre-LN decoder (d=128, 4 heads x 32, 4x MLP, learned token + sinusoidal position embeddings, 256 vocabulary) with interchangeable attention operators; fixed training protocol, dense/window/linear/dilated runs x 3 seeds, test-time window-mask control, forward-only inference sweep, theoretical pair counts and state bytes |
| `kvq.py` | real INT4/INT2 bit-packing of KV groups (64 elements, FP16 scale + FP16 offset), token-wise and channel-wise layouts, exact byte accounting that matches the handout formula |
| `partC.py` | KV-cache study on `Qwen/Qwen2.5-1.5B-Instruct`: full-cache validation, sink+recent and question-aware FP16 eviction, two INT4 layouts, INT2 hybrid, per-prompt metrics, packed encode/decode benchmark |
| `make_report2.py` | tables and figures from saved results only |

## MQAR details
Query-position classification over the 64 value ids (128-191): cross-entropy on those logits at the K query positions only. Training
streams use the staff `make_example('train', ...)` with a disjoint index range per seed; dev/test are the frozen staff files
(1,024 test sequences per K x regime). Accuracy is also saved per query with its true source-query distance.
Runs: dense K=4/8/16 (mixed), dense K=16 (near only), window W=64 K=4/8/16 (near only) and K=16 (mixed), linear K=4/8/16 (mixed),
dilated K=4/16 (mixed); each for seeds 6304, 6305, 6306.

## KV-cache details
Per prompt, the budget is the actual serialized size of the uniform INT4 channel-wise-K / token-wise-V cache of the pre-question
context. Retention is shared across heads and layers (one global token set); importance = question-suffix attention averaged over
layers, heads and suffix queries, from FP32 attention computed with the working SDPA model's rotary-positioned keys. Gold evidence
spans are used only for the evidence-retention diagnostic. Prompts encode to about 2.7k and 5.2k tokens (actual lengths are saved);
`c1_validation.json` holds the split-prefill / cache-editing checks.

## B3 (controlled intervention: training curriculum)
The intervention is a data-schedule change on the sliding-window (W=64) model at K=16: near-only examples for updates 1-1500, a linear ramp
of the mixed-example fraction from 0 to 1 over updates 1501-3000, then 100% mixed (see `b3_spec.json`). Architecture, parameters,
optimizer and the 4,500-update budget match the baseline `window_K16_mixed`; no persistent state is added. There is no hyper-parameter
search (single pre-specified schedule); dev accuracy is logged only for monitoring.
`run_task2.py --stages b3` refuses to run until `b3_prediction.md` contains a written prediction line. **No B3 result exists in
`results/task2` unless that stage was run**; `make_report2.py` adds `report/B3_vs_baselines.md` (paired bootstrap over test sequences)
and `report/B3_resources_and_protocol.json` when it has.

## Implementation notes
* Window / dilated attention use explicit dense boolean masks and linear attention uses the masked quadratic form in training; their
  measured memory therefore does not reflect an efficient sparse or recurrent kernel.
* KV-cache quantization is evaluated by dequantizing real packed tensors back into the FP16 cache (so SDPA runs unchanged);
  "packed bytes" and "allocated GPU memory" are reported separately.
* The T4 (sm75) has no FlashAttention kernel; the dispatched backends are recorded in `report/A_backend_*.md`.
