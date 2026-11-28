# B3 prediction (write BEFORE running the intervention stage)

Intervention: **training curriculum** on the sliding-window (W=64) model at K=16 (details in `b3_spec.json`).
Updates 1-1500 use near-only examples; the fraction of mixed examples then ramps linearly to 100% by update 3000;
updates 3001-4500 are 100% mixed. Model, parameters, optimizer and the 4,500-update budget are identical to the
baseline `window_K16_mixed`. Seeds 6304, 6305, 6306. Final-test sets unchanged.

Your prediction should be written in your own words, on the single `PREDICTION:` line below, and should say:
  * what you expect for the K=16 near, far and mixed test accuracy of the curriculum model, compared with the
    baseline `window_K16_mixed` and with the near-only reference `window_K16_near` (give directions and rough sizes),
  * which results from B1 you base that on (so the intervention is "motivated by the observed results"),
  * what outcome would show your prediction is wrong.

The `b3` stage refuses to run while the line still says TODO.

PREDICTION: This will give far better performance as compared to the baseline.
