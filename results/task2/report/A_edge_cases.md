              case dtype               method  finite   fwd_rel_l2  fwd_max_abs    dq_rel_l2  masked_row_max_abs masked_row_nan
extreme_scores(x6)  fp16                dense    True 3.071765e-03     0.077803 1.252821e-02                 NaN            NaN
extreme_scores(x6)  fp16            tiled_128    True 3.064872e-03     0.077803 1.250061e-02                 NaN            NaN
extreme_scores(x6)  fp16         sdpa_default    True 1.506191e-04     0.001251 1.001749e-03                 NaN            NaN
extreme_scores(x6)  fp16            sdpa_math    True 1.493497e-04     0.001251 2.940034e-04                 NaN            NaN
    all_masked_row  fp16 dense(explicit mask)    True          NaN          NaN          NaN                 0.0            NaN
    all_masked_row  fp16      sdpa(bool mask)    True          NaN          NaN          NaN                 NaN          False
extreme_scores(x6)  fp32                dense    True 0.000000e+00     0.000000 0.000000e+00                 NaN            NaN
extreme_scores(x6)  fp32            tiled_128    True 6.795820e-08     0.000001 2.523394e-07                 NaN            NaN
extreme_scores(x6)  fp32         sdpa_default    True 4.525654e-07     0.000010 4.359141e-06                 NaN            NaN
extreme_scores(x6)  fp32            sdpa_math    True 1.043609e-06     0.000032 4.023300e-06                 NaN            NaN
    all_masked_row  fp32 dense(explicit mask)    True          NaN          NaN          NaN                 0.0            NaN
    all_masked_row  fp32      sdpa(bool mask)    True          NaN          NaN          NaN                 NaN          False