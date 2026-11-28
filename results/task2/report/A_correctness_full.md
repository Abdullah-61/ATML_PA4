dtype    L         method                                                      status   fwd_rel_l2  fwd_max_abs    dq_rel_l2   dq_max_abs    dk_rel_l2  dk_max_abs    dv_rel_l2   dv_max_abs
 fp16  256          dense                                                          ok 5.003663e-04 1.717567e-03 8.734220e-04 2.287149e-03 8.739541e-04    0.002719 5.433243e-04 2.745867e-03
 fp16  256      tiled_128                                                          ok 4.384498e-04 1.840830e-03 6.503420e-04 1.544952e-03 6.751794e-04    0.002599 5.260383e-04 2.623796e-03
 fp16  256   sdpa_default                                                          ok 2.425199e-04 9.119511e-04 4.506086e-04 2.016068e-03 4.399723e-04    0.001810 3.584276e-04 2.156973e-03
 fp16  256     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16  256 sdpa_efficient                                                          ok 2.425199e-04 9.119511e-04 4.506086e-04 2.016068e-03 4.399723e-04    0.001810 3.584276e-04 2.156973e-03
 fp16  256      sdpa_math                                                          ok 2.005058e-04 9.119511e-04 2.872709e-04 9.543896e-04 2.885485e-04    0.000918 2.965648e-04 1.423120e-03
 fp16  256     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16  512          dense                                                          ok 5.240467e-04 1.825094e-03 9.814006e-04 3.713846e-03 9.708506e-04    0.002864 5.696544e-04 2.512455e-03
 fp16  512      tiled_128                                                          ok 4.598335e-04 1.277685e-03 6.638870e-04 1.787663e-03 6.946081e-04    0.002899 5.661981e-04 2.606869e-03
 fp16  512   sdpa_default                                                          ok 2.453330e-04 9.517670e-04 4.287354e-04 1.537800e-03 4.277986e-04    0.001464 3.574176e-04 1.877546e-03
 fp16  512     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16  512 sdpa_efficient                                                          ok 2.453330e-04 9.517670e-04 4.287354e-04 1.537800e-03 4.277986e-04    0.001464 3.574176e-04 1.877546e-03
 fp16  512      sdpa_math                                                          ok 2.003655e-04 9.517670e-04 2.944102e-04 1.537800e-03 2.921069e-04    0.001140 2.961843e-04 1.995325e-03
 fp16  512     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 1024          dense                                                          ok 5.438625e-04 1.581669e-03 1.071092e-03 2.905011e-03 1.065813e-03    0.003300 5.839797e-04 2.392769e-03
 fp16 1024      tiled_128                                                          ok 4.700044e-04 1.530647e-03 7.008719e-04 1.478910e-03 7.298591e-04    0.002475 5.871975e-04 2.392769e-03
 fp16 1024   sdpa_default                                                          ok 2.473952e-04 1.084805e-03 4.288837e-04 1.288139e-03 4.226435e-04    0.001782 3.508119e-04 2.084255e-03
 fp16 1024     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 1024 sdpa_efficient                                                          ok 2.473952e-04 1.084805e-03 4.288802e-04 1.288139e-03 4.226435e-04    0.001782 3.508119e-04 2.084255e-03
 fp16 1024      sdpa_math                                                          ok 2.002247e-04 8.683205e-04 2.924542e-04 7.641315e-04 2.922196e-04    0.000778 2.915175e-04 1.821995e-03
 fp16 1024     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 2048          dense                                                          ok 5.641957e-04 1.676798e-03 1.366712e-03 2.495766e-03 1.330056e-03    0.002875 6.048326e-04 2.828121e-03
 fp16 2048      tiled_128                                                          ok 4.812721e-04 1.625299e-03 7.396213e-04 1.337886e-03 7.658220e-04    0.001855 6.210182e-04 3.123283e-03
 fp16 2048   sdpa_default                                                          ok 2.518865e-04 9.043217e-04 4.345090e-04 1.307964e-03 4.295624e-04    0.001444 3.560990e-04 2.641678e-03
 fp16 2048     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 2048 sdpa_efficient                                                          ok 2.518865e-04 9.043217e-04 4.345104e-04 1.307964e-03 4.295624e-04    0.001444 3.560990e-04 2.641678e-03
 fp16 2048      sdpa_math                                                          ok 2.015079e-04 9.043217e-04 2.941918e-04 1.099348e-03 2.940081e-04    0.001000 2.940921e-04 2.255917e-03
 fp16 2048     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 4096          dense                                                          ok 5.760072e-04 2.915978e-03 2.516625e-03 4.577933e-03 2.365226e-03    0.003384 6.231986e-04 3.068447e-03
 fp16 4096      tiled_128                                                          ok 4.895605e-04 1.939416e-03 7.913453e-04 1.972497e-03 8.142038e-04    0.002632 6.636886e-04 2.821803e-03
 fp16 4096   sdpa_default                                                          ok 2.559093e-04 9.236336e-04 4.311758e-04 1.771450e-03 4.274836e-04    0.001855 3.572592e-04 2.035618e-03
 fp16 4096     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 4096 sdpa_efficient                                                          ok 2.559093e-04 9.236336e-04 4.311745e-04 1.771450e-03 4.274836e-04    0.001855 3.572592e-04 2.035618e-03
 fp16 4096      sdpa_math                                                          ok 2.023248e-04 9.236336e-04 2.927806e-04 7.756352e-04 2.938204e-04    0.000839 2.943827e-04 1.623154e-03
 fp16 4096     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192          dense                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192      tiled_128                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192   sdpa_default                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192 sdpa_efficient                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192      sdpa_math                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp16 8192     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32  256          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00    0.000000 0.000000e+00 0.000000e+00
 fp32  256      tiled_128                                                          ok 1.848351e-07 5.364418e-07 3.359542e-07 7.152557e-07 4.311535e-07    0.000002 3.028426e-07 2.622604e-06
 fp32  256   sdpa_default                                                          ok 2.090155e-07 6.556511e-07 3.182753e-07 8.344650e-07 4.247752e-07    0.000002 3.956685e-07 2.861023e-06
 fp32  256     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32  256 sdpa_efficient                                                          ok 2.090155e-07 6.556511e-07 3.182753e-07 8.344650e-07 4.247752e-07    0.000002 3.956685e-07 2.861023e-06
 fp32  256      sdpa_math                                                          ok 1.682487e-07 4.768372e-07 3.016748e-07 7.152557e-07 5.258762e-07    0.000003 2.060974e-07 9.536743e-07
 fp32  256     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32  512          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00    0.000000 0.000000e+00 0.000000e+00
 fp32  512      tiled_128                                                          ok 2.277757e-07 6.556511e-07 3.737699e-07 8.344650e-07 5.802093e-07    0.000003 4.789269e-07 3.576279e-06
 fp32  512   sdpa_default                                                          ok 2.688583e-07 7.748604e-07 3.712481e-07 9.536743e-07 5.637486e-07    0.000003 5.441226e-07 4.529953e-06
 fp32  512     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32  512 sdpa_efficient                                                          ok 2.688583e-07 7.748604e-07 3.713614e-07 9.536743e-07 5.637486e-07    0.000003 5.441226e-07 4.529953e-06
 fp32  512      sdpa_math                                                          ok 1.824529e-07 4.768372e-07 3.553514e-07 1.430511e-06 7.338853e-07    0.000004 2.319785e-07 9.536743e-07
 fp32  512     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 1024          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00    0.000000 0.000000e+00 0.000000e+00
 fp32 1024      tiled_128                                                          ok 2.824190e-07 5.662441e-07 4.435755e-07 7.152557e-07 7.869448e-07    0.000005 7.232892e-07 5.960464e-06
 fp32 1024   sdpa_default                                                          ok 3.491219e-07 5.662441e-07 4.757727e-07 1.680821e-06 7.772553e-07    0.000006 7.715722e-07 6.198883e-06
 fp32 1024     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 1024 sdpa_efficient                                                          ok 3.491219e-07 5.662441e-07 4.755436e-07 1.680821e-06 7.772553e-07    0.000006 7.715722e-07 6.198883e-06
 fp32 1024      sdpa_math                                                          ok 2.039507e-07 4.768372e-07 4.539025e-07 1.281500e-06 1.019108e-06    0.000005 2.642816e-07 1.192093e-06
 fp32 1024     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 2048          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00    0.000000 0.000000e+00 0.000000e+00
 fp32 2048      tiled_128                                                          ok 3.576077e-07 7.152557e-07 5.175604e-07 1.430511e-06 1.096068e-06    0.000007 1.026847e-06 1.192093e-05
 fp32 2048   sdpa_default                                                          ok 4.611654e-07 7.748604e-07 5.889655e-07 1.092634e-06 1.090871e-06    0.000007 1.063934e-06 1.096725e-05
 fp32 2048     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 2048 sdpa_efficient                                                          ok 4.611654e-07 7.748604e-07 5.887406e-07 1.092634e-06 1.090871e-06    0.000007 1.063934e-06 1.096725e-05
 fp32 2048      sdpa_math                                                          ok 2.240864e-07 6.556511e-07 5.712388e-07 1.251698e-06 1.476409e-06    0.000010 2.981170e-07 1.192093e-06
 fp32 2048     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 4096          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00    0.000000 0.000000e+00 0.000000e+00
 fp32 4096      tiled_128                                                          ok 4.657920e-07 7.748604e-07 6.256182e-07 8.642673e-07 1.532026e-06    0.000010 1.494099e-06 1.335144e-05
 fp32 4096   sdpa_default                                                          ok 6.214735e-07 7.897615e-07 7.489347e-07 1.102686e-06 1.533532e-06    0.000010 1.529159e-06 1.239777e-05
 fp32 4096     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 4096 sdpa_efficient                                                          ok 6.214735e-07 7.897615e-07 7.489510e-07 1.102686e-06 1.533532e-06    0.000010 1.529159e-06 1.239777e-05
 fp32 4096      sdpa_math                                                          ok 2.457772e-07 5.364418e-07 7.377959e-07 1.430511e-06 2.081323e-06    0.000010 3.403127e-07 1.668930e-06
 fp32 4096     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192          dense                                                         OOM          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192      tiled_128                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192   sdpa_default                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192 sdpa_efficient                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192      sdpa_math                                                          ok          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN
 fp32 8192     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN         NaN          NaN          NaN