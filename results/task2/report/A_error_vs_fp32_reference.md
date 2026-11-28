dtype    L         method                                                      status   fwd_rel_l2  fwd_max_abs    dq_rel_l2    dk_rel_l2    dv_rel_l2
 fp16  256          dense                                                          ok 5.003663e-04 1.717567e-03 8.734220e-04 8.739541e-04 5.433243e-04
 fp16  256      tiled_128                                                          ok 4.384498e-04 1.840830e-03 6.503420e-04 6.751794e-04 5.260383e-04
 fp16  256   sdpa_default                                                          ok 2.425199e-04 9.119511e-04 4.506086e-04 4.399723e-04 3.584276e-04
 fp16  256     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16  256 sdpa_efficient                                                          ok 2.425199e-04 9.119511e-04 4.506086e-04 4.399723e-04 3.584276e-04
 fp16  256      sdpa_math                                                          ok 2.005058e-04 9.119511e-04 2.872709e-04 2.885485e-04 2.965648e-04
 fp16  256     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16  512          dense                                                          ok 5.240467e-04 1.825094e-03 9.814006e-04 9.708506e-04 5.696544e-04
 fp16  512      tiled_128                                                          ok 4.598335e-04 1.277685e-03 6.638870e-04 6.946081e-04 5.661981e-04
 fp16  512   sdpa_default                                                          ok 2.453330e-04 9.517670e-04 4.287354e-04 4.277986e-04 3.574176e-04
 fp16  512     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16  512 sdpa_efficient                                                          ok 2.453330e-04 9.517670e-04 4.287354e-04 4.277986e-04 3.574176e-04
 fp16  512      sdpa_math                                                          ok 2.003655e-04 9.517670e-04 2.944102e-04 2.921069e-04 2.961843e-04
 fp16  512     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 1024          dense                                                          ok 5.438625e-04 1.581669e-03 1.071092e-03 1.065813e-03 5.839797e-04
 fp16 1024      tiled_128                                                          ok 4.700044e-04 1.530647e-03 7.008719e-04 7.298591e-04 5.871975e-04
 fp16 1024   sdpa_default                                                          ok 2.473952e-04 1.084805e-03 4.288837e-04 4.226435e-04 3.508119e-04
 fp16 1024     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 1024 sdpa_efficient                                                          ok 2.473952e-04 1.084805e-03 4.288802e-04 4.226435e-04 3.508119e-04
 fp16 1024      sdpa_math                                                          ok 2.002247e-04 8.683205e-04 2.924542e-04 2.922196e-04 2.915175e-04
 fp16 1024     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 2048          dense                                                          ok 5.641957e-04 1.676798e-03 1.366712e-03 1.330056e-03 6.048326e-04
 fp16 2048      tiled_128                                                          ok 4.812721e-04 1.625299e-03 7.396213e-04 7.658220e-04 6.210182e-04
 fp16 2048   sdpa_default                                                          ok 2.518865e-04 9.043217e-04 4.345090e-04 4.295624e-04 3.560990e-04
 fp16 2048     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 2048 sdpa_efficient                                                          ok 2.518865e-04 9.043217e-04 4.345104e-04 4.295624e-04 3.560990e-04
 fp16 2048      sdpa_math                                                          ok 2.015079e-04 9.043217e-04 2.941918e-04 2.940081e-04 2.940921e-04
 fp16 2048     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 4096          dense                                                          ok 5.760072e-04 2.915978e-03 2.516625e-03 2.365226e-03 6.231986e-04
 fp16 4096      tiled_128                                                          ok 4.895605e-04 1.939416e-03 7.913453e-04 8.142038e-04 6.636886e-04
 fp16 4096   sdpa_default                                                          ok 2.559093e-04 9.236336e-04 4.311758e-04 4.274836e-04 3.572592e-04
 fp16 4096     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 4096 sdpa_efficient                                                          ok 2.559093e-04 9.236336e-04 4.311745e-04 4.274836e-04 3.572592e-04
 fp16 4096      sdpa_math                                                          ok 2.023248e-04 9.236336e-04 2.927806e-04 2.938204e-04 2.943827e-04
 fp16 4096     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 8192          dense                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp16 8192      tiled_128                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp16 8192   sdpa_default                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp16 8192     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp16 8192 sdpa_efficient                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp16 8192      sdpa_math                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp16 8192     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32  256          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 fp32  256      tiled_128                                                          ok 1.848351e-07 5.364418e-07 3.359542e-07 4.311535e-07 3.028426e-07
 fp32  256   sdpa_default                                                          ok 2.090155e-07 6.556511e-07 3.182753e-07 4.247752e-07 3.956685e-07
 fp32  256     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32  256 sdpa_efficient                                                          ok 2.090155e-07 6.556511e-07 3.182753e-07 4.247752e-07 3.956685e-07
 fp32  256      sdpa_math                                                          ok 1.682487e-07 4.768372e-07 3.016748e-07 5.258762e-07 2.060974e-07
 fp32  256     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32  512          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 fp32  512      tiled_128                                                          ok 2.277757e-07 6.556511e-07 3.737699e-07 5.802093e-07 4.789269e-07
 fp32  512   sdpa_default                                                          ok 2.688583e-07 7.748604e-07 3.712481e-07 5.637486e-07 5.441226e-07
 fp32  512     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32  512 sdpa_efficient                                                          ok 2.688583e-07 7.748604e-07 3.713614e-07 5.637486e-07 5.441226e-07
 fp32  512      sdpa_math                                                          ok 1.824529e-07 4.768372e-07 3.553514e-07 7.338853e-07 2.319785e-07
 fp32  512     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 1024          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 fp32 1024      tiled_128                                                          ok 2.824190e-07 5.662441e-07 4.435755e-07 7.869448e-07 7.232892e-07
 fp32 1024   sdpa_default                                                          ok 3.491219e-07 5.662441e-07 4.757727e-07 7.772553e-07 7.715722e-07
 fp32 1024     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 1024 sdpa_efficient                                                          ok 3.491219e-07 5.662441e-07 4.755436e-07 7.772553e-07 7.715722e-07
 fp32 1024      sdpa_math                                                          ok 2.039507e-07 4.768372e-07 4.539025e-07 1.019108e-06 2.642816e-07
 fp32 1024     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 2048          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 fp32 2048      tiled_128                                                          ok 3.576077e-07 7.152557e-07 5.175604e-07 1.096068e-06 1.026847e-06
 fp32 2048   sdpa_default                                                          ok 4.611654e-07 7.748604e-07 5.889655e-07 1.090871e-06 1.063934e-06
 fp32 2048     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 2048 sdpa_efficient                                                          ok 4.611654e-07 7.748604e-07 5.887406e-07 1.090871e-06 1.063934e-06
 fp32 2048      sdpa_math                                                          ok 2.240864e-07 6.556511e-07 5.712388e-07 1.476409e-06 2.981170e-07
 fp32 2048     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 4096          dense                                                          ok 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 fp32 4096      tiled_128                                                          ok 4.657920e-07 7.748604e-07 6.256182e-07 1.532026e-06 1.494099e-06
 fp32 4096   sdpa_default                                                          ok 6.214735e-07 7.897615e-07 7.489347e-07 1.533532e-06 1.529159e-06
 fp32 4096     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 4096 sdpa_efficient                                                          ok 6.214735e-07 7.897615e-07 7.489510e-07 1.533532e-06 1.529159e-06
 fp32 4096      sdpa_math                                                          ok 2.457772e-07 5.364418e-07 7.377959e-07 2.081323e-06 3.403127e-07
 fp32 4096     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 8192          dense                                                         OOM          NaN          NaN          NaN          NaN          NaN
 fp32 8192      tiled_128                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp32 8192   sdpa_default                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp32 8192     sdpa_flash unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN
 fp32 8192 sdpa_efficient                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp32 8192      sdpa_math                                                          ok          NaN          NaN          NaN          NaN          NaN
 fp32 8192     sdpa_cudnn unsupported/error: No available kernel. Aborting execution.          NaN          NaN          NaN          NaN          NaN