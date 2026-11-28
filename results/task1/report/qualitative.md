Fixed HellaSwag items (first four manifest positions + largest Q2->Q3 changes). Entries: summed log-likelihood per ending; * = argmax; acc_norm pick uses ll/char-length.

### item 0 (HF row 1), gold ending = 3
- baseline: -28.57, *-13.11, -17.36, -14.68 | correct=False norm_correct=True
- P1_s50: -31.08, *-25.61, -29.84, -32.55 | correct=False norm_correct=True
- P2_s50: -24.57, *-11.11, -15.11, -20.68 | correct=False norm_correct=False
- P3_s50: -24.85, *-11.98, -15.22, -19.99 | correct=False norm_correct=False
- Q1_b3: -29.93, *-15.90, -23.79, -20.92 | correct=False norm_correct=True
- Q2_b3: -28.07, *-12.46, -17.07, -20.24 | correct=False norm_correct=False
- Q3_int3budget: -23.59, *-12.12, -16.97, -19.02 | correct=False norm_correct=True

### item 1 (HF row 7), gold ending = 0
- baseline: -58.13, -40.08, *-30.76, -32.43 | correct=False norm_correct=False
- P1_s50: -71.85, -55.94, *-39.51, -48.51 | correct=False norm_correct=False
- P2_s50: -58.75, -45.38, *-33.80, -38.46 | correct=False norm_correct=False
- P3_s50: -59.76, -43.78, *-34.86, -37.68 | correct=False norm_correct=False
- Q1_b3: -66.12, -48.07, *-38.28, -42.92 | correct=False norm_correct=False
- Q2_b3: -62.38, -41.72, *-36.31, -36.96 | correct=False norm_correct=False
- Q3_int3budget: -60.34, -40.51, -34.19, *-31.02 | correct=False norm_correct=False

### item 2 (HF row 11), gold ending = 3
- baseline: -28.44, -70.53, *-21.79, -62.12 | correct=False norm_correct=False
- P1_s50: -34.68, -80.28, *-25.45, -76.21 | correct=False norm_correct=False
- P2_s50: -28.42, -69.30, *-20.83, -65.82 | correct=False norm_correct=False
- P3_s50: -29.16, -68.74, *-20.79, -65.73 | correct=False norm_correct=False
- Q1_b3: -36.16, -72.83, *-19.62, -65.02 | correct=False norm_correct=False
- Q2_b3: -31.76, -70.11, *-18.39, -63.54 | correct=False norm_correct=False
- Q3_int3budget: -28.72, -67.70, *-19.39, -55.88 | correct=False norm_correct=False

### item 3 (HF row 12), gold ending = 2
- baseline: -61.26, -42.21, *-18.39, -38.52 | correct=True norm_correct=False
- P1_s50: -94.87, -64.13, *-32.67, -55.03 | correct=True norm_correct=False
- P2_s50: -64.43, -44.90, *-17.77, -37.47 | correct=True norm_correct=False
- P3_s50: -64.93, -46.70, *-18.02, -37.29 | correct=True norm_correct=False
- Q1_b3: -74.99, -51.58, *-26.78, -39.84 | correct=True norm_correct=False
- Q2_b3: -72.39, -45.73, *-19.52, -44.50 | correct=True norm_correct=False
- Q3_int3budget: -69.08, -41.94, *-19.16, -41.35 | correct=True norm_correct=False

### item 1996 (HF row 10029), gold ending = 1
- baseline: *-87.28, -123.93, -159.95, -99.31 | correct=False norm_correct=True
- P1_s50: *-117.04, -209.22, -189.96, -145.31 | correct=False norm_correct=False
- P2_s50: *-86.10, -136.72, -171.03, -104.58 | correct=False norm_correct=False
- P3_s50: *-86.43, -135.22, -161.28, -103.09 | correct=False norm_correct=False
- Q1_b3: *-104.89, -137.62, -177.83, -115.82 | correct=False norm_correct=True
- Q2_b3: *-94.91, -131.97, -166.04, -110.35 | correct=False norm_correct=True
- Q3_int3budget: *-87.95, -132.13, -162.73, -103.02 | correct=False norm_correct=False

### item 1990 (HF row 9987), gold ending = 0
- baseline: *-70.11, -73.11, -114.17, -108.24 | correct=True norm_correct=True
- P1_s50: -135.85, *-107.13, -180.17, -165.45 | correct=False norm_correct=False
- P2_s50: -79.28, *-68.79, -113.58, -104.35 | correct=False norm_correct=False
- P3_s50: -79.66, *-70.41, -112.21, -102.14 | correct=False norm_correct=False
- Q1_b3: -83.85, *-80.19, -143.41, -121.75 | correct=False norm_correct=True
- Q2_b3: -80.74, *-77.05, -122.76, -108.54 | correct=False norm_correct=False
- Q3_int3budget: -76.33, *-75.09, -122.32, -105.66 | correct=False norm_correct=True

