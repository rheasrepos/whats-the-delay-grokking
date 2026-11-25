# Rule 22 (v18): no-hindsight recipe (W_E Fourier projection, K and timing read off during training), seeds 3-5

- PRIMARY trigger tmem, recipe sooner than restart: 6/6, median steps saved 3510 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger tmem, recipe sooner than rand0: 2/6, median steps saved -270 -> **FAIL** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than restart: 0/0, median steps saved nan -> **incomplete (0/6)** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than rand0: 0/0, median steps saved nan -> **incomplete (0/6)** (pass: >= 4 of 6)

A base run with no 'four' trigger (tau never reached) has no row for that trigger and counts as not passing.

| base | trigger | cut step | cut as fraction of base grok (hindsight, report only) | T recipe | T rand0 | T restart |
|---|---|---|---|---|---|---|
| zpmul113_f03_tf_s0 | tmem | 5400 | 0.24 | 13050 | 10750 | 15000 |
| zpmul113_f03_tf_s1 | tmem | 7200 | 0.37 | 7020 | 8160 | 11340 |
| zpmul113_f03_tf_s2 | tmem | 7200 | 0.26 | 11740 | 12130 | 18140 |
| zpmul113_f03_wd3_s0 | tmem | 3100 | 0.37 | 1290 | 980 | 4760 |
| zpmul113_f03_wd3_s1 | tmem | 4100 | 0.45 | 930 | 700 | 4480 |
| zpmul113_f03_wd3_s2 | tmem | 3100 | 0.42 | 1360 | 1020 | 3810 |
| zpmul113_f03_tf_s0 | four | - | - | - | - | - |
| zpmul113_f03_tf_s1 | four | - | - | - | - | - |
| zpmul113_f03_tf_s2 | four | - | - | - | - | - |
| zpmul113_f03_wd3_s0 | four | - | - | - | - | - |
| zpmul113_f03_wd3_s1 | four | - | - | - | - | - |
| zpmul113_f03_wd3_s2 | four | - | - | - | - | - |
