# Rule 22 (v18): no-hindsight recipe (W_E Fourier projection, K and timing read off during training), seeds 3-5

- PRIMARY trigger tmem, recipe sooner than restart: 6/6, median steps saved 4140 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger tmem, recipe sooner than rand0: 6/6, median steps saved 2470 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than restart: 6/6, median steps saved 2340 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than rand0: 6/6, median steps saved 1080 -> **PASS** (pass: >= 4 of 6)

A base run with no 'four' trigger (tau never reached) has no row for that trigger and counts as not passing.

| base | trigger | cut step | cut as fraction of base grok (hindsight, report only) | T recipe | T rand0 | T restart |
|---|---|---|---|---|---|---|
| zp113_f03_L2_tf_s0 | tmem | 1800 | 0.22 | 440 | 2410 | 6560 |
| zp113_f03_L2_tf_s1 | tmem | 1800 | 0.16 | 380 | 5680 | 9350 |
| zp113_f03_L2_tf_s2 | tmem | 1800 | 0.16 | 320 | 3290 | 8880 |
| zp113_f03_L2_wd3_s0 | tmem | 1000 | 0.43 | 160 | 400 | 1280 |
| zp113_f03_L2_wd3_s1 | tmem | 1000 | 0.37 | 150 | 5280 | 1640 |
| zp113_f03_L2_wd3_s2 | tmem | 1000 | 0.29 | 180 | 740 | 2340 |
| zp113_f03_L2_tf_s0 | four | 4600 | 0.55 | 230 | 480 | 3620 |
| zp113_f03_L2_tf_s1 | four | 5000 | 0.44 | 340 | 1420 | 6080 |
| zp113_f03_L2_tf_s2 | four | 5600 | 0.50 | 200 | 2230 | 5570 |
| zp113_f03_L2_wd3_s0 | four | 1400 | 0.61 | 120 | 9650 | 880 |
| zp113_f03_L2_wd3_s1 | four | 1400 | 0.52 | 110 | never | 1210 |
| zp113_f03_L2_wd3_s2 | four | 1900 | 0.56 | 130 | 1210 | 1420 |
