# Rule 44 (v44): the rule-22 recipe, unchanged, at widths 256 and 512 (p = 113, wd 1, seeds 6-8)

## Verdict: **PASS** (all 8 width x trigger x control cells need >= 2/3)

- width 256, trigger tmem, recipe sooner than rand0: 3/3 -> yes
- width 256, trigger tmem, recipe sooner than restart: 3/3 -> yes
- width 256, trigger four, recipe sooner than rand0: 3/3 -> yes
- width 256, trigger four, recipe sooner than restart: 3/3 -> yes
- width 512, trigger tmem, recipe sooner than rand0: 3/3 -> yes
- width 512, trigger tmem, recipe sooner than restart: 2/3 -> yes
- width 512, trigger four, recipe sooner than rand0: 3/3 -> yes
- width 512, trigger four, recipe sooner than restart: 3/3 -> yes

A cut placed after the base run's own grok (cut / base grok > 1) is shown as is: the recipe was not re-tuned for width.

| width | base | t_mem | base grok (clean) | trigger | cut step | cut / base grok | T recipe | T rand0 | T restart | recipe / restart |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | zp113_f03_tf_d256_s6 | 300 | 9400 | tmem | 5400 | 0.57 | 280 | 1190 | 4030 | 0.07 |
| 256 | zp113_f03_tf_d256_s7 | 300 | 8000 | tmem | 5400 | 0.68 | 240 | 710 | 2490 | 0.10 |
| 256 | zp113_f03_tf_d256_s8 | 300 | 9800 | tmem | 5400 | 0.55 | 280 | 1180 | 4380 | 0.06 |
| 256 | zp113_f03_tf_d256_s6 | 300 | 9400 | four | 5600 | 0.60 | 270 | 1070 | 3850 | 0.07 |
| 256 | zp113_f03_tf_d256_s7 | 300 | 8000 | four | 4700 | 0.59 | 240 | 1010 | 3240 | 0.07 |
| 256 | zp113_f03_tf_d256_s8 | 300 | 9800 | four | 5600 | 0.57 | 270 | 1070 | 4130 | 0.07 |
| 512 | zp113_f03_tf_d512_s6 | 300 | 7500 | tmem | 5400 | 0.72 | 170 | 450 | 2300 | 0.07 |
| 512 | zp113_f03_tf_d512_s7 | 300 | 4600 | tmem | 5400 | 1.17 | 40 | 50 | 0 | - |
| 512 | zp113_f03_tf_d512_s8 | 300 | 7100 | tmem | 5400 | 0.76 | 160 | 620 | 1740 | 0.09 |
| 512 | zp113_f03_tf_d512_s6 | 300 | 7500 | four | 5500 | 0.73 | 170 | 420 | 1810 | 0.09 |
| 512 | zp113_f03_tf_d512_s7 | 300 | 4600 | four | 3400 | 0.74 | 120 | 270 | 1160 | 0.10 |
| 512 | zp113_f03_tf_d512_s8 | 300 | 7100 | four | 5100 | 0.72 | 170 | 800 | 1960 | 0.09 |
