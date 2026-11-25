# Rule 32: is the time from the W_E Fourier cut to the grok constant across cut times? (fresh seeds 3-5)

PRIMARY: T(we_four) < 600 steps at all three starts (0.25, 0.5, 0.8 of the grok) in >= 4 of 6 -> 5/6 -> **PASS**
Secondary: restart T shrinks strictly from 0.25 to 0.5 to 0.8 in 6/6.

| base | we_four 0.25 | we_four 0.5 | we_four 0.8 | restart 0.25 | restart 0.5 | restart 0.8 | all < 600? | restart shrinks? |
|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 420 | 430 | 290 | 21150 | 12750 | 4950 | yes | yes |
| zp113_f03_tf_s4 | 320 | 250 | 310 | 8010 | 4970 | 2190 | yes | yes |
| zp113_f03_tf_s5 | 470 | 360 | 610 | 20970 | 12750 | 5330 | no | yes |
| zp113_f03_wd3_s3 | 190 | 170 | 130 | 6270 | 3860 | 1600 | yes | yes |
| zp113_f03_wd3_s4 | 160 | 140 | 160 | 2740 | 1880 | 650 | yes | yes |
| zp113_f03_wd3_s5 | 210 | 180 | 130 | 11900 | 6780 | 2880 | yes | yes |
