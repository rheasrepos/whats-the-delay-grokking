# Rule 57E: hold W_E's circuit subspace fixed from 0.25 of the grok (src/v57_summary.py)

Cells: T / sustained T (steps from the start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).
Key subspace = cos/sin of the frequencies the base run ends with (definition B at its last checkpoint; hindsight).

| base | nothing held (ct32 restart) | key subspace held | random subspace held |
|---|---|---|---|
| zp113_f03_tf_s3 | 21150 / 21820 (final clean acc 1.000, 22490 steps run) | 31310 / 31440 (final clean acc 1.000, 32700 steps run) | 22290 / 22830 (final clean acc 1.000, 23620 steps run) |
| zp113_f03_tf_s4 | 8010 / 8010 (final clean acc 1.000, 9160 steps run) | 9290 / 9290 (final clean acc 1.000, 10450 steps run) | 8100 / 8100 (final clean acc 1.000, 9240 steps run) |
| zp113_f03_tf_s5 | 20970 / 21480 (final clean acc 1.000, 22540 steps run) | never / never (final clean acc 0.073, 32700 steps run) | 21470 / 21860 (final clean acc 0.997, 23180 steps run) |
| zp113_f03_wd3_s3 | 6270 / 6270 (final clean acc 1.000, 7340 steps run) | 8320 / 8320 (final clean acc 1.000, 9380 steps run) | 6600 / 6600 (final clean acc 1.000, 7670 steps run) |
| zp113_f03_wd3_s4 | 2740 / 2740 (final clean acc 1.000, 3810 steps run) | 2770 / 2770 (final clean acc 1.000, 3830 steps run) | 2850 / 2850 (final clean acc 1.000, 3930 steps run) |
| zp113_f03_wd3_s5 | 11900 / 11900 (final clean acc 1.000, 12950 steps run) | 17580 / 17580 (final clean acc 1.000, 18690 steps run) | 12170 / 12170 (final clean acc 1.000, 13210 steps run) |
