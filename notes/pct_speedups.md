# Percent speedups (POST HOC, presentation units; scripts/pct_speedups.py)

Definitions: notes/pipeline.md, Dec 10. Re-expressed from the notes tables named in each section.

## W_E edit and controls vs restart (notes/v47_rule47a_rand.md)

| start | own Fourier: % saved | own: fold faster | wrong Fourier: % saved | random subspace: % saved |
|---|---|---|---|---|
| 0.25 | 94 to 98 (median 97) | 17.1x to 56.7x (median 38.8x) | 92 to 98 (median 96) | 34 to 85 (median 58) |
| 0.5 | 93 to 97 (median 96) | 13.4x to 37.7x (median 26.2x) | 87 to 96 (median 93) | 29 to 87 (median 74) |
| 0.8 | 75 to 95 (median 90) | 4.1x to 22.2x (median 10.5x) | 70 to 93 (median 87) | 74 to 90 (median 79) |

All 18 cells, own Fourier: 75 to 98 (median 96) percent of the restart's time saved.

## Cut-then-train vs restart (notes/cut_train.md)

| start | cut | n | % of the restart's remaining time saved | slower in |
|---|---|---|---|---|
| 0.5 | wu_val | 6 | 0 to 58 (median 18) | 0/6 |
| 0.5 | wout_val | 6 | -3 to 58 (median 22) | 2/6 |
| 0.5 | wu_2K | 6 | 7 to 58 (median 24) | 0/6 |
| 0.8 | wu_val | 6 | 17 to 57 (median 42) | 0/6 |
| 0.8 | wout_val | 6 | 10 to 57 (median 32) | 0/6 |
| 0.8 | wu_2K | 6 | 41 to 75 (median 53) | 0/6 |

## Hold and zero vs restart: percent longer (v57_rule57E, v57z_rule57F, v57z8_zero80)

| condition | percent longer than the restart | never reached |
|---|---|---|
| key part held from 0.25 | 1 to 48 (median 33) | 1/6 |
| random part held from 0.25 (shared draw) | 1 to 5 (median 3) | 0/6 |
| key part zeroed from 0.25 | -21 to 35 (median 4) | 0/6 |
| random part zeroed from 0.25 (shared draw) | -41 to -7 (median -28) | 0/6 |
| key part zeroed from 0.8 | 59 to 221 (median 111) | 0/6 |
| random part zeroed from 0.8, draw r0 | -27 to 28 (median -8) | 0/6 |
| random part zeroed from 0.8, draw r1 | -27 to 21 (median -9) | 0/6 |
| random part zeroed from 0.8, draw r2 | -24 to 12 (median -9) | 0/6 |

