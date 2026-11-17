# Transition windows (src/transition_fig.py) -- EXPLORATORY, outside rules 1-17

t_q = step / clean t_gen after which the measure's progress stays >= q (to the reference checkpoint). Median (range) over 12 runs.

| measure | start (10%) | halfway (50%) | finish (90%) | start earlier than accuracy's start in |
|---|---|---|---|---|
| overlap of top-2K directions with circuit | 0.39 (0.28-0.63) | 0.78 (0.58-0.90) | 0.96 (0.78-2.19) | 12/12 |
| rest share (non-circuit signal) | 0.58 (0.37-0.90) | 0.88 (0.66-0.98) | 1.00 (0.97-2.33) | 12/12 |
| circuit share of W_L norm | 0.44 (0.33-0.57) | 0.91 (0.81-0.98) | 1.04 (0.96-2.92) | 12/12 |
| clean test accuracy | 0.91 (0.85-0.94) | 0.97 (0.95-0.98) | 0.98 (0.98-1.00) | 0/12 |
| effective rank of W_L | 0.33 (0.28-0.54) | 0.98 (0.95-1.00) | 1.06 (1.03-1.15) | 12/12 |
