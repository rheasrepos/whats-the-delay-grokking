# Progress alignment (src/progress_fig.py) -- EXPLORATORY, outside rules 1-17

Definitions in the script's docstring. x = step / clean t_gen. All values use t_gen and the reference checkpoint (hindsight).

## Midpoint (x where each measure is halfway through its own transition; accuracy is ~1 by construction)

| run | clean acc | rest share | overlap(2K) | circuit fraction | erank(W_L) | order, earliest first |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 0.948 | 0.883 | 0.782 | 0.870 | 0.953 | overlap(2K) < circuit fraction < rest share < clean acc < erank(W_L) |
| zp113_f03_tf_s1 | 0.950 | 0.797 | 0.672 | 0.922 | 0.968 | overlap(2K) < rest share < circuit fraction < clean acc < erank(W_L) |
| zp113_f03_tf_s2 | 0.970 | 0.927 | 0.845 | 0.915 | 0.983 | overlap(2K) < circuit fraction < rest share < clean acc < erank(W_L) |
| zp113_f03_wd0.3_s0 | 0.960 | 0.815 | 0.860 | 0.893 | 0.943 | rest share < overlap(2K) < circuit fraction < erank(W_L) < clean acc |
| zp113_f03_wd0.3_s1 | 0.938 | 0.743 | 0.755 | 0.853 | 0.930 | rest share < overlap(2K) < circuit fraction < erank(W_L) < clean acc |
| zp113_f03_wd0.3_s2 | 0.955 | 0.810 | 0.660 | 0.828 | 0.960 | overlap(2K) < rest share < circuit fraction < clean acc < erank(W_L) |
| zp113_f03_wd3_s0 | 0.965 | 0.860 | 0.858 | 0.930 | 0.978 | overlap(2K) < rest share < circuit fraction < clean acc < erank(W_L) |
| zp113_f03_wd3_s1 | 0.950 | 0.650 | 0.688 | 0.970 | 0.960 | rest share < overlap(2K) < clean acc < erank(W_L) < circuit fraction |
| zp113_f03_wd3_s2 | 0.965 | 0.978 | 0.890 | 0.948 | 0.978 | overlap(2K) < circuit fraction < clean acc < rest share < erank(W_L) |
| zp97_f03_tf_s0 | 0.958 | 0.878 | 0.772 | 0.917 | 0.973 | overlap(2K) < rest share < circuit fraction < clean acc < erank(W_L) |
| zp97_f03_tf_s1 | 0.970 | 0.825 | 0.578 | 0.802 | 0.980 | overlap(2K) < circuit fraction < rest share < clean acc < erank(W_L) |
| zp97_f03_tf_s2 | 0.948 | 0.938 | 0.815 | 0.875 | 0.958 | overlap(2K) < circuit fraction < rest share < clean acc < erank(W_L) |
| **median** | 0.956 | 0.843 | 0.777 | 0.904 | 0.964 | |
| **range** | 0.94-0.97 | 0.65-0.98 | 0.58-0.89 | 0.80-0.97 | 0.93-0.98 | |

## Lead over accuracy (integral of progress minus accuracy progress, x in 0.3-1.0) and spread

| run | rest share | overlap(2K) | circuit fraction | erank(W_L) | spread of rest share / overlap / erank |
|---|---|---|---|---|---|
| zp113_f03_tf_s0 | +0.095 | +0.227 | +0.153 | +0.127 | 0.172 |
| zp113_f03_tf_s1 | +0.170 | +0.291 | +0.118 | +0.109 | 0.201 |
| zp113_f03_tf_s2 | +0.079 | +0.191 | +0.140 | +0.113 | 0.145 |
| zp113_f03_wd0.3_s0 | +0.097 | +0.161 | +0.147 | +0.154 | 0.117 |
| zp113_f03_wd0.3_s1 | +0.211 | +0.231 | +0.163 | +0.117 | 0.121 |
| zp113_f03_wd0.3_s2 | +0.161 | +0.327 | +0.205 | +0.110 | 0.243 |
| zp113_f03_wd3_s0 | +0.147 | +0.177 | +0.134 | +0.100 | 0.108 |
| zp113_f03_wd3_s1 | +0.262 | +0.263 | +0.082 | +0.075 | 0.216 |
| zp113_f03_wd3_s2 | +0.002 | +0.154 | +0.095 | +0.072 | 0.155 |
| zp97_f03_tf_s0 | +0.113 | +0.243 | +0.129 | +0.111 | 0.188 |
| zp97_f03_tf_s1 | +0.189 | +0.420 | +0.234 | +0.109 | 0.326 |
| zp97_f03_tf_s2 | +0.043 | +0.170 | +0.135 | +0.111 | 0.196 |
| **median** | +0.130 | +0.229 | +0.138 | +0.111 | 0.180 |
| **range** | +0.00 to +0.26 | +0.15 to +0.42 | +0.08 to +0.23 | +0.07 to +0.15 | 0.11-0.33 |
