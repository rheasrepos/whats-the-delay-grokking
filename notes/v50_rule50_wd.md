# Rule 50: per-matrix weight decay (DESCRIPTIVE; src/v50_summary.py)

| seed | condition | t_mem | clean grok | final train acc | final clean acc | erank W_L (last) | norm W_L (last) |
|---|---|---|---|---|---|---|---|
| 0 | wdall | 500 | 21900 | 1.000 | 0.999 | 14.0 | 23.4 |
| 0 | wdUO | 6000 | never | 0.992 | 0.000 | 61.1 | 0.7 |
| 0 | wdxUO | 500 | never | 1.000 | 0.003 | 55.6 | 2603.3 |
| 1 | wdall | 500 | 16000 | 1.000 | 1.000 | 8.6 | 27.1 |
| 1 | wdUO | 2500 | never | 0.994 | 0.000 | 54.5 | 0.7 |
| 1 | wdxUO | 400 | never | 1.000 | 0.007 | 56.4 | 2443.1 |
| 2 | wdall | 400 | 20700 | 1.000 | 0.999 | 12.8 | 19.9 |
| 2 | wdUO | 1200 | never | 0.995 | 0.000 | 54.7 | 0.9 |
| 2 | wdxUO | 400 | never | 1.000 | 0.002 | 58.0 | 2369.5 |
