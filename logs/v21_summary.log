# Rule 25 (v21): repeated cuts vs the one-shot cut

Start 0.5, old 6 bases, evaluation every 100 steps. PRIMARY: repeated groks sooner than its one-shot (any amount)
in >= 4 of 6 (Rhea's prediction: yes). 'band' = sooner by more than the restart noise band.

- wu_2K_rep500 vs wu_2K: sooner 6/6, band 5/6 -> **PASS**
- we_four_rep50 vs we_four: sooner 2/6, band 0/6 -> **FAIL**

| base | wu_2K_rep500 | wu_2K (one-shot) | we_four_rep50 | we_four (one-shot) | restart | noise band | rep500 lost grok? | rep50 lost grok? | rep50 frequency sets |
|---|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 14834 | 16134 | 9334 | 9334 | 16634 | 1000 | yes | no | 27 re-projections, 1 distinct sets |
| zp113_f03_tf_s1 | 10489 | 12489 | 7589 | 7689 | 13489 | 100 | yes | no | 27 re-projections, 1 distinct sets |
| zp113_f03_tf_s2 | 15999 | 18599 | 10599 | 10699 | 19399 | 400 | yes | no | 27 re-projections, 1 distinct sets |
| zp113_f03_wd3_s0 | 5355 | 5755 | 3855 | 3855 | 6755 | 200 | yes | no | 27 re-projections, 1 distinct sets |
| zp113_f03_wd3_s1 | 2600 | 2700 | 2100 | 2100 | 3800 | 300 | no | no | 31 re-projections, 1 distinct sets |
| zp113_f03_wd3_s2 | 6944 | 7544 | 5044 | 5044 | 8844 | 200 | yes | no | 25 re-projections, 1 distinct sets |
