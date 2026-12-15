# Hold-out rule, v2: DECISIONS BY RHEA (Q&A with Claude, Nov 17), wording by Claude. Rhea finalizes after reading the
# EXPLORE table for the new objective markers, then saves her version as notes/open_search_rule.md.
# Rhea had not read the hold-out output before these decisions (her statement); Claude had (see pipeline.md).

Question (Rhea's original idea): do the spikes in the measures line up with the grok, and do measures move together?

Measures tested (each with the same pass mark):
  Fourier concentration of the embedding (four/w_e), the unembedding (four/w_u) and the MLP neurons (four/neur);
  effective rank of W_U, W_L and W_out (erank/w_u, erank/w_l, erank/w_out); test loss on all pairs (loss/test);
  W_U's weight size (fro/w_u) as a contrast.  Rhea: all three objective markers (gradient norm,
  MLP bias norms, weight-decay term) are included, decided before seeing their values in any run.
  Clean test accuracy is a sanity check only (it lines up with the grok by construction).
Spike: largest spike after 1.5 x t_mem (src/open_search_spikes.py, POST_MEM=1; definition unchanged).
Window: PRIMARY = within 2 checkpoints (sampled iterations) of the grok checkpoint, either side. A checkpoint is not
  one iteration; near the grok they are ~350-1000 steps apart (~2-3% of the grok step). Secondary, reported but not
  pass/fail: within 0.9-1.1 and 0.8-1.2 of the grok step.
Pass mark: a measure "lines up with the grok" if its largest spike is in the primary window in at least 4 of 6
  held-out runs. The contrast (W_U size) is reported with the same count; Rhea: at most 2 of 6 = does not line up; 3 of 6 =
  inconclusive; 4 or more = it lines up too, so the alignment is not specific to Fourier structure and rank.
Moving together (RSA-style, src/open_search_rsa.py): Spearman correlation between the explore and held-out
  matrices of speed-of-change correlations, with a 10000-shuffle permutation p-value. Rhea: pass = p < 0.05.
Reading (Rhea): report which measures line up with the grok, which line up with each other, and whether the pattern
  of similarity across curves is the same in held-out runs. Description, not mechanism.
No measure, window or threshold is added after the hold-out output is read.

Commands, after saving as notes/open_search_rule.md:
  HOLDOUT=1 POST_MEM=1 python src/open_search_spikes.py
  HOLDOUT=1 python src/open_search_summary.py
  HOLDOUT=1 python src/open_search_rsa.py
