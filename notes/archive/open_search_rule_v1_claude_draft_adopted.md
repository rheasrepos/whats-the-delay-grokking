# DRAFT by Claude for Rhea to edit. NOT the rule until Rhea saves her version as notes/open_search_rule.md
# (the hold-out scripts only unlock for that exact file name).

Hold-out check of the open-search spike pattern. Written after reading the EXPLORE runs only
(notes/open_search_explore.md, notes/open_search_spikes_explore_postmem.md); the held-out runs (weight decay 0.3
and 3, seeds 0-2) have not been looked at for any open-search measure.

Measure: the time of each measure's largest spike after 1.5 x t_mem, as a fraction of the clean grok step
(src/open_search_spikes.py with POST_MEM=1; the spike definition is in its docstring and is not changed).
"Near the grok" = 0.9 to 1.1.

Pattern from the explore runs (6 of 6 there): the Fourier concentration of the token embedding (four/w_e) and of the
unembedding (four/w_u), and the effective rank of W_U (erank/w_u), have their largest post-memorization spike near
the grok, while the overall size of W_U (fro/w_u) does not (0 of 6 there).

Pass marks on the 6 held-out runs:
  H1  four/w_e   largest spike near the grok in at least 5 of 6
  H2  four/w_u   largest spike near the grok in at least 5 of 6
  H3  erank/w_u  largest spike near the grok in at least 5 of 6
  H4  fro/w_u    largest spike near the grok in at most 1 of 6   (the contrast: weight size does not line up)
Reading: H1-H4 all pass -> "the grok-aligned changes are in Fourier structure and in W_U's rank, not in weight size"
holds at two other weight decays. Any of H1-H3 fails -> report which, and that the pattern is specific to wd 1.
H4 fails -> the alignment is not specific to Fourier structure and rank.
Known limits: with weight decay 3 the grok comes early, so checkpoints near it are coarser; spikes within one or two
checkpoints of each other cannot be ordered. No other measure, window or threshold is added after seeing the
held-out output.

Commands, after saving this as notes/open_search_rule.md:
  HOLDOUT=1 POST_MEM=1 python src/open_search_spikes.py
  HOLDOUT=1 python src/open_search_summary.py
