# Measure names used in the open-search figures and notes (built Dec 7 by copying script docstrings; not retyped)

The y-axis labels of figures/open_search_spikes_*.png and the measure columns of notes/open_search_*.md are the code
names defined below. Source: the module docstrings of the scripts that compute them, copied verbatim.

## From src/open_search.py

```
EXPLORATORY open search (Nov 17, outside rules 1-18): many per-matrix and per-circuit measures at every saved
checkpoint of the 12 base runs. Nothing here is a test; it generates candidate patterns to be written down as a rule
and then checked on held-out runs (see src/open_search_summary.py).

    python src/open_search.py                    # all 12 base runs -> runs/<r>/open_search.npz
    RUN_GLOBS="runs/zp113_f03_tf_s0" python src/open_search.py

Reads saved checkpoints only (no training). Per checkpoint:
  For each matrix  w_e (token rows), pos, attn_q, attn_k, attn_v, attn_o, w_in, w_out, w_u, w_l (= W_U W_out,
  centered over outputs as in spectra.py):
      fro/<m>     Frobenius norm
      erank/<m>   effective rank, exp(entropy of s / sum s)  (Roy & Vetterli 2007)
      s1/<m>      top singular value
      srank/<m>   stable rank ||W||_F^2 / s1^2
  Fourier structure, computed from the CURRENT checkpoint only (no hindsight):
      four/w_e    share of the token embedding's non-constant energy in its 5 strongest frequencies
      four/w_u    same for the unembedding rows
      four/neur   share of the MLP neurons' non-constant 2-D Fourier energy over (a, b) in the 10 strongest modes
  HINDSIGHT (uses the end-of-training key set from notes/key_check.md; flagged with the hs/ prefix):
      hs/neur_key share of the neurons' non-constant 2-D Fourier energy in the key modes
  Behaviour:
      attn_ab     mean attention from '=' to the a and b positions (all heads, all p^2 inputs)
      dead        share of MLP neurons that are zero on every input
  Copied from saved files: clean test accuracy (laser.npz base_acc/tc), train accuracy (base_acc/tr), train and test
  loss (metrics.npz, all test pairs).
```

## From src/open_search_extra.py

```
EXPLORATORY add-on to src/open_search.py (Nov 17, Rhea's request): training-objective markers at every saved
checkpoint of the 12 base runs. Recomputed from the saved weights; nothing is trained.

    python src/open_search_extra.py          # -> runs/<r>/open_search_extra.npz

Per checkpoint:
  grad/norm     norm of the gradient of the full-batch training loss (cross-entropy on the run's own training pairs,
                float32, as in training) over all trainable parameters: how hard the loss is pushing at that moment.
                AdamW's update also depends on its moment estimates, which were not saved, so this is the raw gradient.
  bias/b_in     norm of the MLP input bias          bias/b_out   norm of the MLP output bias
  wd/sqnorm     sum of squared trainable parameters, the quantity weight decay shrinks (the decay term of the
                objective is proportional to it)
```
