# DRAFT by Claude for Rhea to edit. Becomes rule 19 only when Rhea writes her version into notes/pipeline.md.
# Nothing for night 2 is coded or run until then.

19. Cut-then-train, follow-up to rule 18 (v15). Rule 18 found that for W_U at 0.8 of the grok step, the speedup is
    not a weight-norm effect and does not need the top singular directions: any 2K-dimensional subspace of the same
    norm does as well. Question: what about low rank does it? Three parts.
    Base runs, outcome, step budget, AdamW restart in every condition: rule 16 unchanged (p = 113, wd 1 and 3,
    seeds 0-2; outcome = first evaluation with clean accuracy >= 0.95; evaluations every 100 steps).
    Comparison = the restart. Noise band per (base run, start) = max - min grok step over 5 restarts
    (restart, restart_rep, restart_p1-3, as rule 18); the v14 bands are reused at 0.8 and 0.5.
    "Sooner" = grok(restart) - grok(condition) > noise band; anything else counts as not sooner.
    Random subspaces use generator seed 0 only (v14: the three seeds agreed within 100-200 steps).
    (a) RANK, start 0.8: W_U projected onto a random subspace of rank 4K, 32 and 64, rescaled to the norm of its
        rank-k truncation (as rule 18 (b)). Rank 2K is v14's wu_2K_rand0.
    (b) MATRIX, start 0.8: a random rank-2K subspace of W_out, W_in and W_E (same construction, each matrix's own
        input space).
    (c) TIMING, starts 0.1 and 0.25: the top-2K W_U cut (rule 16's wu_2K) and the random rank-2K W_U cut, plus the
        5 restarts at each start for the noise band.
    PRIMARY: (a) W_U random rank 64 at 0.8 is sooner than the restart in at least 5 of 6 base runs.
      Reading: passes -> even a mild rank cut of W_U speeds the training that follows; fails -> the effect needs a
      strong rank cut. Everything else is reported with the same counts and supports no claim alone.
    Fixed in advance for (c), the check-in's prediction ("cuts before about 0.3 of the grok step give little
    speedup"): holds if the top-2K W_U cut is sooner than the restart in at most 2 of 6 base runs at BOTH 0.1 and
    0.25; refuted if it is sooner in at least 5 of 6 at either start; otherwise inconclusive.
    Also reported, description only: median steps saved and share of remaining time saved per condition, kept
    share of squared norm, clean accuracy right after the cut.
    No other condition, start, rank or matrix is added after seeing v15 results (rule 5).
    Size: (a) 18 + (b) 18 + (c) 2 starts x 7 conditions x 6 = 84 -> 120 runs. Early starts need much more
    training (the budget is 1.5 x the remaining steps + 5000), so expect roughly 4-6 hours on the Mac.
    Code needed: CT_STARTS and the new conditions in cut_train_plan.py, run names ct15_, src/v15_summary.py,
    run_v15.sh. apply_cuts already supports rand at any rank and matrix.
