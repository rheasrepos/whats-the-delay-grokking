# Elemental P48 pilot: does RSA see the same solution in two grokked models?

Exploratory, Dec 14 2026. Nothing was fixed in advance; every number is descriptive. Script: `rsa_pilot.py`
(needs `model.py` from `project-grokking-scaling/src`). Raw numbers: `rsa_pilot.json`. Figure: `rsa_pilot.png`.

## Setup

- 12 runs from the SDL grokking project: modular addition, $p = 113$, 30% of pairs in training, one-layer transformer.
  Weight decay 1.0 (seeds 0 to 5) and 3.0 (seeds 0 to 5).
- Runs with the same seed number share their initialisation, so the 66 run pairs split into 6 "same-seed" pairs
  (same start, different weight decay) and 60 "different-seed" pairs.
- 5 checkpoints per run: init, memorised (train accuracy about 1), mid-plateau, grok (test accuracy at least 0.95), final.
- Three representations: the token embedding $W_E$ (113 tokens), and the residual stream and MLP neurons at the "="
  position (1,200 input pairs, the same pairs for every model).
- RSA: correlation-distance RDM per model, Spearman correlation between two models' RDMs. Linear CKA alongside.
- Key frequencies: the Fourier frequencies $k$ holding more than 5% of the final $W_E$'s power.

## What came out

1. **Plain RSA says independently started runs share almost nothing.** Mean RSA between different-seed runs is about 0
   for $W_E$ at every stage, and 0.03 to 0.10 for the residual stream and neurons. Same-seed runs stay at 0.54 to 0.91.
   So plain RSA mostly reports where a run started, even after both runs reach 100% test accuracy.
2. **Within different-seed pairs, RSA tracks which frequencies each run chose.** Overlap of key-frequency sets
   (Jaccard) vs final RSA: Spearman 0.81 ($W_E$), 0.77 (residual), 0.73 (neurons), 60 pairs. Most pairs share no key
   frequency (mean Jaccard 0.05) and have RSA near 0.
3. **A relabelling of tokens recovers much of the shared structure.** Replace token $x$ by $m x \bmod p$ in one run and
   take the $m$ that maximises RSA. For different-seed pairs at the final checkpoint, mean RSA rises from 0.03 to 0.50
   (residual stream; range 0.28 to 0.80) and from 0.00 to 0.40 ($W_E$). The same search at initialisation only reaches
   0.18 and 0.03, so this is not just the search finding noise. The best $m$ also maps one run's key frequencies onto the
   other's: key-set Jaccard rises from 0.05 to 0.26, improving in 51 of 60 pairs.

## Why it matters for P48

The models compute the same function by the same algorithm (Fourier features, Nanda et al. 2023) but pick different
frequencies, which is a relabelling symmetry of the task. Plain RSA treats those as different representations. A
cross-model comparison method has to say which symmetries it quotients out, or "same latent" is not well defined. This
toy setting knows the answer, so it can test methods.

## Not done yet

- The relabelling search used 400 input pairs; redo with all 1,200 and the full grid.
- Is the best $m$ the one that maps key frequencies exactly ($k_b \cdot m^{-1} \equiv \pm k_a$)? Check pair by pair.
- Random-relabelling baseline: best-of-56 random token permutations, to size how much any search inflates RSA.
- Other symmetries (rotations within each frequency's cos/sin plane) and other methods (CKA after relabelling,
  Procrustes, SVCCA).
- Different-architecture pairs (2 layers, widths 256/512, MLP) exist in the runs folder.
