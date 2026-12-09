# Idea lineage: which result or remark led to which experiment

One row per link. "Source" = where the link is written down (notes/pipeline.md line numbers as of Dec 4, or "chat" =
said in a Claude session and not yet in pipeline.md). Raised by: Rhea / TA / professor / Claude / external review /
paper. Only links that are written down somewhere are listed; nothing here is a result. Wording by Claude; Rhea to check.

| # | What we saw or heard | What it led to (experiment, by what it does) | Raised by | Source |
|---|---|---|---|---|
| 1 | Audit: at the best rank the cut's test loss falls with or after the uncut test loss in 9/9 runs; best rank had been picked on test labels | Rank chosen on a validation half; the pre-registered analysis rules for the LASER-over-training runs | Rhea + Claude (audit) | pipeline 140-146 |
| 2 | Professor's notes: perturb the final checkpoint; rank over time for every matrix | Rank-over-time for every matrix; final-checkpoint cuts | professor | pipeline 145 |
| 3 | TA: "embeddings and attention" | Rank cuts of W_Q, W_K, W_V, W_O at every checkpoint (0 unlocks) | TA | pipeline 179 |
| 4 | Cut-then-train sped up the grok; Rhea read it as "cuts help cleanup" | Norm-matched controls (rescaled whole matrix; random / bottom-k subspace of equal norm) | Claude, adopted by Rhea | pipeline 398-404 |
| 5 | Same session | Cut-then-train at earlier starts and on other matrices | Rhea | pipeline 404 |
| 6 | Schaeffer et al. 2023 (emergence as a metric artefact) | Threshold and loss-based re-checks of the unlock and speed-up verdicts | paper | pipeline 347 |
| 7 | Question: do spikes across all measures line up with the grok? | Spike search over all measures (explore / hold-out split) | Rhea | pipeline 490 |
| 8 | Question: does a smaller cut replace cleanup? | Rest share followed after the W_E Fourier projection, with a restart control | Rhea | pipeline 593 |
| 9 | Recipe runs: the same seed picks overlapping frequencies at wd 1 and wd 3 | Not recorded what it led to (Rhea: did it?) | (observation) | pipeline 695 |
| 10 | Time from the edit to the grok looked constant across starts, seen on seeds 0-2 only | Fresh-seed test (seeds 3-5) at 0.25 / 0.5 / 0.8 of the grok | Rhea + Claude | pipeline 900-906 |
| 11 | Power et al. 2022 App. A.5 (flatter regions) untested; professor and TA suggested mode connectivity | Sharpness + straight-line mode connectivity | paper; professor + TA | pipeline 1132-1133 |
| 12 | Straight lines: the 4 edited lines with barrier > 1 were the 4 whose ends shared <= 2/3 of key frequencies | Same check on fresh seeds; then curved (Bezier) paths | post hoc pattern | pipeline 1180-1181 |
| 13 | External review: the stop rule uses all-pairs >= 0.99, T uses clean >= 0.95 | Check that no T was cut short (0 runs) | external review | pipeline 1313 |
| 14 | Earlier random control shared one draw (seed 0) across bases | Random control with a different draw per base, plus wrong-frequency control | review gap | pipeline 1292-1298 |
| 15 | Rhea's J-space class presentation | J-lens subspace over training in the 2-layer models | Rhea | pipeline 1326-1328 |
| 16 | TA midterm feedback: norm controls; Omnigrok rescale; use W_L; directions 2K+1..24 | Rescaled cuts; directions beyond 2K checked for non-key Fourier modes | TA | pipeline 1425-1429 |
| 17 | "Did we even try LASER in an LLM?"; only LLM run so far (W_E edit, arithmetic) hit a floor | LASER in Pythia-160m on Bios Gender across checkpoints (result: floor) | Rhea | pipeline 1577-1579 |
| 18 | Questions: is the low-loss valley the Fourier valley; how close are trained weights to the algorithm; does gradient descent push toward the circuit | Fourier labels along curves; idealized model; gradient share; loss-surface plane | Rhea | pipeline 1622-1625 |
| 19 | "Are these things tied or just correlations?" | Hold the key-frequency part of W_E fixed (vs a random part) and see if the grok still happens | Rhea | pipeline 1625, 1653 |
| 20 | Pattern review of what we both missed | Record fixes: counts printed by scripts; p = 97 pass mark | Rhea | pipeline 1671 |

## Append new entries here
Format: | # | what we saw | what it led to | raised by | source |. New ideas are logged here when they are proposed,
before anything runs; the experiment itself is still registered in pipeline.md.
| 21 | The hold runs freeze W_E's key part at its 0.25 value; they do not remove it. "isn't the point to see if it's necessary? so it's an ablation" | Zero W_E's key part: (a) in the trained model, no training; (b) at 0.25 of the grok, kept at 0 while training, with the frequencies each run ends with | Rhea | pipeline, Dec 4 (night) entry |
| 22 | Random controls in the hold and zeroing tests used one seed (0) for every base; bases with the same K shared a subspace (the gap rule 47a had fixed) | 2 more random draws per base, rule-47a seeds; labelled post hoc | Claude's error, raised after Rhea asked "are u sabotaging my research" | pipeline, Dec 5 entry |
| 23 | Listing open items after the zeroing runs: transfer settings (Fig 2) still use the one shared random draw | 3 per-base random draws for all 42 transfer runs; Fig 2 switches to them | Claude listed, Rhea chose | pipeline, Dec 5 entry |
| 24 | Review of the full record (Dec 6): key zeroing removes 62-76% of W_E's norm vs 2-7% for random; at 0.25 the key part is only 6-12% of W_E; counts carry no p-values | Norm-matched ablation controls (shrink, random sized to the same norm, top SVD); zeroing at 0.8 with 3 random draws; sign tests with Holm | Claude (review), Rhea chose all | pipeline, Dec 7 entry |
| 25 | Rhea pasted her terminal log: the Dec 3 replay printed DIFFERENT (missed by Claude) | Reproducibility corrected to float noise; replay gate with tolerance | Rhea (paste), Claude (missed it) | pipeline, Dec 7 entry |
