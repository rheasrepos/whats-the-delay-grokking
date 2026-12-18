# Pipeline notes (Oct 22)

## What exists
- `src/train.py` — full-batch AdamW on `a + b mod p`, Nanda-style transformer or MLP, with size knobs
  (`--d_model --d_mlp --n_layers`), `--stop_after_grok N` (stop N steps after test acc ≥ 0.99; sweeps would otherwise
  waste most of their compute post-grok), `--no_trajectories`. Checkpoints every 50 steps to 2k, then ~150 log-spaced.
- `src/measures.py runs/<name>` — all lenses on every checkpoint → `measures.npz` + `figures/<name>_lenses.png`.
- `src/sweeps.py <sweep>` — prints the train commands for `p_sweep`, `width_sweep`, `depth_sweep`, `phase_grid`
  (159 runs at 3 seeds). Run names encode the condition.
- `src/analyze.py runs/<sweep>_*` — per-run summary (t_mem, t_gen, delay, width, defect floor, lens lags), seed
  aggregation, and one 4-panel sweep figure per varying axis → `figures/sweep_*.png`, `figures/summary_*.csv`.
- `src/defect.py` — an earlier project's defect code (kept; `measures.py` imports from it).

## Important: the Fourier-projected defect (v0) is degenerate
`defect.defect_from_embedding` projects the embedding onto ONE Fourier frequency and then fits 2×2 rotations to the
resulting 2-D coordinates. But a single-frequency component of any p-vector is exactly a circle, so the fitted maps
are exact rotations and the defect is ≈ 0 *by construction* — it was 0.0000 at every checkpoint of a run that never
generalised (smoke_zp23). It cannot measure anything. **This affects an earlier project's Result 1 as written.**

Fix used here (`defect.linear_action_defect`): take the embedding's own top-m principal coordinates (m = 2K = 10),
fit for each g the best linear map A(g) with A(g)e_h ≈ e_{g+h} over all h (overdetermined since m < p), then

    defect = mean_{g,h} ||A(g)A(h) − A(g+h)||_F² / mean_g ||A(g)||_F²        fit_residual = relative LS residual.

This asks "does the embedding carry a linear action of Z_p?" without presupposing the Fourier form. Sanity: ≈0.5–0.75
for random/memorising embeddings, falls steadily as the network approaches grokking (zp59_tf_s0: 0.75 → 0.27 while
test acc stayed at 0.3). Note defect and fit_residual are not independent: an exact linear action (residual 0) forces
defect 0 on span(E). Report both; an earlier project's bound should probably be stated in terms of the residual.
`measures.py` still records the old one as `defect_fourier` for comparison.

## Restricted / excluded loss implementation
Logits over all (a, b) are 2-D-Fourier-transformed over (a, b); the key modes are wave-vectors (k, k) and (−k, −k)
for each key frequency k (the cos/sin(w(a+b)) terms of the trig identity) plus DC. Restricted = keep only those modes;
excluded = remove exactly those. Key frequencies come from the final checkpoint's embedding (top-5 by power) and are
held fixed across checkpoints, as in Nanda et al. Caveat: if a run never groks, the "key" frequencies are arbitrary.

## Spectral lens
For every 2-D weight matrix (Q, K, V, O, mlp_in, mlp_out, embed, unembed): effective rank exp(H(σ²/Σσ²)), stable rank,
top-5 mass, and overlap of the top-5 left singular subspace with the previous checkpoint (Yunis et al. 2024 report the
singular vectors locking in before the transition). `spec_mean_*` averages across matrices; per-matrix arrays are
under `spec/<param>/<stat>`.

## Timing (2-CPU cloud box; her Mac with MPS should be several × faster)
p=59: 0.05 s/step; p=113: 0.25 s/step. 30% of p=59 (1044 examples) is marginal for grokking at wd=1 — test loss
was still falling at 20k steps. Pilot each p with 1 seed to set `--steps` before launching the sweep; the compute
guide's cluster is the right place for `phase_grid` and p ≥ 151.

## Next
1. Confirm a full grok end-to-end (zp59 at train_frac 0.5 running) and check every lens crosses near t_gen.
2. Pilot p_sweep with 1 seed on the Mac/cluster; fix `--steps` per p; launch 3 seeds.
3. Decide whether to use `transformer` only for `p_sweep` (cheaper) and both architectures for the size sweeps.

## First full grok (zp59_f05_tf_s0: p=59, train_frac 0.5, transformer, wd 1) — see figures/zp59_f05_tf_s0_lenses.png
t_mem = 200, t_gen = 4063 (delay 1.3 decades), width 1.6 decades. Defect 0.72 → 0.01 across the transition.
Lens lags (log10 t_lens / t_gen; negative = moves before test accuracy): restricted loss −0.73, defect −0.43,
excluded loss −0.38, effective rank −0.37, Fourier concentration −0.06. So in this one run every internal lens leads
behaviour, and the restricted loss leads most — consistent with Nanda et al.; the defect sits in the middle.
Two things to watch: (1) the defect *rises* again after grokking (0.01 → 0.06) while the fit residual stays flat —
probably weight decay shrinking minor frequencies so the fixed m=10 PCA subspace starts admitting noise directions;
consider m = 2 × (number of frequencies above a power threshold), chosen per checkpoint. (2) Train loss shows the
"slingshot" oscillations (Thilak et al. 2022) typical of Adam at zero loss — expected, but it jitters the lenses
near the transition; smooth or use the median over a window when computing crossings.

## First LASER cut grid (Oct 28, zp59_f05_tf_s0) — src/laser.py, figures/zp59_f05_tf_s0_laser*.png
Four cuts (W_out, W_U, product W_L via the exact logits identity, W_in) x 15 ranks x 126 checkpoints, with
random-subspace and bottom-k controls. Findings on this run (p=59, 50% data — plateau sits at ~46% test acc,
not chance, so it is NOT the canonical regime; mainline p=113/30% still needed):
1. No pre-grok unlock: at k*=10 every cut sits BELOW baseline during the plateau (w_l 0.22-0.33 vs base ~0.46);
   cuts only match baseline from ~t_gen onward. Controls behave (rand ~0.02, bottom ~0.05), so the top
   directions do carry signal — truncation just doesn't beat the full model early.
2. Timing prediction looks right: s10(C) < ||M||_2 for the whole plateau and the two cross at ~step 4100,
   essentially t_gen (4063). The cut starts matching baseline exactly at the predicted crossover.
3. Overlap(top-10 SVD, F_K) climbs smoothly 0.52 -> 0.91 across the plateau — hidden progress visible in the
   subspace well before the test jump.
4. Post-grok oddity: s10(C) collapses (~0.05) while overlap sits ~0.78 — K=5 may miss part of this run's
   circuit; pick K per run by a power threshold.

## Mainline runs (Nov 3-4): zp113_f03_tf_s{0,1,2} — Nanda setup, 40k epochs, ~15-28 min/seed on the Mac
t_mem ~400-500 for all seeds; t_gen (test acc >= 0.95) = 17897 / 14346 / 20602.
Plateau test acc ~0.27 (not chance ~0.009) — likely commutativity: (b,a) of a training pair is a test pair the
memorizer gets right. Check by splitting test acc into swap-in-train vs not.
Q1 (laser v1, embedding-chosen K=5): NO pre-grok unlock in any seed. Through most of the plateau the best cut is
the largest rank tried (k=96) = no cut helps; at k=10 cuts are 4-18 points below baseline. Small gains (+0.04 to
+0.07) appear only at the last checkpoint or two before t_gen. Earliest cut reaching 95%: seed 0 at 17541 vs 17897
natural (one checkpoint early); seeds 1, 2 same step as natural. Controls fine (rand/bottom ~0.01-0.07).
Why (consistent with the timing story): through the plateau s10(C) ~3-6 while ||M||_2 ~16-22, i.e. memorization
dominates W_L's spectrum, so SVD keeps memorization.
Early-warning candidates (all 3 seeds): ||C||_F > ||M||_F crosses 1600-2000 steps BEFORE t_gen (16185/12716/18631);
overlap > 0.5 crosses 2400-4400 steps before (14934/11971/16185). -> progress measure without hindsight on the
cut side (overlap still needs F_K; ||C|| vs ||M|| too) — needs a hindsight-free version (e.g. effective rank of W_L).
KEY-FREQUENCY BUG: v1 read key freqs off the embedding; W_L can use a different set (seed 1: s10(C) ~0.1 post-grok).
v2 (Nov 4) picks K functionally from the final W_L: smallest top-K Fourier projection that keeps final test acc
(tol 0.01). On p=59 this gives K=5 -> k*=10, matching the empirical best k (=10) for W_out, W_U, W_L.
RETRACTION: the p=59 "s10(C) crosses ||M||_2 at t_gen" result does not survive the K fix (with K=5 functional the
crossover never happens — the 10th direction is a weak frequency). s_{k*}(C) vs ||M||_2 is too strict a criterion;
Frobenius ||C|| vs ||M|| is the robust one. Rerun mainline with rerun_laser.sh before using any per-run numbers.

## laser v2 rerun (Nov 4, functional K) — three-seed summary
No NaN/inf in any laser.npz (macOS Accelerate matmul warnings are spurious).
K chosen: seed 0 K=6 (k*=12), seed 2 K=5 (k*=10). Seed 1: final checkpoint (step 40000) is mid slingshot spike
(test acc 0.998, train loss up) -> K hit the cap of 10 with only 0.851 acc -> seed-1 K/overlap/C-M numbers INVALID.
Fixed in laser.py v3: K chosen at the lowest-train-loss checkpoint in the last quarter. Re-run seed 1 only.
Q1: null holds in all seeds (best-over-k pre-grok gain <= +0.07, only in the last 1-2 ckpts before t_gen).
Q2: post-grok best k for W_out/W_U/W_L = 14 (s0, k*=12), 12 (s2, k*=10): best k ~ k*+2, close but slightly above.
    W_in needs more rank (20). Seed 1 pending.
Early warning (Frobenius ||C||_F > ||M||_F), lead before t_gen: 2659 (s0), 1630 (s1, old K), 1971 (s2) steps.
    overlap > 0.5 lead: 3551 (s0), 4417 (s2). s_k*(C) > ||M||_2: 17192 (s0, 705 early), 20602 (s2, = t_gen) — fragile.
Q3 at 0.8 t_gen: the k* cut keeps 79-92% of the circuit (training -> end keeps 73-80%) but removes only 14-43% of
    the remainder vs 82-88% for training. => the cut preserves the circuit as well as cleanup does but removes far less
    memorization: the mechanism behind the Q1 null.

## Audit + laser.py v4 (Nov 4)
Verified numerically on p=59 (float precision): product-cut logits identity exact; centering W_L across outputs leaves
softmax unchanged; LASER cut = U_k U_k^T W; Fourier basis orthonormal and orthogonal to the constant.
v4 fixes: (1) seed-1 laser.py on the Mac was the OLD file (commit didn't land) -> seed-1 v3 run reused bad K; fixed,
verified by md5. (2) Q3 "training -> end" now ends at the clean reference checkpoint, not the final one.
(3) Restricted/excluded loss now computed inside laser.py with the same functional key set (measures.py used the
embedding's K=5 from the final ckpt). (4) NEW clean-test split: test pairs whose swap (b,a) is NOT in train.
On p=59 at step 2000: test acc 0.472 but CLEAN test acc 0.008 (~chance) — the whole plateau "accuracy" is
commutativity memorization. Q1 should be reported on clean test (te_clean / "tc" keys).
Rerun ALL three seeds with rerun_laser.sh (logs/*.laser_v4.log).

## laser v4 results (Nov 8) — clean test pairs, functional K at clean reference checkpoint
K / k*: seed 0 = 5 / 10 (was 6 when read off the final ckpt — K depends somewhat on the checkpoint),
seed 2 = 5 / 10, seed 1 = still hits the 10-frequency cap (10 freqs keep only 95.8% acc) -> seed 1's circuit in W_L
is not well described by <=10 single-frequency pairs, yet its best cut rank is 8 and final overlap is 0.63: the
low-rank structure exists but is not aligned with clean Fourier modes. Worth investigating; excluded from K-dependent
figures (Q2, Q3, overlap) for now.
Commutativity confirmed: plateau test acc ~0.27 but CLEAN test acc (swap not in train) 0.000-0.001 in all seeds.
Q1 on clean test: no cut reaches 95% before training (first >=95% = natural grok step in all seeds). Best-over-k gain
grows from ~70% of the way and peaks at +6 to +15 points 800-1600 steps before the grok (W_U/W_out largest; MLP-input
cut never helps, <= +0.7 points). Note best k is picked on test labels (diagnostic, not a usable procedure).
Q2: best k after grok 14 (s0) and 12 (s2) vs predicted 10 -> best k exceeds 2K by 2-4.
Q3 at 0.8 t_gen: cut removes 39% (s0) / 43% (s2) of the non-circuit part vs training 71% / 86%; keeps 78-79% of the
circuit vs training 84% / 79%.
Early warning: ||C||_F > ||M||_F leads the grok by 1712 (s0) / 1630 (s1*) / 1971 (s2) steps; overlap > 0.5 by
2963 (s0) / 4417 (s2). (*seed 1 C uses its capped key set.)
Figures: figures/summary_fig1-5 (src/summary_figs.py, --exclude-k 1).

## Nov 10: gap audit against the proposal, and analysis rules fixed BEFORE the v6 run
Audit: the check-in draft called the cut a "no-hindsight progress measure", but (a) best k was picked on test labels and
(b) at fixed k* the cut's test loss falls with or after the uncut test loss in all 9 runs (restricted loss leads by
~2x), so the proposal's progress-measure hypothesis fails as stated. The label-free early signal is erank(W_L).
Not yet done from the proposal: validation-split rank selection, prediction agreement (LASER cut vs F_K restriction),
second prime, overlap at the best k. From notes: final-checkpoint perturbation (Sharma), rank over time for every matrix.
Rules (decided before looking at v6 results; do not change them afterwards):
1. Rank is chosen ONLY on the validation half of the clean test pairs ("va"; split by unordered pair, seed 12345),
   with "no cut" as a candidate. Accuracy is reported ONLY on the other half ("rp").
2. Unlock = first checkpoint before t_gen where the validation-selected cut beats the uncut model by >= 5 points on rp.
   Same threshold as before. Controls (random, bottom-k) go through the same selection.
3. Spectral onset = effective rank 10% below its plateau (median over 0.25-0.5 t_gen). Unchanged.
4. Runs whose reference checkpoint precedes t_gen (wd 0.3 seed 2) and runs with K at the cap are reported but
   excluded from K-dependent claims. No run is dropped for any other reason.
5. No new metric is added after seeing v6 results. Nulls are reported as nulls.
6. Second prime: p=97, same hyperparameters, 3 seeds, same pipeline, no tuning. If it does not grok in 60k steps,
   say so rather than changing the setup.
Deferred until after the check-in (each needs new method code and answers a different question): Bezier path,
re-initialise + rank constraint, sharpness before/after a cut, NTK drift.

## Nov 11 (02:00, before any v6 result was read): two additions to the rules
7. HINDSIGHT LEAK in the effective-rank onset: the "plateau" baseline was the median over 0.25-0.5 t_gen, which uses
   the grok time, so the signal could not be computed during training. Online definition, fixed now without looking at
   how it changes the leads: baseline = effective rank at t_mem (first step with train acc >= 0.99, observable while
   training); onset_online = first checkpoint after t_mem with effective rank <= 0.9 x baseline. Report BOTH the
   original (labelled "uses t_gen") and the online version. Only the online one may be called "no hindsight".
8. Planned control (after the check-in, for Dec 15): composite modulus. n = 111 (3x37) and 115 (5x23) beside 113,
   same hyperparameters, 3 seeds, same pipeline, no tuning. Record t_gen, K, whether key frequencies share a factor
   with n, and whether Q1-Q4 look the same. Even n avoided for now (frequency n/2 has no sine: predicted rank 2K-1,
   and fourier_F divides by zero). Prior-work check so far: one search, nothing found on composite moduli; not exhaustive.

## Nov 11: v7 plan, rules fixed before the run
v6 outcome in one line: validation-selected cuts reproduce the v5 gains (W_U +6.9 to +22.5 points pre-grok, 12/12 runs);
no cut reaches 95% early; removing M entirely (F_K restriction) does not unlock either; 5/12 runs hit the K cap of 10.
v7 changes (laser.py):
 9. K cap lifted: K may be any number of frequencies up to p//2 (the cap of 10 was a code limit, not a choice).
    Tolerance stays 0.01. Runs that need many frequencies are reported as such; "small circuit" claims use only runs
    with 2K well below rank(W_L).
10. Attention cuts: W_Q, W_K, W_V (the three 128x128 blocks of in_proj) and W_O (out_proj), same ranks, same
    validation selection, at every checkpoint. Completes the TA's "embeddings and attention" suggestion.
11. Rank grid: the coarse grid (1,2,4,6,...,16,20,24,32,48,64,96) for every cut, as before, PLUS every k from 4 to 24
    for the three output-side cuts W_out, W_U, W_L (saved under fine/*), where the best-rank question lives.
    (Amended before any v7 run, for compute: the fine grid on all 9 cuts would take ~13 h.) The full range is kept
    (not only k > 2K). Greedy composition uses the coarse grid.
12. Composed cuts, LASER's greedy procedure (Sharma et al., "Composing reductions across layers": search on a
    validation set, report on test). At 0.5, 0.8, 0.9, 0.95 of t_gen and at the reference checkpoint:
    start from the uncut model; at each step try every not-yet-cut weight matrix (W_E, W_Q, W_K, W_V, W_O, W_in,
    W_out, W_U) at every rank, with earlier accepted cuts held in place; accept the single (matrix, rank) with the
    highest VALIDATION accuracy if it strictly improves it; stop otherwise (max 8 steps, each matrix at most once).
    Report accuracy on the report half after every accepted step. The product cut W_L is excluded: it is a
    logit-path edit, not a weight setting, so it cannot be composed with a W_U cut.
    Math notes: each cut is the SVD truncation of the ORIGINAL matrix, so the composed weights do not depend on the
    order of application, only the greedy SELECTION is order-dependent (no optimality guarantee). Cutting W_out to
    k1 and W_U to k2 bounds rank(W_L) by min(k1, k2). Selection is over ~200 options per step, so validation
    accuracy is optimistic; only report-half numbers are quoted.
13. Unlock threshold (+5 points), exclusions, and "no new metric after seeing results" all still apply.
Deferred (Dec 15 plan): composite modulus control; per-matrix weight decay (decay only W_U and W_out, or everything
except them) as a causal test of the nuclear-norm account; Bezier path; re-initialise + rank constraint.

## Nov 12: correction 14 (detection), decided after key_check.py, BEFORE recomputing anything that depends on K
key_check.py (notes/key_check.md) compared three definitions of the key-frequency set on all 12 runs.
Neuron-level (Nanda / an earlier project's ablate_leftover: keep only modes (0,0),(+-k,0),(0,+-k),(+-k,+-k) of the MLP neurons
over (a,b); smallest K within 0.01 of full clean-test accuracy): K = 3-4 in all 11 finished runs, identical at the
reference and final checkpoints (except wd0.3_s0: 4 -> 3). The W_L output-axis definition used in laser.py v6/v7 gave
K = 3-41 (10-41 in five runs): it also strips the readout's non-sinusoidal shape across the p answers (an earlier project's ~0.25
equivariance floor), so it over-counts. That output-axis K is a detection artifact, not a different circuit.
Decision: K := neuron-level K at the reference checkpoint (wd0.3_s2: its reference checkpoint precedes the grok, so it
stays excluded). Predicted k* = 2K. Recompute from saved checkpoints (src/recompute_k.py, no new training or cut grid):
Q2 (predicted k* vs validation-chosen best k from the saved fine grid), Q3 (C, M, cut vs training) and overlap with the
new F_K. Old output-axis numbers are kept in laser.npz and reported in an appendix as the definition we corrected.
Side observation, not a claim: runs with the same seed share key frequencies across weight decay
(seed 1: {11,20,35} at wd 1 and wd 3; seed 0: {1,5,31} at wd 0.3 and wd 3).
Correction 14 results (notes/recompute_k.md, 10 finished runs with a valid reference checkpoint):
- Q2: best k (validation-chosen, fine grid) at the pre-grok peak is 8-24 vs predicted 2K = 6-8: above 2K in every run.
- Overlap(k*) at the reference checkpoint: 0.62-0.99 (not "near 1").
- Q3 with the output-axis split is NOT interpretable with the neuron-level key set: "training keeps C" exceeds 1 in 7/10
  runs (the circuit part GROWS between 0.8 t_gen and the reference checkpoint) and "training removes M" ranges
  -0.13 to 0.92 (M now also holds the readout's non-sinusoidal shape, which training keeps or grows). M is not a clean
  proxy for memorization. Q3 v5-v7 numbers are withdrawn. Replacement (planned, rule 15): do Q3 at the NEURON level,
  as in an earlier project's ablate_leftover: split neurons into key part / rest over (a,b); compare what the rank-k cut and
  training (t -> reference) do to each, measured by the norm of each part's contribution to the logits.
- ||C||_F > ||M||_F early warning: leads 141-1645 steps in 9/10 runs, never in wd3_s2. Weaker than reported before.

## Nov 13: rules 15-16, fixed before running (v8)
15. Neuron-level Q3 (src/neuron_q3.py). Primary number: REST SHARE = fraction of the MLP's logit signal (squared norm,
    through output-centered W_L) carried by non-key neurons (2-D Fourier split over (a,b) with the neuron-level key set).
    Compare at 0.8 t_gen (primary) and 0.5/0.9/0.95: uncut s(t), after the rank-2K and validation-rank W_L cut, and at the
    end of training (reference checkpoint). Claim "the cut does what cleanup does" only if the cut's rest share is at
    least halfway from s(t) to s(ref) in most runs. Pilot (p=59, not part of results): 0.245 -> 0.201 (cut) vs 0.020 (training).
16. Cut-then-train (src/cut_train_plan.py, train.py --init_from/--cut). p=113, wd 1 and 3, seeds 0-2; starts at 0.5 and
    0.8 of the clean-pair grok step; conditions restart (no cut), W_U at validation rank, W_out at validation rank,
    W_U at 2K. Every condition restarts AdamW, so 'restart' is the control. Outcome: grok step on CLEAN test pairs
    (first evaluation with clean accuracy >= 0.95), cut minus restart. Claim "a cut speeds up grokking" for a
    (start, cut) cell only if the difference is negative in at least 5 of the 6 base runs; report the median and range
    either way. Also report restart vs the original run (cost of resetting Adam). No other conditions are added after
    seeing results. Pilot check of the code (p=59, 300 steps; not part of results): clean acc 0.078 -> 0.201 with a
    W_U cut vs 0.008 -> 0.031 restarted without.

## Nov 13 (02:45): v8 rerun + one exploratory analysis
- v8 first pass: all 36 cut conditions crashed at the start (train.py apply_cuts called .double() on an MPS tensor;
  MPS has no float64). Fixed to .cpu().double(); restart controls were unaffected (no cut applied). run_v8.sh relaunched,
  it skips the 12 finished restarts.
- src/cut_mechanism.py -> notes/cut_mechanism.md. EXPLORATORY: defined after seeing results, outside rules 1-16.
  The key set comes from the reference checkpoint, so r_k is NOT hindsight-free.
- v8 rerun finished 04:36, no failures (notes/cut_train.md). Rule 16 verdict: a cut speeds up grokking in 5 of 6
  (start, cut) cells (cut sooner than restart in >= 5/6 base runs); fails only for W_out at 0.5 t_gen (4/6).
  Fraction of the remaining time to the clean grok saved vs restart (median): 0.5 t_gen 0.18 / 0.22 / 0.24,
  0.8 t_gen 0.42 / 0.32 / 0.53 (wu_val / wout_val / wu_2K). Right after the cut, clean acc is only 0.01-0.18:
  the cut does not unlock, it shortens the training that follows. Caveats: one continuation per cell (run-to-run
  noise of a restart not measured), 100-step eval grid; wu_2K uses K from the reference checkpoint (hindsight).

## Nov 13 (late): rule 15 verdict + v9 Nanda-match robustness check (planned)
- Rule 15 verdict (notes/neuron_q3.md, 0.8 t_gen, rank-2K cut): the cut's rest share is at least halfway from s(t)
  to s(ref) in 0 of 11 runs. "The cut does what cleanup does" is NOT supported.
- v9 (EXPLORATORY, outside rules 1-16): train.py --nanda_init (off by default) = weights N(0, 0.8/sqrt(d_model)) as in
  TransformerLens, all biases zero and frozen, float64 loss (on CPU; MPS has no float64). run_v9.sh trains
  nanda113_f03_s{0,1,2} (p=113, 30% train, wd 1, 40000 steps, same seeds as zp113_f03_tf_s*), then laser ->
  key_check -> neuron_q3 into notes/v9_key_check.md / notes/v9_neuron_q3.md (env overrides; defaults unchanged), then
  src/v9_summary.py -> notes/v9_nanda_match.md: grok steps, rest share at 0.8 t_gen, and b_out's share of logit signal
  in the original runs. Question: do t_grok and the rest-share pattern survive the setup change?
- v9 result (notes/v9_nanda_match.md): Nanda-match groks sooner (7389/7848/17541 vs 17897/14346/20602 steps), so
  absolute t_grok is init-specific. Rule-15 test applied to the 3 Nanda-match runs: 0/3 pass (same verdict).
  b_out carries < 1e-4 of the neuron logit energy in the original runs (negligible).
- v10 (EXPLORATORY, specified before running): rule-16 design on nanda113_f03_s{0,1,2} (run_v10.sh ->
  notes/v10_cut_train.md; continuations use --nanda_init, no reinit). Analogue of the rule-16 criterion with 3 base
  runs: a cut "speeds up grokking" in a (start, cut) cell only if cut minus restart is negative in 3/3. Report median
  and range either way. ct_summary.py default glob is now runs/ct_zp* (identical rule-16 output, checked).
- v10 result (notes/v10_cut_train.md): 5/6 cells pass the 3/3 analogue; fails only W_out at 0.8 t_gen (2/3, one tie).
  Median saving 700-1500 steps. Clean acc right after the cut 0.015-0.39: the cut shortens, it does not unlock.

## Nov 14: plan-item checks + v11
- k grid (plan item): done in v7. laser.py fine grid = every k from 4 to 24 for w_out, w_u, w_l (fine/ks).
- Seed 1 (wd 1) "non-Fourier low rank" (plan item): resolved by key_check (notes/key_check.md). The W_L output-axis
  K hits 20, but at the neuron level K = 3, keys [11, 20, 35], key-only clean acc 1.000, embedding top-5 overlap 4/5.
  It is the usual Fourier algorithm; the large K is an artifact of measuring on W_L's output axis. (wd 3 seed 1 uses
  the same keys.)
- v11 (run_v11.sh): rerun zp113_f03_wd0.3_s2 for 120k steps (80k run reached 0.95 only at step 80000). Old run moved
  to runs_archive/zp113_f03_wd0.3_s2_80k; then laser, interp, spectra (all 12), key_check, neuron_q3. Rule 15 then
  covers 12 runs instead of 11; the other rows should be unchanged (same checkpoints and code).
- v11 result (logged Nov 15 by Claude from the saved outputs; nothing was rerun). run_v11.sh finished Nov 14 03:30 EST,
  logs/v11.log has no FAILED line. zp113_f03_wd0.3_s2 at 120k steps: reference checkpoint 101760, clean acc 1.000 at
  step 120000 (logs/zp113_f03_wd0.3_s2.train_v11.log). key_check: neuron-level K = 4, keys [7, 17, 40, 51], the same
  at the reference and final checkpoints (notes/key_check.md). Rule 15 at 0.8 t_gen, rank-2K cut, now on 12 runs:
  the cut's rest share is at least halfway from s(t) to s(ref) in 0 of 12 (new row: 0.564 -> 0.458 cut vs 0.119 ref,
  halfway point 0.3415). Diff against notes/archive/*_pre_v11.md: only the wd0.3_s2 rows changed, as expected.
- STILL OPEN after v11 (not done, each needs a rerun that is Rhea's call): notes/recompute_k.md still lists wd0.3_s2 as
  excluded (recompute_k.py was not in the v11 chain); notes/cut_mechanism.md still says "Runs: 11"; notes/v6_results.md,
  notes/fixed_points.md and notes/sensitivity.md hold the 80k-run numbers for wd0.3_s2; the blog figure
  summary_fig3_q3_removed.png predates rule 15.

## Nov 16: correction to the Oct 22 defect note; rule 17 (width sweep), fixed BEFORE any v12 job is submitted
- CORRECTION (Oct 22 section "the Fourier-projected defect (v0) is degenerate"): the sentence "This affects an earlier project
  ML project's Result 1 as written" is out of date and should not be repeated. It described the scaffold forked on
  Oct 21. An earlier project's README records the same bug as found and fixed there on Oct 21 ("defect v0 ... = 0 by
  construction"), and its headline measure is a function-level equivariance defect that does not use this
  construction. The degenerate function still exists HERE (src/defect.py defect_from_embedding, recorded by
  measures.py as defect_fourier, kept for comparison only). Nothing in rules 1-16 uses either defect: laser.py imports
  only fourier_basis and key_frequencies from defect.py.
- Housekeeping: src/recompute_k.py now takes RUN_GLOBS / KEY_MD / OUT_MD from the environment (same pattern as
  key_check.py, v9). Defaults are the original paths, so `python src/recompute_k.py` behaves as before.

17. Width sweep (v12, university HPC; slurm/*.sbatch, submitted with slurm/submit_v12.sh).
    Question: do (a) the cut-then-train speedup (rule 16) and (b) "best rank exceeds 2K" (rule 14) hold at other widths?
    Design: d_model in {32, 64, 128, 256, 512}, d_mlp = 4 x d_model, 1 layer, 4 heads. p = 113, 30% train, lr 1e-3,
    wd 1 and 3, seeds 0-2, 60000 steps (the rule-6 step count). 30 base runs named w<d>_wd<wd>_s<seed>, then per base
    run the 8 rule-16 continuations (starts 0.5 and 0.8 of the clean grok step x restart / wu_val / wout_val / wu_2K).
    d_model = 128 is retrained on the cluster as the within-sweep reference: the 12 existing runs were trained on MPS,
    the sweep on CUDA, so widths are compared only inside the sweep. Cluster-128 vs the Mac v8 result is reported side
    by side with no claim attached.
    Pipeline: unchanged code and definitions. train -> laser -> interp -> spectra -> key_check -> neuron_q3 ->
    recompute_k -> cut_train_plan -> ct_summary, outputs in notes/v12_*.md. Rules 1-5, 7, 9-16 apply as written
    (validation-only rank choice, clean pairs, neuron-level K at the reference checkpoint, k* = 2K, coarse grid to 96
    and fine grid 4-24). The rank grids are NOT rescaled with width.
    (a) Cell criterion = rule 16 unchanged: for each width and each (start, cut) cell, "the cut speeds up grokking" only
        if cut minus restart is negative in at least 5 of that width's 6 base runs. The denominator stays 6. Counted as
        NOT negative: a tie; a base run with no clean grok in 60000 steps or whose reference checkpoint precedes it
        (rule 4; it gets no continuations); a cut continuation that does not reach 0.95 clean accuracy within its step
        budget. Counted as negative: the cut continuation groks and the restart does not.
        Width verdict: REPLICATES if at least 5 of the 6 cells pass (the d = 128 Mac outcome), PARTIAL if 3-4,
        DOES NOT REPLICATE if 0-2. "Holds across widths" may be claimed only if all five widths replicate; otherwise
        the per-width verdicts are reported as they are.
    (b) Run criterion = the rule-14 quantity from recompute_k.py unchanged: a run is "above 2K" only if the
        validation-chosen best k at the pre-grok peak exceeds 2K for all three output-side cuts (W_U, W_out, W_L).
        A run excluded by rule 4, or where validation selects "no cut" (k = 0) for any of the three, is NOT above.
        Width verdict: HOLDS if at least 5 of the 6 runs are above 2K, otherwise DOES NOT HOLD.
    Reported per width without a claim: t_gen, K, 2K, best k, the rule-15 count, unlock (rule 2), both effective-rank
    onsets (rules 3, 7), interp barriers. No test of a trend in width (best k vs d_model, t_gen vs d_model) is made;
    any such statement in the report is labelled exploratory.
    No extensions: a run that does not grok in 60000 steps is reported as such (rule 6). A job killed by the cluster
    (time limit, node failure) may be resubmitted with the identical command; each resubmission is logged here.
    Timing pilot (slurm/v12_pilot.sbatch): p = 59, seed 0, 2000 steps + laser at each width. Not part of results and
    never analysed; it only measures seconds per step. Budget rule, fixed now: if the pilot projects more than
    150 A100-hours for the sweep, drop d_model = 512, then 256, and log the decision here before submitting.
    Overlap with an earlier project's (to be disclosed in both reports): that project has p = 113 transformer runs at
    d_model 64 (1 seed), 256, 512 and 1024 (2 seeds each), 30000 steps (its notes/figure-sources.md). This sweep
    trains its own runs with this repo's code; no an earlier project's checkpoint, number or code is used. Claude read that
    project's run list and notes/compare-runs.md on Nov 16 to write this paragraph and saw that its d1024 runs grok
    at about 3.5-4.2k steps; the 60000-step budget is rule 6's and was not set from that.
    Code check (not results): the whole chain was run once at d_model = 32 on a p = 31 toy run in a sandbox to confirm
    the width flags pass through every script.
- Version guard (Nov 16, changes no number): src/versions.py. recompute_k, cut_mechanism, fixed_points, key_check,
  neuron_q3 and wd_fig now stop before reading anything if the runs' laser.npz files carry different laser.py
  versions. sensitivity.py no longer falls back silently from laser_v5.npz to laser.npz: it stops if only some runs
  have laser_v5.npz (currently the case: the v11 rerun of wd0.3_s2 has only v7), until one version is chosen for all.
  `python src/versions.py` prints every run's laser files; on Nov 16 all 12 current laser.npz are version 7.

## Nov 17: mirage checks (EXPLORATORY, outside rules 1-17), definitions fixed before looking
- src/mirage_checks.py -> notes/mirage_checks.md. Motivated by Schaeffer et al. 2023: do the rule 1-2 and rule 16
  verdicts depend on thresholded accuracy? A: rule 16 at clean-accuracy thresholds 0.5/0.8/0.9/0.95/0.99.
  B: log10(test loss cut / restart) right after the cut and averaged up to the restart's grok step (all test pairs).
  C: half-drop step of the clean-pair loss, rank-2K cut vs uncut, all runs. D: unlock at 3/5/10 points.
  No verdict from rules 1-16 is replaced. src/all_measures_fig.py -> figures/all_measures.png (descriptive).
- Progress alignment (Nov 17, EXPLORATORY; added after looking at figures/all_measures.png, definitions fixed before
  computing): src/progress_fig.py -> figures/all_measures_progress.png, notes/progress_alignment.md. Each measure
  (clean accuracy, rest share, overlap(2K), circuit fraction, erank(W_L)) is rescaled per run to its own progress:
  0 = its median over 0.1-0.3 t_gen, 1 = its value at the reference checkpoint. Midpoint = first x >= 0.3 with
  progress >= 0.5 (x = step / clean t_gen). Lead over accuracy = integral over x in [0.3, 1.0] of
  (progress - accuracy progress). Spread = area between the upper and lower envelope of the rest-share, overlap and
  effective-rank progress curves over the same window. Uses t_gen and the reference checkpoint, so nothing here is
  hindsight-free; no claim from rules 1-17 depends on it.
- Transition windows (Nov 17, EXPLORATORY, same progress rescaling as above; fixed before computing):
  src/transition_fig.py -> figures/transition_windows.png, notes/transition_windows.md. For q = 0.1, 0.5, 0.9:
  t_q = the time (step / clean t_gen) after which a measure's progress stays >= q up to the reference checkpoint.
- Descriptive read of saved laser.npz (Nov 17, no new metric; fine/acc/<cut>/tr at rank 2K, 12 runs): the rank-2K cut
  lowers TRAINING accuracy from 1.000 to a median 0.12 / 0.25 / 0.30 (W_U / W_out / W_L) at 0.5 t_gen and
  0.14 / 0.30 / 0.38 at 0.8 t_gen; all-pairs test accuracy falls from ~0.26-0.27 to 0.03-0.09. So the discarded
  directions carried most of the memorized solution, although the rest SHARE barely moves (rule 15). Squared norm
  kept by the cuts used in cut-then-train (logs/ct_zp*.log): W_U at 2K keeps a median 0.25 (0.5 t_gen) and 0.32
  (0.8 t_gen). Figures: src/aligned_fig.py -> figures/aligned_average.png, figures/cut_train_km.png (presentation only).
- Figure cleanup (Nov 17): 11 superseded figures moved to figures/archive_stale/ (reasons in its README): the Nov 9
  summary_fig2-6, the 4 *_lenses.png, and the p=59 pilot's laser figures. Blog draft now points at
  checkin_rule15.png, cut_train_km.png and aligned_average.png; the stale blog copies are in blog/_stale_figures/.
- FOUND while auditing figures, NOT fixed: src/interp.py cuts at laser.npz "kstar", which is the OLD output-axis k*
  (notes/recompute_k.md column "old k*"), not the neuron-level 2K of correction 14. It equals 2K in 4 of 12 runs
  (wd0.3_s1, wd3 s0-s2), is 10 vs 8 in 4 runs, and is 20-40 vs 6-8 in 4 runs (tf_s1 and the three p=97 runs).
  So the Q4 barrier results ("no geometric shortcut") are at a superseded rank in 8 runs. Redoing them needs
  interp.py to take the neuron-level rank and a rerun (Rhea's call). The same old k* is the red line and the
  Q3 / overlap / s_k*(C) panels in every <run>_laser.png and <run>_laser_curves.png.
- v13 (run_v13_interp.sh), fixed BEFORE running: redo interp.py on the 12 runs with --k = neuron-level 2K
  (correction 14 should have covered Q4; it was missed). Nothing else changes: same checkpoints (0.5/0.8/0.9/0.95 of
  the all-pairs grok step, as before), W_out and W_U cuts, 21 points, clean test error, Entezari-form barrier.
  Reported per (start, cut): cut-start barrier minus uncut-start barrier, counts of runs where it is lower or higher
  by more than 0.01, median and range (src/interp_summary.py -> notes/interp_2K.md). "No geometric shortcut" is kept
  for a (start, cut) only if the cut start has the lower barrier (by > 0.01) in at most 2 of 12 runs; otherwise the
  result is reported as it comes out. The 0.01 margin and the 2-of-12 mark are set now, without seeing the new values.
  Old outputs are kept as runs/<r>/interp_oldk.npz. Earlier Q4 numbers (check-in draft, v6_results.md) are superseded
  once this runs.
- v13 result (notes/interp_2K.md; run Nov 16 19:33-19:34 EST, no FAILED). Barriers redone at the neuron-level 2K.
  Cut-start barrier minus uncut-start barrier: the cut start is LOWER by > 0.01 in 0/12 (W_out) and 4/12 (W_U) at
  0.5 t_gen, 0/12 and 1/12 at 0.8, 0/12 and 1/12 at 0.9, 1/12 and 0/12 at 0.95. By the pre-set mark (at most 2 of
  12) "no geometric shortcut" is kept in 7 of 8 cells and NOT kept for W_U at 0.5 t_gen (4/12 lower, 6/12 higher,
  median +0.011). At 0.8 and 0.9 the cut start is HIGHER by > 0.01 in 10-12 of 12 runs (medians +0.032 to +0.064).
  Uncut-path barrier (descriptive): median 0.384 at 0.5 t_gen, 0.212 at 0.8, 0.105 at 0.9, 0.001 at 0.95.
  Reference checkpoint cut to 2K: clean error median 0.33 (W_out) and 0.34 (W_U), range 0.00-0.63; barrier <= 0.012.
- Repo cleanup (Nov 17): README rewritten (old one in notes/archive/README_proposal_oct21.md); rerun_*.sh,
  run_overnight.sh, run_sweep.sh -> scripts/old/; analyze.py, sweeps.py, v6_summary.py, experiment-log.md and the
  1.9 GB blog-template git clone -> _to_delete/; runs/zp59_f05_tf_s0 -> runs_archive/. measures.py and defect.py
  stay because laser.py imports from them. cut_mechanism.py header text corrected (takes effect on its next run).
- ATTRIBUTION (Nov 17): norm-matched control for cut-then-train. Proposed by Claude (AI assistant) while reviewing
  figures/checkin_rule16.png with Rhea, in response to her inference that the rule-16 speedup shows rank cuts help
  cleanup. Concern raised: a rank cut also removes most of the matrix's norm (W_U at 2K keeps a median 0.25-0.32 of
  squared norm), and lower weight norm is known to speed grokking, so rule 16's no-cut restart control does not
  separate "low rank" from "less norm". Proposed control, two versions: (a) rescale the whole matrix to the norm the
  cut leaves; (b) keep a random or bottom-k subspace of equal norm; then continue training as in rule 16.
  Rhea's decision: adopt it as planned further work. Related idea from the same session, Rhea's question: extend
  cut-then-train to earlier starts and to the other matrices. STATUS: planned, NOT a rule yet, nothing run. A rule
  with pass marks must be written here before any of it runs. Prior work with this kind of control: Minegishi et al.
  (weight-norm-matched comparison for pruned subnetworks); read before citing.
- CHECK of the "no cut reaches 95% before the natural grok" statement on the current version-7 files (Nov 17,
  descriptive read of laser.npz, rule-1 procedure: validation-selected rank, report-half accuracy, every cut):
  the earliest cut reaches 0.95 at the SAME checkpoint as the uncut model in 10 of 12 runs and ONE checkpoint
  earlier in 2 of 12: wd3_s0 (145 steps; cut 0.955 vs uncut 0.948) and wd3_s2 (191 steps; cut 0.964 vs uncut
  0.937). So the accurate wording is "never more than one checkpoint early, and only when the uncut model is
  already at ~0.94-0.95", not "never". (With rank picked on test labels over all clean pairs, 5 of 12 runs are one
  checkpoint early; that selection is hindsight and is not a result.)
- Nov 17, decisions by Rhea and cleanup: (1) the degenerate v0 defect was removed from src/defect.py
  (defect_from_embedding, fit_rotations, main) and from src/measures.py (defect_fourier column); a small
  key_fraction() replaces the one by-product measures.py still needs. Old files: scripts/old/*_with_broken_v0.py.
  Import of laser.py, interp.py and measures.py re-tested in a sandbox. (2) all_measures_progress.png and
  midpoints.png archived. (3) Width sweep will be a Mac- or Colab-sized version; rule 17 is NOT yet amended and
  nothing may run under it until it is. (4) The per-run laser figures are to be redrawn with the 2K line and a
  layout that lines up spikes, dips and opposite movements across measures (not done yet). (5) _to_delete/ was
  emptied by Rhea. (6) For the check-in, rule 15 is shown with rule15_over_time.png (curves) in place of the dot plot.

## Nov 16 (evening): rule 18 (norm-matched controls for cut-then-train, v14), fixed BEFORE any v14 run
- Status and honesty note: rule 16 says "no other conditions are added after seeing results". Rule 18 does not add
  to rule 16 or change its verdict (5 of 6 cells pass, as logged). It is a NEW rule, DESIGNED AFTER the rule 16
  results were seen, and it tests one named alternative explanation of them. The pass marks below are written before
  any v14 run exists. Control proposed by Claude (see the ATTRIBUTION entry above); adopted by Rhea on Nov 16.
18. Question: is the rule 16 speedup from the W_U rank-2K cut explained by the cut's loss of weight norm?
    Base runs, starts, outcome and training settings = rule 16 unchanged (p=113, wd 1 and 3, seeds 0-2; starts 0.5
    and 0.8 of the clean grok step; outcome = first evaluation with clean accuracy >= 0.95; AdamW restarted in every
    condition; same step budget). Existing rule 16 runs are reused as they are: restart and wu_2K.
    New conditions (run names start with ct14_, so no rule 16 summary or figure can pick them up):
    (a) wu_2K_scale: W_U multiplied by one number so that its Frobenius norm equals the norm of its rank-2K
        truncation. Full rank, same norm as the cut.
    (b) wu_2K_rand0/1/2: W_U projected onto a random 2K-dimensional subspace of its input (residual) space
        (W Q Q^T, Q = orthonormal basis of a Gaussian matrix, generator seeds 0, 1, 2), then rescaled to the same
        Frobenius norm as the rank-2K truncation. Same rank and norm as the cut, wrong subspace. The value used is
        the MEDIAN grok step of the three; a run that never reaches 0.95 in the budget counts as later than any
        run that does.
    (c) restart_rep: the restart repeated with nothing changed. Training is full-batch with no dropout, so this
        should reproduce the restart exactly; it measures run-to-run numerical noise on the Mac only.
    (d) restart_p1/2/3: the restart with Gaussian noise added to every trainable tensor before training, standard
        deviation = 0.01 x that tensor's RMS, generator seeds 1, 2, 3. The size 0.01 is a choice made here, not
        derived from anything. NOISE BAND of a (base run, start) = max minus min grok step over restart,
        restart_rep and restart_p1-3.
    Counting: "A is sooner than B" in a base run only if grok(B) - grok(A) is larger than that base run's noise
    band. Anything else is a tie and counts as NOT sooner. Evaluations are every 100 steps.
    PRIMARY CELL: start 0.8. Start 0.5 is reported in the same table as secondary and supports no claim alone.
    Pass marks (each needs at least 5 of 6 base runs; by a sign test 5 of 6 has about an 11% chance under no effect):
      P1 "low rank adds beyond norm": wu_2K sooner than wu_2K_scale.
      P2 "the top subspace matters, not just rank": wu_2K sooner than the median of wu_2K_rand.
      N1 "norm alone speeds grokking": wu_2K_scale sooner than restart.
    Reading, fixed now: P1 and P2 pass -> the speedup is not explained by norm, at this cell. P1 fails and N1
    passes -> the rule 16 speedup for this cut cannot be separated from a norm effect, and the write-up must say
    so. P1 fails and N1 fails -> inconclusive; say so. Also report, as description only: rule 16's wu_2K vs
    restart recounted with the noise band, the kept share of squared norm, and clean accuracy right after each
    operation. No other condition, start, matrix or threshold is added after seeing v14 results (rule 5).
    Code: train.py --cut name:k:scale and name:k:rand:seed, --perturb sigma:seed; cut_train_plan.py CT_PREFIX /
    CT_CONDS; src/v14_summary.py -> notes/v14_norm_control.md; run_v14.sh. 96 short runs.
    Added the same evening, still before any v14 run: (i) the one reading rule 18 left out: P1 passes and P2
    fails -> "beyond norm, but a random subspace of the same rank and norm does as well"; report exactly that.
    (ii) Code check, not results: p=31, 300+200 steps in a sandbox. cut / scale / rand all leave the same
    Frobenius norm (4.5545 -> 3.1956), ranks 8 / 31 / 8, and two unchanged restarts give identical losses on CPU.
    The default plan (no CT_CONDS) still matches all 48 existing rule 16 configs. Old code: scripts/old/*_pre_v14.py.

## Nov 17: v14 result (rule 18), read from notes/v14_norm_control.md; nothing rerun
- run_v14.sh finished Nov 16 23:30 EST, 96 of 96 runs. Noise band (5 restarts per cell): 100-200 steps at 0.8;
  100-1000 at 0.5 (wd1_s0 at 0.5 = 1000, so that cell's comparisons are weak).
- PRIMARY (start 0.8): P1 6/6 (wu_2K sooner than wu_2K_scale), P2 0/6 (wu_2K not sooner than the median random
  2K subspace), N1 0/6 (scale not sooner than restart). Fixed reading: "beyond norm, but a random subspace of the
  same rank and norm does as well." Descriptive: scale groks within the noise band of the restart in every run;
  the random-subspace median is within 100 steps of wu_2K in every run (earlier in 3, later in 2, tied in 1).
- Secondary (0.5, description only): P1 6/6, P2 1/6, N1 0/6; same pattern.
- Rule 16 recount with the noise band (description only): wu_2K sooner than restart in 6/6 at 0.8, 5/6 at 0.5.
- Kept share of W_U squared norm at rank 2K: median 0.287 (0.241 to 0.391).
- Meaning, stated narrowly: for W_U at 0.5 and 0.8 of the grok step, the rule-16 speedup is not explained by the
  weight norm the cut removes, and it does not depend on keeping the top singular directions: any 2K-dimensional
  input subspace of the same norm gives the same speedup. Not tested: other matrices, other ranks, other starts.

## Nov 17: open search on saved checkpoints (EXPLORATORY, outside rules 1-18), split fixed before running
- Rhea's decision: search openly, then confirm on held-out runs. src/open_search.py computes ~48 measures at every
  saved checkpoint of the 12 base runs (no training): Frobenius norm, effective rank, top singular value and stable
  rank of w_e, pos, attn_q/k/v/o, w_in, w_out, w_u, w_l; Fourier concentration of w_e, w_u and the neurons from the
  current checkpoint only; one hindsight measure (hs/neur_key); attention from '=' to a, b; dead neurons; accuracies
  and losses. src/open_search_summary.py reports onset (no hindsight), t10/t50 (hindsight), fastest change, direction.
- Split, fixed now: EXPLORE = wd 1 at p = 113 and p = 97 (6 runs). HOLD-OUT = wd 0.3 and wd 3 (6 runs). The summary
  refuses the hold-out table until notes/open_search_rule.md exists with the patterns to check and their pass marks,
  written by Rhea after reading the explore table only. Code check: p = 31 sandbox run, mechanics only.
- Spike definition for src/open_search_spikes.py, fixed before any open-search output exists (Rhea's question: do
  spikes across all measures line up with the grok?): rate = |change between consecutive checkpoints| / steps,
  divided by the measure's range in that run; spike = local maximum of rate >= 3 x that measure's median rate.
  Near the grok = 0.9 to 1.1 of t_gen. Same explore / hold-out split and guard as the summary. EXPLORATORY.
- Open search, explore runs, first read (Nov 17). Pre-set spike definition: the largest spike is in the first ~1% of
  training (memorization) for 44 of 50 measures; near the grok in 29 of 298 measure-runs. POST-HOC variant, defined
  after seeing that (labelled as such): largest spike after 1.5 x t_mem. Near the grok (0.9-1.1) in 6/6 runs for
  acc/clean, four/w_e, four/w_u, erank/w_u, hs/neur_key; 5/6 erank/w_l; 4/6 four/neur, s1/w_u, erank/w_out, attn_ab.
  Most norm, attention and loss measures peak earlier and vary widely (median 0.04-0.91). Checkpoint spacing near
  the grok is ~350 steps (~0.02 t_gen), so measures within ~0.02 of each other cannot be ordered. The pre-set
  no-hindsight onset (10% change from t_mem) fires at 0.02-0.15 for almost every measure: too sensitive to be useful.
- Nov 17, Rhea's decision: src/sensitivity.py now reads laser.npz (v7) for all 12 runs; laser_v5.npz is no longer
  read. Same change brings it in line with the current rules: unlock = validation-selected W_U cut on the report half
  (as mirage_checks.py D), t_gen = clean grok step, overlap at the neuron-level 2K (recompute_k.npz). Reporting only.
  Old script and table: scripts/old/sensitivity_pre_nov17.py, notes/archive/sensitivity_pre_nov17.md.
- Nov 17: open-search HOLD-OUT result. Rule: notes/open_search_rule.md (Rhea adopted Claude's draft unchanged;
  saved 14:57 before HOLDOUT=1 was run). Held-out runs wd 0.3 and wd 3, seeds 0-2, POST_MEM=1 spikes:
  H1 four/w_e near the grok 6/6 PASS; H2 four/w_u 6/6 PASS; H3 erank/w_u 3/6 FAIL; H4 fro/w_u 0/6 PASS.
  Fixed reading: H3 fails, so the W_U effective-rank part of the pattern is specific to wd 1 here; the Fourier-
  concentration part (embedding and unembedding) holds at wd 0.3 and wd 3, and weight size does not line up with
  the grok. Checkpoint spacing near the grok in the held-out runs: 0.02-0.028 of t_gen.
  Description only (not part of the pass marks): the H3 misses are all three wd 0.3 runs (largest erank/w_u spike at
  0.03-0.06 of t_gen, right after memorization); all three wd 3 runs are near the grok (1.02-1.08).
- Nov 17, later: Rhea WITHDREW the hold-out result above. She had copied Claude's draft without editing it and had
  not read the hold-out output; she will write her own rule and re-run. The output files were moved to _to_delete/
  (Rhea deletes them) and the adopted draft to notes/archive/open_search_rule_v1_claude_draft_adopted.md.
  Disclosure kept on purpose: Claude read the hold-out output and reported the H1-H4 counts in chat before the
  withdrawal, so the re-run is not blind for Claude. Any rule Rhea writes now should be her own; whether she saw
  the counts in chat is recorded by her here: [Rhea to fill in].
- Nov 17: hold-out rule v2 being written by Rhea (Q&A; draft notes/open_search_rule_DRAFT_v2.md). Her decisions:
  measures four/w_e, four/w_u, four/neur, erank/w_u, erank/w_l, erank/w_out, loss/test, fro/w_u (contrast); accuracy
  as a sanity check; primary window = within 2 checkpoints of the grok checkpoint (secondary 0.9-1.1, 0.8-1.2);
  pass = 4 of 6; add objective markers (gradient norm, bias norms, weight-decay term: src/open_search_extra.py) and
  look at them on the explore runs before finalizing; an RSA-style "moving together" comparison
  (src/open_search_rsa.py). Code checked on the p = 31 sandbox run only.
- Nov 17 18:04: open-search HOLD-OUT result under Rhea's rule v2 (notes/open_search_rule.md, saved before the run;
  identical to notes/open_search_rule_DRAFT_v2.md). Primary window = largest post-memorization spike within 2
  checkpoints of the grok checkpoint; pass = at least 4 of 6 held-out runs (wd 0.3 and 3, seeds 0-2).
  Lines up (PASS): four/w_e 6/6, four/w_u 6/6, erank/w_l 4/6.
  Does not reach the bar: four/neur 3/6, erank/w_u 2/6, erank/w_out 2/6, loss/test 2/6, grad/norm 0/6,
  bias/b_in 0/6, bias/b_out 0/6, wd/sqnorm 0/6.
  Contrast fro/w_u: 0/6 -> "does not line up" (rule: at most 2 of 6).  Sanity: acc/clean 6/6.
  Moving together: explore vs held-out similarity matrices, Spearman r = 0.73, permutation p = 0.0001 -> PASS (p < 0.05).
  Reading (Rhea's): description, not mechanism. The Fourier concentration of the embedding and unembedding, and the
  effective rank of W_L, change fastest at the grok across weight decays 0.3, 1 and 3; weight size, the weight-decay
  term, biases and gradient norm do not; and which measures change together is similar in held-out runs.

## Nov 17 (evening): rule 19 (v15), fixed BEFORE any v15 run. Decisions by Rhea (Q&A with Claude), wording by Claude
19. Cut-then-train, follow-up to rule 18. Base runs, outcome, step budget and AdamW restart: rule 16 unchanged
    (p = 113, wd 1 and 3, seeds 0-2; outcome = first evaluation with clean accuracy >= 0.95, evaluated every 100
    steps). Comparison = the restart at the same start. Run names ct15_.
    PRIMARY (Rhea): W_E Fourier projection. At a start checkpoint, the token rows of W_E are projected onto the
      constant direction plus the cosine and sine directions of the embedding's K strongest frequencies AT THAT
      CHECKPOINT (K = the run's neuron-level key count, 3 or 4, from notes/key_check.md) -> condition we_four.
      Control we_four_rand0: the constant direction plus 2K random token-space directions (generator seed 0), rescaled
      to the same Frobenius norm as we_four. The '=' row is untouched.
      Primary cell: start 0.5 (chosen by Claude as the single primary start among Rhea's three; 0.25 and 0.8 are
      secondary). Claim "Fourier-projecting the embedding brings the grok forward" only if we_four groks sooner than
      we_four_rand0 in at least 4 of 6 base runs. Also reported: we_four vs restart.
    Secondary parts (Rhea: all included), same counting, no claim alone:
      (a) rank dose, start 0.8: W_U random-subspace cuts at rank 4K, 32 and 64 (rank 2K is v14's wu_2K_rand0).
      (b) matrices, start 0.8: random rank-2K cuts of W_out, W_in and W_E (each matrix's own input space).
      (c) earlier starts 0.1 and 0.25: wu_2K (top-2K W_U) and wu_2K_rand0, plus restart, restart_rep and
          restart_p1-3 at each start for a noise band.
      W_E Fourier pair (we_four, we_four_rand0) also at 0.25 and 0.8.
    "Sooner" (Rhea): any amount sooner; a tie is not sooner. Pass mark (Rhea): at least 4 of 6 base runs.
    Also reported beside every count, secondary (Rhea): sooner by more than the noise band (max - min over the 5
    restarts at that start; v14 bands reused at 0.5 and 0.8).
    Random controls: one draw (seed 0). Rhea's note: "one draw, but I suspect we need more" -- a known limit.
    Check-in prediction ("cuts before about 0.3 of the grok step give little speedup"), fixed now with Rhea's 4/6 bar:
      holds if wu_2K is sooner than the restart in at most 2 of 6 at BOTH 0.1 and 0.25; refuted if sooner in at
      least 4 of 6 at either start; otherwise inconclusive.
    No other condition, start, rank, matrix or threshold is added after seeing v15 results (rule 5).
    Size: 156 runs, roughly 8-12 hours on the Mac; run_v15.sh runs the primary cell first.
    Code (before any v15 run): train.py --cut w_e:K:fourier and w_e:K:rtok:seed; cut_train_plan.py CT_STARTS and the
    v15 conditions; src/v15_summary.py; run_v15.sh (156 runs: 12 + 48 + 54 + 42). Sandbox check at p = 31: fourier
    and rtok leave the same norm and rank; rand works on W_E, W_in, W_out, W_U. Default plan still = rule 16's 48.
    Old code: scripts/old/*_pre_v15.py.
- Nov 17-18: v15 PRIMARY result (rule 19): we_four groks sooner than we_four_rand0 at start 0.5 in 6/6 base runs
  (any amount; pass mark 4/6) -> PASS; sooner by more than the noise band in 5/6; median 550 steps sooner.
  Run notes: run_v15.sh was launched twice, so from 13:42 EST some runs were run by two copies writing to the same
  folder; every primary metrics file loads cleanly, but one 0.8 run (wd3_s0 wu_r32_rand0) was corrupted and was moved
  to _to_delete/ to be rerun. The Mac paused for ~3 h during a 0.25 run (log gap), so wall times are not comparable.
- Nov 18: v15 finished (156/156, 10:47 EST). notes/v15_rule19.md. PRIMARY unchanged: we_four vs we_four_rand0 at
  0.5: 6/6 any, 5/6 band, median 550 steps -> PASS. Secondary (no claim alone), any / band, median steps saved:
  we_four vs restart 0.5: 6/6, 6/6, 4800; 0.25: we_four vs rand 6/6, 6/6, 2850; vs restart 6/6, 6/6, 7350;
  0.8: we_four vs rand 5/6, 3/6, 200; vs restart 6/6, 6/6, 1850.
  Rank dose at 0.8 (W_U random, vs restart): 4K 6/6 (1100), 32 6/6 (950), 64 6/6 (450).
  Matrices at 0.8 (random rank 2K, vs restart): W_out 6/6 (1250), W_in 6/6 (1350), W_E 6/6 (1550).
  Early starts (vs restart): 0.25 wu_2K 5/6 (650), wu_2K_rand0 4/6 (600); 0.1 wu_2K 5/6 (250), wu_2K_rand0 4/6 (150).
  Check-in prediction ("little speedup before ~0.3") -> REFUTED by the fixed reading (5/6 at both early starts),
  although the savings there are small (150-650 steps) and only 2-4/6 beat the noise band.
  Note for interpretation (description): at 0.5 the random token-space projection of W_E alone is ~4250 steps
  sooner than the restart (4800 - 550), so most of the W_E speedup comes from projecting at all; the Fourier choice
  adds a smaller, consistent amount on top.
- Nov 18, description of the v15 primary cell (no new metric): at 0.5, the W_E Fourier projection reaches 0.95 clean
  accuracy 200-300 steps after the cut in all 6 base runs (accuracy right after the cut 0.03-0.08; ~1.00 by +500),
  vs 1900-9000 steps for the restart. The random token-space control takes 300-5300 steps. Share of the restart's
  remaining time saved by we_four (median): 0.97 at 0.25, 0.95 at 0.5, 0.89 at 0.8; vs the random control: 0.90,
  0.68, 0.50. 9 of the 12 primary runs were run by two copies at once (duplicate launch); a clean rerun under
  prefix ct15b_ is the planned check.
- Nov 18: src/test1_keyproj.py (EXPLORATORY): W_U uncut / top-2K SVD / key-frequency output projection / random
  non-key frequency projection, at 0.8 t_gen and the reference checkpoint. Mechanics checked at p = 31 only.
- Nov 18: src/rest_after_cut.py (EXPLORATORY; Rhea's question "does a smaller cut replace cleanup?" -> does the W_E
  Fourier projection skip cleanup or make it fast?). The ct15b_ clean rerun of the primary cell is extended, before
  it runs, with the restart condition and --save_ckpts all (a checkpoint every 100 steps), so "rest share" can be
  followed after the cut. Mechanics checked at p = 31 only.
- Nov 18: Test 1 result (EXPLORATORY; notes/test1_keyproj.md). Clean test accuracy with W_U replaced, median over 12:
  at the reference checkpoint uncut 1.000, top-2K SVD 0.658, key-frequency output projection 0.978, random-frequency
  projection 0.005; at 0.8 t_gen 0.017 / 0.034 / 0.103 / 0.006. Key projection >= 0.97 in 8 of 9 p = 113 runs
  (tf_s1 0.806) but 0.60-0.69 in all 3 p = 97 runs. Reading (exploratory): at p = 113 the "best rank above 2K"
  result is mostly a subspace mismatch (SVD's top directions are not the key-frequency directions); at p = 97 the
  key-frequency directions alone are not enough, so "insulation" (or an undercounted key set) stays open there.
- Nov 19: ct15b clean rerun of the rule-19 primary cell (single process, checkpoint every 100 steps): grok steps are
  IDENTICAL to v15 in all 12 runs; we_four sooner than we_four_rand0 in 6/6 -> the primary result replicates.
- Nov 19: rest share after the cut (EXPLORATORY; notes/rest_after_cut.md; base run's key set). Right after the cut,
  rest share is 0.23-0.43 with the W_E Fourier projection, 0.52-0.62 with the random token projection, vs 0.65-0.93
  for the restart (= the uncut model at 0.5). Using rule 15's halfway mark only as a descriptive yardstick (applied
  after seeing the data): the Fourier projection covers 60-88% of the distance to the base run's end value in 6/6
  runs; the random projection 10-48% (0/6 past halfway). By the grok (200-300 steps later) rest share is 0.03-0.28 in
  5/6 Fourier runs; the exception, wd3_s2, rises to 0.88 at the grok and 0.91 after (generalizes while most of the MLP
  signal is outside the base run's key frequencies: possibly a different frequency set, untested).
- Nov 19: key frequencies after the cut (EXPLORATORY; src/freq_after_cut.py -> notes/freq_after_cut.md; all 18 start-0.5
  continuations, not only wd3_s2). wd3_s2 we_four swaps key 9 for 51; rest share with its OWN keys is 0.022 at the
  grok (0.878 with the base keys) -> the high value was a frequency switch, not generalizing without cleanup. tf_s2
  we_four also swaps (54 -> 7; own-key s 0.077 at grok). With own keys, we_four rest share at the grok is 0.018-0.080
  (6/6), vs restart 0.071-0.227 (6/6 higher than we_four). Caveat: the own-key set is the FEWEST frequencies within
  0.01 of full accuracy, so a smaller set can raise s (wd3_s1 restart last: drops 20, s 0.009 -> 0.235). Untested:
  whether 51 was among W_E's top-K frequencies at the cut (would mean the projection picked the new key).

## Nov 19: rule 20 (v16, LASER on W_E), fixed BEFORE any v16 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: does a plain SVD rank cut of W_E's token rows (LASER, no Fourier knowledge) speed up grokking like the
rule-19 Fourier projection?
- New conditions (prefix ct16): we_svd = W_E token rows (the p number rows; the '=' row untouched, as in we_four) cut to
  their top 2K+1 singular directions (2K+1 = constant + cos/sin of K frequencies, the size of we_four's subspace);
  we_svd4K = the same cut at rank 4K. K = neuron-level key count (notes/key_check.md), as in rule 19. No norm
  rescaling (an SVD truncation keeps the most norm of any rank-k cut; reported, not matched).
- Comparisons use the existing ct15 runs (we_four, we_four_rand0); training is deterministic (ct15b reproduced ct15
  step for step), so no reruns.
- Bases: the same six (p = 113; wd 1 and 3; seeds 0-2). Starts 0.25, 0.5, 0.8. 0.5 decides; 0.25 and 0.8 reported.
- PRIMARY A (SVD vs random): we_svd groks sooner than we_four_rand0 by any amount in >= 4/6 runs at start 0.5.
- PRIMARY B (SVD vs Fourier): we_svd groks at or before we_four in >= 4/6 runs at start 0.5.
- Each primary passes if EITHER rank (2K+1 or 4K) meets its mark (Rhea's choice; two tries per primary, reported as such).
  A and B are judged separately; both reported.
- Also reported (not pass/fail): noise-band counts, all starts, and an EXPLORATORY overlap printed at the cut: the share
  of the 2K+1 SVD subspace inside the constant + top-K Fourier subspace (1 = identical, chance ~ (2K+1)/p).
- Nov 19: v16 result (rule 20; notes/v16_rule20.md; all 36 runs; one duplicate launch was killed and its unfinished run
  moved to _to_delete and rerun). PRIMARY A (we_svd sooner than we_four_rand0 at 0.5): 0/6 at 2K+1, 0/6 at 4K -> FAIL.
  PRIMARY B (we_svd at or before we_four at 0.5): 0/6 and 0/6 -> FAIL. Secondary: the SVD cut is sooner than the restart
  6/6 at every start (median 1000-1800 steps at 2K+1), but later than both projections at every start (only exception a
  tie at 0.8, wd3_s1). 4K is no better than 2K+1. EXPLORATORY overlap of the SVD subspace with the Fourier subspace:
  0.11-0.38 at 0.25-0.5, 0.27-0.58 at 0.8 (chance 0.06-0.08): above chance, mostly not the same subspace, closer later.
  Not controlled: the SVD cut keeps MORE norm than we_four_rand0 (which is rescaled to we_four's norm), so A mixes
  subspace and norm.

## Nov 19 (afternoon): rule 21 (v17, factorial cuts), fixed BEFORE any v17 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: do the speedups from cutting different matrices add up, overlap (redundant: same cleanup), or reinforce?
- Design: 2 x 2 x 2 x 2 factorial. Factors (on/off): E = W_E Fourier projection (rule 19 we_four, top-K frequencies at
  the checkpoint); U = W_U rank-2K SVD cut; O = W_out rank-2K SVD cut; I = W_in rank-2K SVD cut. K = neuron-level key
  count. 16 conditions, named fx_EUOI (fx_0000 = plain restart ... fx_1111 = all four cuts).
- All 16 run fresh (prefix ct17), not reused from earlier rules: restarts reproduce exactly in 5/6 bases but tf_s2 drifts
  by ~100 steps, so the whole factorial is run in one batch with the same code.
- Bases: the same six (p = 113; wd 1 and 3; seeds 0-2). Starts 0.5 (decides) and 0.8 (reported). 192 runs, 0.5 first.
- Outcome: T = clean grok step of the continuation, measured from the cut (T = grok step - start step).
- PRIMARY (Rhea's prediction: REDUNDANT): at start 0.5, with O and I off, the E x U interaction on the log scale
      I_EU = log T(E,U) - log T(E) - log T(U) + log T(none)
  is > 0 (together they save less than the product of their separate savings) in >= 4 of 6 runs -> PASS.
  A run where any of the four conditions never groks within the budget counts as NOT passing (reported).
- Secondary (no claim alone): the same in raw steps; I_EU compared with the log noise band of the 5 ct14/ct restarts at
  that start (log max - log min); all main effects and two-way interactions of E, U, O, I (log scale, averaged over the
  other factors), at 0.5 and 0.8.
- Nov 19 (evening): v17 result (rule 21; notes/v17_rule21.md; all 192 runs, 0 failed). PRIMARY (E x U redundant on the
  log scale at 0.5, O and I off): 3/6 -> FAIL (tf runs -0.23 to -0.34; wd3 runs +0.39 to +0.87; all beyond the noise
  band). LIMITATION found only after the run: E alone already groks 200-300 steps after the cut, and evaluation is every
  100 steps, so T(E) and T(E+U) sit at the floor (200 vs 300 = 0.41 in log). The E x anything interactions mostly measure
  that floor, not mechanism. Raw-step I_EU is positive 6/6 but that is forced by the floor too (U can't save much once
  T is ~200). Main effects at 0.5 (log T): E -1.1 to -3.4 (3x to 30x faster); U, O, I each -0.05 to -0.63.
  POST HOC / EXPLORATORY (defined after seeing the data; not in rule 21): two-way interactions among U, O, I with E OFF.
  At 0.5: 16/18 negative (synergy: the SVD cuts together save more than their separate savings multiply to); U+O+I
  together vs none: log T down 0.42-2.25. At 0.8: 16/18 positive (redundant), but several 0.8 cells are also near the
  100-step floor. Any follow-up needs finer evaluation (every 10-20 steps) and its own rule.

## Nov 19 (night): rule 22 (v18, no-hindsight recipe on NEW seeds), fixed BEFORE any v18 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: can the rule-19 finding be used as a method, with K and the cut time read off during training, on seeds never seen?
- New base runs: p = 113, train 0.3, wd 1 and 3, seeds 3, 4, 5 (6 runs), same settings as the old base runs, evaluated and
  checkpointed every 100 steps, stopped 2000 steps after the grok.
- Calibration uses ONLY the 6 old base runs (wd 1 and 3, seeds 0-2); procedure in src/recipe_plan.py docstring:
  m[wd] = median (0.5 t_gen)/t_mem per wd; tau = median four/w_e at 0.5 t_gen; s* = median share of W_E's non-constant
  Fourier power in its top-K_key frequencies at 0.5 t_gen. (Preview from open_search.npz before writing this rule:
  m ~ 17.9 for wd 1 and ~10.4 for wd 3; tau ~ 0.192. s* needs torch and is computed by the calib step.)
- Two recipes (Rhea: both, each judged on its own): trigger tmem = cut at m[wd] x t_mem; trigger four = cut at the first
  checkpoint after t_mem where four/w_e >= tau. K = smallest K whose top-K W_E frequencies hold >= s* (Rhea: spectrum share).
- Conditions at each trigger: recipe (W_E Fourier projection, K), rand0 (random token projection of the same size,
  rescaled to the recipe's norm), restart (no cut). Fine-grained (Rhea): continuations evaluated every 10 steps.
- PRIMARIES (Rhea: both comparisons, equal weight), each: recipe groks sooner than the comparison by any amount in
  >= 4 of 6 new runs. Four primaries: {tmem, four} x {vs restart, vs rand0}. Ties are not sooner. A run whose trigger
  never fires counts as not passing.
- Reported, not pass/fail: where each cut landed as a fraction of the base run's grok (hindsight), the K chosen.
- Note: t_mem in the new runs has 100-step resolution (the old runs had finer early checkpoints).
- Nov 20: v18 result (rule 22; notes/v18_rule22.md; 6 new base runs + 36 continuations, 0 failed; calibration
  m[wd1] 17.90, m[wd3] 10.35, tau 0.192, s* 0.152). ALL FOUR PRIMARIES PASS:
  tmem vs restart 5/6 (median 9180 steps saved), tmem vs rand0 6/6 (2750), four vs restart 6/6 (5070), four vs rand0
  6/6 (1010). The one miss: wd3_s4 tmem cut landed AFTER the base run's grok (1.05; restart T = 0, K = 1). The four
  trigger always fired, at 0.43-0.64 of the grok; tmem landed at 0.18-1.05. Recipe groks 70-470 steps after the cut
  (10-step evaluation). K chosen 1-6. EXPLORATORY: the same seed picks overlapping frequencies at wd 1 and wd 3
  (s4: 8, 26, 54; s5: 41, 46, 47), so the frequency set seems set by the seed (init/data split), not by wd.
- Nov 21: src/filmstrip_fig.py and figures/filmstrip_zp113_s0.png were made by Claude in a separate chat (AI
  contribution; visual only, no new metric or claim; not yet checked in this chat). Uses base zp113_f03_tf_s0, ct16 we_svd
  and ct15b we_four checkpoints.
- Nov 21: related work found (read, not run): Mehendale & Chopra, arXiv 2610.35112, rank caps FROM INIT on the same
  1-layer architecture (p = 97) do not speed grokking, and capping W_E stops 15 of 20 capped runs (pooled over ranks)
  from grokking; "compression is a signature, not a cause". Hampton, Khan & Khan, arXiv 2611.03156: 2^4 factorial of
  geometric constraints (hard projection, readout normalization, logit scale, wd) plus Fourier-INITIALIZED embeddings,
  Z_113 1-layer transformer, ~768 vs ~37,350 epochs. Neither does mid-training one-shot edits, SVD/LASER cuts,
  random-subspace controls, or a no-hindsight trigger. Both must be cited and contrasted in the report.

## Nov 21: rule 23 (v19, basis-free W_E projection), fixed BEFORE any v19 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: can the directions that the rule-19/22 Fourier projection keeps be FOUND from the model and its training data,
with no Fourier knowledge? (The step from "hard-coded basis" toward something that could apply where the algebra is unknown.)
- Two selectors (Rhea), both using TRAINING pairs only, never test pairs; constant direction not forced:
  learn = a rank-k token-space projector Q Q^T (Q orthonormal, p x k), initialised at W_E's own top-k SVD directions,
          then 300 Adam steps (lr 0.01) on Q alone to minimise training cross-entropy of the model with W_E -> Q Q^T W_E
          (all other weights frozen, torch.func.functional_call);
  grad  = the top-k left singular directions of the training-loss gradient with respect to W_E's token rows at the
          checkpoint (one backward pass).
- Two rank rules (Rhea: both): k = 2K+1 (K = neuron-level key count; the Fourier projection's size); and auto = smallest
  k holding >= s* = 0.152 (rule 22's share) of the selector's own squared spectrum (singular values of W_E's token rows
  for learn, of the gradient for grad). [Rhea first chose "rank by training loss within a margin of uncut"; Claude
  pointed out that the Fourier projection itself drops training accuracy to ~0.06, so that rule would always pick full
  rank; Rhea then chose the s* rule.]
- 4 conditions (we_learn, we_learn_auto, we_grad, we_grad_auto) x the 6 old bases, start 0.5, prefix ct19, evaluated
  every 100 steps to match ct15/ct16. Comparisons reuse ct15 we_four, we_four_rand0 and the 5 restarts (ct/ct14).
- PRIMARY A (found structure): condition groks sooner than we_four_rand0 by any amount in >= 4/6.
- PRIMARY B (matches Fourier): |grok(condition) - grok(we_four)| <= the restart noise band at 0.5 in >= 4/6.
  Each primary is judged per condition (4 conditions, so 4 tries per primary; reported as such). Ties count for B, not A.
- Reported, not pass/fail: overlap of the kept subspace with the Fourier subspace (as rule 20), auto ranks chosen, the
  learned projector's training loss, training accuracy right after the cut, and vs restart / vs ct16 we_svd.
- Caveat written before running: a selector that minimises TRAINING loss on a memorised model may keep memorisation
  directions instead of the circuit; whether it does is part of what the test asks.
- Nov 21 (evening): v19 result (rule 23; notes/v19_rule23.md; 24/24 runs; two early failures from an MPS QR error were
  fixed (QR moved to CPU) and rerun; one duplicate launch killed, incomplete dirs moved to _to_delete). ALL FOUR
  CONDITIONS FAIL BOTH PRIMARIES. A (sooner than rand0): learn 3/6 (+2 ties), learn_auto 3/6, grad 0/6, grad_auto 0/6.
  B (within band of we_four): 1/6, 2/6, 1/6, 1/6. Typical order at 0.5: we_four < we_learn <= rand0 < we_grad < we_svd
  < restart. EXPLORATORY: the learned projector beats blind SVD 6/6 and its Fourier overlap (0.26-0.54 at 2K+1) is
  above SVD's (0.18-0.20) and the gradient's (0.14-0.38), so minimising training loss pulls the subspace toward the
  Fourier directions but not far enough; the gradient selector is no better than SVD. Auto ranks from W_E's SVD
  spectrum (3-4) and the gradient spectrum (2-3) are far below 2K+1 (7-9): the s* share rule does not transfer
  across spectra. Reading: in this setting the Fourier basis could not be recovered from training data by either
  selector; the no-hindsight recipe (rule 22) still needs the basis given.

## Nov 21 (night): rule 24 (v20, re-initialisation control), fixed BEFORE any v20 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: after the W_E Fourier cut, does the rest of the network already hold a circuit that the embedding was holding
back (a), or does a clean embedding simply make the task fast to learn from scratch (b)?
- Conditions at start 0.5 on the 6 old bases, prefix ct20, evaluated every 10 steps, budget >= 1.5 x base t_gen:
  we_four         the Fourier cut, rerun at 10-step evaluation (same code path as ct15);
  we_four_reinit  the Fourier cut, then EVERY other weight (attention, MLP, W_U, positions, biases) re-initialised from a
                  fresh init (seed+1000); only the projected W_E (and its '=' row) survives (Rhea: everything except W_E);
  reinit_only     the same re-initialisation with W_E left UNCUT (does the trained-but-uncut embedding help?);
  from scratch    the base run's own clean grok step (exists; no new run).
- T = clean grok step - cut step. Never grokking within the budget counts as T = infinity.
- PRIMARY (Rhea's prediction: the circuit was waiting): T(we_four_reinit) > 2 x T(we_four) in >= 4 of 6 runs -> PASS.
  A pass supports (a); a fail (re-init within a factor of 2) supports (b).
- Reported, not pass/fail: T(reinit_only) vs the from-scratch grok step (does the uncut embedding help at all);
  T(we_four_reinit) vs from scratch; the ratios per run.
- Related work read before running: Hampton, Khan & Khan (arXiv 2611.03156) grok fast from scratch with Fourier-
  INITIALISED embeddings, which makes (b) plausible a priori.
- Nov 22: v20 result (rule 24; notes/v20_rule24.md; 18/18 runs; v20_summary.py fixed after the run to read the old base
  runs' clean accuracy from laser.npz, no change to the rule). PRIMARY (T(we_four_reinit) > 2 x T(we_four)): 3/6 -> FAIL.
  Ratios: tf_s0 2.9, tf_s1 0.6, tf_s2 1.4, wd3_s0 never (plateaus at train 0.7 / clean 0.5 for the whole 1.5 x t_gen
  budget), wd3_s1 5.2, wd3_s2 1.3. Split result: in 3 runs a fresh network with only the projected W_E groks about as
  fast as the trained one (140-380 steps); in 3 it is much slower or stuck. EXPLORATORY (reported column): reinit_only
  (trained UNCUT W_E, everything else fresh) groks in 290-4560 steps vs 3805-20602 from scratch (4-43x faster, 6/6), so
  at 0.5 t_gen the embedding already carries most of what the from-scratch run spends its time on, even before the cut.
  Reading: the delay lives mainly in W_E; whether the downstream weights hold a "waiting" circuit is run-dependent
  (not settled); the wd3_s0 plateau (K = 3 frequencies, fresh rest, wd 3) is one run and untested further.
- Nov 22: Mac disk is at 100% (5.6 GB free); an earlier project's runs/ holds 91 GB. No further runs until space is freed.

## Nov 22: rule 25 (v21, repeated cuts), fixed BEFORE any v21 run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: is the one-shot cut special, or does re-applying the same cut during training help further ("LASER as a
training-time constraint", the after-memorisation cousin of Mehendale & Chopra's from-init rank caps)?
- Two conditions on the 6 old bases at start 0.5, prefix ct21, evaluation every 100 steps (to match the one-shot runs):
  wu_2K_rep500   W_U cut to rank 2K at the start and again every 500 steps (train.py --cut_every; the same SVD cut each
                 time; AdamW state untouched);
  we_four_rep50  W_E projected onto its top-K frequencies (recomputed each time) at the start and every 50 steps.
  [Rhea chose every 500 for both; Claude pointed out the one-shot W_E cut groks 170-300 steps after the cut, so a 500-
  step re-cut would first fire after the grok; Rhea chose every 50 for W_E, 500 for W_U.]
- Comparisons reuse the one-shot runs: wu_2K (ct_, rule 16), we_four (ct15, rule 19), the 5 restarts.
- PRIMARY (Rhea's prediction: repeating IS sooner): repeated groks sooner than its one-shot by any amount in >= 4 of 6,
  judged separately for the two conditions (two tries, reported as such).
- Reported, not pass/fail: beyond-noise-band counts; vs restart; for we_four_rep50 whether the chosen frequencies change
  across re-projections (printed by train.py each time); whether a run ever LOSES the grok after a re-cut (clean
  accuracy drops below 0.95 after first reaching it).
- Nov 22 (evening): v21 result (rule 25; notes/v21_rule25.md; 12/12 runs, 0 failed). wu_2K_rep500 vs one-shot wu_2K:
  sooner 6/6, beyond band 5/6 -> PASS (median ~1100 steps saved; still 1500-5500 steps slower than the one-shot W_E
  Fourier cut). we_four_rep50 vs one-shot we_four: sooner 2/6 (by 100 steps, = one evaluation; ties 4/6) -> FAIL.
  Reported: every W_U re-cut after the grok knocks clean accuracy back below 0.95 in 5/6 runs (the rank-2K cut is
  still lossy on the finished model, consistent with the check-in's "best rank above 2K"); the W_E re-projection never
  loses the grok and picks the SAME frequency set at all 25-31 re-projections in 6/6 runs (the one-shot projection is
  self-consistent: training does not drift off it).
- Nov 22: frequency-switch follow-up (EXPLORATORY; read from the ct15/ct15b we_four logs, nothing run). At the 0.5 cut
  the projection kept W_E's top-K frequencies [51, 41, 7] for wd3_s2 (base run's final keys [7, 9, 41]) and
  [51, 40, 7, 41] for tf_s2 (final keys [40, 41, 51, 54]). The post-cut key sets (freq_after_cut.md: [7, 41, 51] and
  [7, 40, 41]) are exactly the projected frequencies. So the "switch" was imposed by the cut: the model built its circuit
  on whatever the embedding was projected onto, not on the frequencies the uncut run would have ended with. (Rule 25:
  it then stays on that set through 25-31 re-projections.)

## Nov 22 (night): v22 queue, fixed BEFORE running. Decisions by Rhea ("lets do 1-4 right now"), wording by Claude
- (1) Rule 22 applied UNCHANGED to p = 97 (the three existing zp97_f03_tf_s0-2 base runs, wd 1): same calibration
  (m[wd 1] = 17.90, tau = 0.192, s* = 0.152, all from the p = 113 runs), same two triggers, same conditions, prefix ct22.
  Pass marks as rule 22 but over 3 runs: recipe sooner than restart / than rand0 in >= 2 of 3, per trigger. The only code
  change is reading p from the base run's config. Written out: notes/v22_rule22_p97.md.
- (2) EXPLORATORY, no rule: wd3_s0 re-init plateau follow-up (prefix ct20x): the same we_four_reinit with re-init seeds
  2000 and 3000, and with K = 4 instead of 3; budget 3 x t_gen. Descriptive only.
- (3) Rule 21 rerun UNCHANGED except evaluation every 10 steps (the 100-step floor problem) and start 0.5 only
  (96 runs), prefix ct23. Same primary, same pass mark. Written out: notes/v23_rule21_fine.md.
- Code: src/groups.py gains MultiplicativeGroup ('zpmul', Z_p^* under multiplication, n = p-1) for rule 26, unused here.

## Nov 22 (late): rules 26-28, fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude. Order chosen by Rhea: Barlow, 2-layer, multiplication
### Rule 26: Barlow-style neuron redundancy R (src/barlow_r.py; saved checkpoints of the 12 base runs; nothing trained)
- R = mean squared Pearson correlation between alive MLP neurons, as functions of (a, b) over all p^2 pairs (Barlow
  Twins' off-diagonal quantity; no key frequencies, no hindsight).
- Prediction (Rhea): R FALLS at the grok. Test, hold-out protocol as the open search: direction (R at reference < R at
  t_mem) AND timing (largest post-memorisation spike of the range-normalised |dR/dt|, spikes after 1.5 x t_mem, within
  NCK = 2 checkpoints of the grok) in >= 4 of the 6 HELD-OUT runs (wd 0.3, wd 3). Explore runs reported alongside.
- Caveat written before running: Nanda's solution puts same-frequency neurons in correlated groups, so R could rise.
### Rule 27: does the strongest finding persist to a 2-layer transformer? (v24 part 1, prefix ct27)
- 6 new base runs: --n_layers 2, otherwise identical (p = 113, train 0.3, wd 1 and 3, seeds 0-2, 40000 steps, checkpoint
  every 100, stop 2000 after the grok). Then rule 22 UNCHANGED: p = 113 1-layer calibration (m, tau, s*), both triggers,
  recipe / rand0 / restart, 10-step evaluation. PRIMARIES as rule 22: recipe sooner than restart and than rand0,
  >= 4 of 6, per trigger. If a 2-layer run never groks within 40000 steps it is reported and counts as not passing.
### Rule 28: multiplication, Z_113^* under x (112 tokens; group 'zpmul'), 1 layer (v24 part 2, prefix ct28)
- 6 new base runs as above with --group zpmul. Then the same recipe unchanged. Rhea's answer "1 and 2" is read as TWO
  predictions, both to be judged (Claude's reading; Rhea to correct if wrong):
  (1) the index-Fourier recipe does NOT find structure here: recipe sooner than rand0 in <= 2 of 6 (per trigger);
  (2) the projection still helps as a disruption: recipe sooner than restart in >= 4 of 6 (per trigger).
  Reasoning fixed in advance: Z_p^* is cyclic in the discrete log, not in the token index, so a Fourier basis over the
  index should be misaligned with the circuit; a rank-(2K+1) projection may still speed training the way random cuts did.
- Clean pairs are defined by the swap (b, a) as before (multiplication is commutative).
- Nov 22 (night): rule 26 result (notes/barlow_r.md, figures/barlow_r.png; 12 base runs). Prediction "R falls" is wrong in
  12/12: R RISES from ~0.022 at t_mem to 0.04-0.06 at the grok and 0.04-0.11 at the reference checkpoint. Held-out
  0/6 -> FAIL. Timing: in the wd 3 and wd 1 (p = 113) runs the largest spike lands within 2 checkpoints of the grok
  (5/6); in the wd 0.3 runs the largest spike is at 0.03-0.06 t_gen (early); at p = 97 at 0.5-0.7. The written-down
  caveat held: cleanup groups neurons by frequency, which RAISES their mutual correlation. R is a no-hindsight measure
  that moves with the grok at wd >= 1, in the opposite direction to the prediction; any use of it is now post hoc.
- Nov 22: run order changed by Rhea: barlow_r.py and run_v24.sh (rules 27-28) were started; run_v22.sh (p = 97 recipe,
  wd3_s0 plateau, 10-step factorial) has NOT run yet and is queued after v24.
- Nov 23: POST HOC note on rule 26 (Rhea asked whether the verdict was mislabelled; it was not). Had the prediction been
  "R rises", direction would hold 12/12 but the timing part would hold in 3/6 held-out runs (wd 3 yes, wd 0.3 no: largest
  jump at 0.03-0.06 t_gen), still a FAIL. Recorded for transparency only; the registered prediction stands as refuted.

## Nov 23: rules 29-31, fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
### Rule 29 (v29, prefix ct29): is W_E slow, or blocked? Per-matrix learning rate from start 0.5, no cut.
- Conditions (Rhea: "1 and 3"): we_lr10, we_lr3, we_lr0 (frozen) = W_E's learning rate x10, x3, x0 with every other weight
  at lr 1e-3; wu_lr10 = the same x10 on W_U (specificity control). AdamW couples decay to lr, so the scaled group's weight
  decay is divided by the same factor: the per-step decay lr x wd on that matrix is unchanged (frozen: no decay either).
  Evaluation every 100 steps; comparisons reuse the 5 restarts, we_four and we_four_rand0 (ct/ct14/ct15).
- PRIMARY A: we_lr10 groks sooner than restart in >= 4/6. PRIMARY B: we_lr0 groks LATER than restart (never within the
  budget counts as later) in >= 4/6. Prediction (Rhea): both pass = W_E is the slow part and the necessary part.
- Reported: we_lr3; wu_lr10 vs restart and vs we_lr10 (if W_U x10 helps as much, the effect is not specific to W_E);
  we_lr10 vs we_four.
### Rule 30 (same batch): the rule-18 shrink control for W_E.
- we_scale = W_E token rows multiplied by ||Fourier projection|| / ||W_E||: the Fourier cut's norm at full rank.
- PRIMARY: we_four sooner than we_scale in >= 4/6. Reported: we_scale vs restart.
### Rule 31 (src/postcut_trace.py, analysis only): what happens in the first 1000 steps after the cut.
- On the ct15b continuations (checkpoint every 100 steps) for we_four, we_four_rand0 and restart: four/w_u, effective
  rank of W_L, attention to a and b, share of alive neurons whose dominant 2-D Fourier mode is a key frequency, clean
  accuracy; and (we_four only) training loss and clean accuracy along the straight line in W_E from uncut to cut.
- Descriptive, no pass mark (Rhea chose all four traces). Written out: notes/postcut_trace.md, figures/postcut_trace.png.
- Nov 23: rule 20 ADDENDUM, fixed before running (added to the v29 batch; Claude proposed, Rhea asked for every
  reviewer-facing gap to be closed): we_svd_nm = the rank-(2K+1) SVD cut of W_E's token rows rescaled to the Fourier
  projection's norm, so it is norm-matched to we_four_rand0. Primary A of rule 20 is re-judged with it: we_svd_nm sooner
  than we_four_rand0 in >= 4/6 at start 0.5. The original rule 20 verdict stands as recorded; this only removes the
  norm confound noted on Nov 19.
- Nov 23: git snapshot committed (a378545); git lock files and _to_delete/ removed with Rhea's delete approval;
  .gitignore now excludes _to_delete/, smoke runs and notes/apple-notes-relevant.md (personal notes, not project record).
- Nov 23: v22/v24 results. (Mac crashed ~11:55 EST Nov 23: 44 ct23 runs aborted at Python start ("Abort trap: 6"),
  folders held only config.json; run_v22.sh relaunched after a restart and redid exactly those 44 with 0 failures.)
  (1) RULE 22 AT p = 97 (notes/v22_rule22_p97.md; ct22; 3 runs, pass >= 2 of 3 as fixed on Nov 22; the summary
  file's ">= 4 of 6 / incomplete" wording and "seeds 3-5" title are the reused script's defaults, not the rule):
  all four primaries 3/3 -> PASS. tmem vs restart median 13460 steps saved, vs rand0 8620; four vs restart 13210, vs
  rand0 8290. Recipe groks 370-480 steps after the cut (rand0 7640-9920; restart 10510-15170).
  (2) RULE 27, 2-LAYER (notes/v27_rule27_2layer.md; ct27; 1-layer calibration unchanged): all four primaries 6/6 ->
  PASS. Recipe groks 110-440 steps after the cut. The strongest finding persists to 2 layers.
  (3) RULE 28, MULTIPLICATION Z_113^* (notes/v28_rule28_mult.md; ct28). tmem trigger: prediction (1) "recipe NOT
  sooner than rand0" HOLDS (2/6 sooner; median -270 steps: rand0 is faster in the 3 wd 3 runs); prediction (2) "recipe
  sooner than restart" HOLDS (6/6, median 3510). four trigger: W_E's index-Fourier concentration never reached tau in
  6/6 runs, so neither primary can be judged; by rule 22's convention both count as not passing. The never-firing is
  itself consistent with the misalignment reasoning written before running. Recipe groks 930-13050 steps after the cut
  (vs 70-480 on addition).
  (4) RULE 21 AT 10-STEP EVALUATION (notes/v23_rule21_fine.md; ct23; 96 runs): PRIMARY 3/6 -> FAIL, same split as at
  100-step evaluation: wd 1 synergy (I_EU -0.25 to -0.43), wd 3 redundancy (+0.21 to +0.53), all beyond the log noise
  band. With the floor removed the split stands, so it is not an evaluation artifact. Main effect of E: log T -1.3 to
  -3.6. POST HOC (same definition as Nov 19): U, O, I pairwise interactions with E off, 16/18 negative (synergy) -
  the exploratory observation replicates on the fresh 10-step runs; still post hoc.
  (5) wd3_s0 re-init plateau, EXPLORATORY (ct20x): re-init seeds 2000 and 3000 with K = 3 also stall (max clean 0.42,
  0.79 over 3 x t_gen); with K = 4 the same re-init groks (T = 3240). The stall comes from keeping only 3 frequencies
  with a fresh downstream network, not from one unlucky re-init seed.
- Nov 23: POST HOC SYNTHESIS (Rhea asked for an interpretation ignoring the preset rules; nothing below is a registered
  result). Pattern read from existing runs (ct15/ct14/ct): steps from the cut to the clean grok for we_four are 200-400
  at EVERY start (0.25, 0.5, 0.8) in 6/6 runs, while the restart's T shrinks with the time remaining (700-13900) and
  rand0 cuts it by a fraction (200-9500). Reading: after the Fourier edit the rest of training takes a roughly constant
  few hundred steps, so the plateau's length is set almost entirely by W_E's frequency structure; the random projection
  only speeds the same slow process. Supporting: rule 24 reinit_only (trained W_E + fresh rest groks 4-43x faster than
  from scratch); the post-cut circuit uses exactly the projected frequencies (Nov 22) and stays on them (rule 25);
  2-layer and p = 97 show the same 110-480-step T; multiplication (misaligned basis) does not.

## Nov 23 (evening): rule 32 (v32), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question: the post hoc pattern of Nov 23, made confirmatory. Is the time from the W_E Fourier cut to the clean grok a
roughly constant few hundred steps, whenever in the plateau the cut is made, on seeds never used for this pattern?
- Bases: the rule-22 fresh seeds zp113_f03_{tf,wd3}_s3-5 (6 runs; checkpoint every 100 steps). Starts: checkpoint nearest
  0.25, 0.5 and 0.8 of each base run's clean grok step. K: rule 22's spectrum-share rule (s* = 0.152) on W_E at the cut
  (no hindsight). Conditions: we_four and restart at each start (36 runs, prefix ct32), evaluation every 10 steps.
- PRIMARY: T(we_four) < 600 steps at ALL THREE starts in >= 4 of 6 runs -> PASS (Rhea: absolute window, >= 4/6).
- Secondary: restart T shrinks strictly from 0.25 to 0.5 to 0.8 in how many runs (the contrast is shown, not assumed).
- Note: these seeds were used once in rule 22 (start chosen by trigger, not by fraction); the constancy pattern itself
  was noticed only on seeds 0-2.
- Code: src/const_plan.py, src/v32_summary.py, run_v32.sh.
- Nov 23: related work found (read, not run): Liu, Kitouni, Nolte, Michaud, Tegmark & Williams, "Towards Understanding
  Grokking: An Effective Theory of Representation Learning" (NeurIPS 2022, arXiv 2205.10343). Already argues that
  generalization comes from structured EMBEDDING representations, ties the grokking delay to the slowest mode of the
  embedding dynamics, and varies embedding vs decoder learning rate in a toy model (phase diagram: comprehension needs
  representation learning faster, but not too much faster, than the decoder; Fig. 6). Transformer (p = 53) part is
  analysis only (PCA circles); no mid-training projection, cut or reset of the embedding. CONSEQUENCE: the claim "the
  plateau is the embedding converging" is a version of their hypothesis and must be presented as a test/extension of it,
  not as new. Rule 29 (W_E lr x10 / frozen) is a transformer-scale causal version of their Fig. 6 manipulation; what
  remains new is the one-shot mid-training edit, the constant post-cut time (rule 32), the no-hindsight trigger, the
  LASER/random controls, and the transfer/boundary tests (p = 97, 2 layers, multiplication).
- Nov 23: further related work (read, not run; abstracts + partial full text via a fetch agent):
  * AlquBoj, AlQuabeh, Bojkovic, Nwadike & Inui, arXiv 2505.15624 (2025): "embeddings are central to grokking"; MLPs on
    modular arithmetic (p = 97); embedding rows get sparse updates (only when the token is in the batch) + weight decay;
    a separate embedding learning rate (Adam-LR, ratio 10) speeds generalization, frozen embeddings slow it - FROM STEP 0.
    => rule 29 is a transformer, mid-training replication of their manipulation, not a new idea; cite it in rule 29's
    write-up. (Our runs are full-batch, so the sparse-sampling argument applies only as "each row's gradient comes from
    the pairs containing that token", not batch sampling.)
  * Xu, Ni, Wang & Hu, "Let Me Grok for You" (GrokTransfer), ICLR 2025, arXiv 2504.13292: initialising the target's
    embedding from a weaker model that has started to generalize removes most of the delay (FNNs, 8-layer transformer).
    => rule 24's reinit_only finding (trained W_E + fresh rest groks 4-43x faster) is the same phenomenon within one model.
  * Howe, arXiv 2607.04333 (Jul 2026): same 1-layer setup (p = 97); auxiliary contrastive loss with the TRUE structure
    speeds grokking (up to 2.75x), wrong structure does not; "the grokking delay is, causally, the time to form the right
    representational structure". => close to our core claim and to the multiplication boundary result.
  * Yildirim, arXiv 2603.05228 (2026): spherical residual stream removes the plateau; Fourier-initialised embeddings add
    little beyond it. Minegishi, Iwasawa & Matsuo, arXiv 2310.19470: grokked lottery tickets ("good structure", not norm).
  NONE of these: mid-training one-shot projection of the embedding onto its own current frequencies; constant post-edit
  time across cut times (rule 32, pending); SVD/LASER vs random-subspace vs norm-matched comparison; a no-hindsight
  trigger and sizing rule transferred to unseen seeds, p = 97 and 2 layers; the edit choosing the final circuit's
  frequencies; the weight-decay-dependent interaction of embedding and readout edits.

## Nov 23 (night): rule 33 (analyses on saved checkpoints; no training), fixed BEFORE computing. Decisions by Rhea (Q&A with Claude), wording by Claude
- 33a (src/we_stat_vs_T.py), EXPLORATORY by Rhea's choice (no pass mark: "just see what happens"); definitions fixed
  now. Does one W_E statistic right after an intervention predict the time to grok across interventions? Statistic:
  four/w_e (primary) and the run's key-frequency share (hindsight), at the continuation's first checkpoint. Included:
  p = 113 1-layer continuations whose only step-0 change is to W_E (or none); excluded and counted: runs that changed
  another weight at the start, or whose intervention is not visible at step 0 (lr scaling, repeated cuts); deterministic
  duplicates counted once. Explore = prefixes ct, ct14, ct15, ct15b, ct16, ct17, ct19, ct20, ct23, ct29; held-out = ct32.
  Reported: Spearman rho(stat, T), within-condition rho, and rho(start fraction, T) as the confound.
- 33b (src/two_timescale_fig.py), descriptive: T after the cut vs cut time for we_four / rand0 / restart, seeds 0-2
  and 3-5 (rule 32 is the test; this is the figure).
- 33c (src/laser_timing.py): when does LASER's premise hold? Overlap of the top-(2K+1) SVD subspace of W_E and of W_U
  with the constant + final-key-frequency subspace, at every checkpoint of the 12 base runs. PREDICTION (Rhea): overlap
  < 0.5 at every checkpoint from t_mem to 0.9 t_gen AND > 0.5 at every checkpoint from 1.1 t_gen on; PASS per matrix in
  >= 4 of 6 held-out runs (wd 0.3, wd 3).
- Nov 24: v29 results (notes/v29_rule29_30.md; 36 runs, 0 failed) and rule 31 (notes/postcut_trace.md).
  RULE 29 A (W_E lr x10 sooner than restart): 4/6 -> PASS, but weak: beyond the noise band 2/6, median 350 steps saved
  (vs 4900 for the Fourier cut). RULE 29 B (W_E frozen later than restart): 6/6 -> PASS, strongly: frozen W_E NEVER
  groks within the budget in 6/6. Reported: W_U lr x10 helps MORE than W_E lr x10 (6/6 sooner than restart, median 1100;
  W_E x10 sooner than W_U x10 0/6). Reading: W_E's change is necessary (freezing it at 0.5 t_gen blocks the grok), but
  the plateau is not limited by W_E's learning rate; in this transformer, mid-training and full-batch, the AlquBoj et al.
  (2025) embedding-lr speedup is small and smaller than speeding the readout.
  RULE 30 (Fourier cut sooner than norm-matched full-rank shrink of W_E): 6/6, beyond band 6/6, median 4050 -> PASS.
  Shrink alone helps a little (5/6 vs restart, median 600).
  RULE 20 ADDENDUM (norm-matched SVD cut of W_E sooner than the random projection): 0/6 -> FAIL. With norm matched, SVD
  is still slower than random in 6/6 (median 1850 steps): the rule-20 result was not a norm artifact; SVD's top
  directions of W_E are worse than random ones during the plateau.
  RULE 31 (descriptive, medians over 6 bases, ct15b at 0.5): after the Fourier cut clean accuracy goes 0.04 -> 0.50
  (+100) -> 0.96 (+200); four/w_u rises steadily 0.20 -> 0.51 (+300) -> 0.79 (+1000) and W_L's effective rank falls
  49 -> 34 (+300) -> 14 (+1000), so the readout reorganises AFTER the embedding and keeps cleaning after the grok; the
  restart stays flat on all of these. Attention to a and b is ~1.0 throughout in every condition (not involved).
  Share of neurons dominated by a key frequency: 0.89 right after the Fourier cut (largely by construction), 0.44 for
  the restart; after the RANDOM projection it starts at 0.09 and is back to 0.76 within 100 steps, though accuracy only
  reaches 0.63 at +600: the key-frequency structure is quickly restored but generalization still takes hundreds of
  steps. Loss along the straight W_E line uncut -> cut rises from 0 to 8-10 (clean accuracy 0 -> 0.03-0.05): the cut
  is not a jump into a low-loss basin; training from a high-loss but well-structured point is fast.
- Nov 24: v32 / v33 results (0 failures; one duplicate v32 launch was killed and the shared run redone; the first v32
  run took ~2 h wall clock for ~1500 steps, apparently the Mac sleeping/throttled; result unaffected).
  RULE 32 (notes/v32_rule32.md): T(we_four) < 600 at all three starts in 5/6 -> PASS. Miss: tf_s5 at 0.8, T = 610.
  T(we_four) range 130-610 at starts 0.25/0.5/0.8; restart T shrinks strictly with later starts in 6/6 (650-21150).
  The post hoc two-timescale pattern from seeds 0-2 holds on fresh seeds. Figure: figures/two_timescale.png.
  RULE 33a (EXPLORATORY, no pass mark; notes/we_stat_vs_T.md, figures/we_stat_vs_T.png): Spearman rho(four/w_e after
  the intervention, T) = -0.64 on explore (138 runs, 12 conditions) and -0.87 on held-out (36 runs). Caveats read from
  the same table: (i) held-out has only two conditions (we_four, whose four/w_e is ~1.0 by construction, and restart),
  so most of its rho is the cut-vs-no-cut split; (ii) inside we_four rho is -0.16/-0.25 (T is already near-constant);
  (iii) inside the other conditions rho is -0.71 to -0.89 but those conditions vary start time, and rho(start fraction,
  T) = -0.40/-0.33, so start time is a partial confound; a partial correlation controlling start time was not computed.
  Supports "W_E's frequency concentration after an intervention tracks the time to grok across intervention types";
  does not establish it as the single cause.
  RULE 33c (notes/laser_timing.md, figures/laser_timing.png): FAIL for both matrices (W_E 3/6, W_U 1/6 held-out).
  The failing half is the plateau half: SVD's top-(2K+1) subspace already overlaps the final circuit subspace by
  0.5-0.88 at some checkpoint before 0.9 t_gen (W_U more than W_E). The post-grok half holds everywhere: overlap > 0.5
  at every checkpoint after 1.1 t_gen in 12/12 runs for W_E (min 0.71) and 12/12 for W_U (min 0.64). Reading: SVD's
  directions approach the circuit gradually through the plateau (rule 20 measured 0.11-0.38 at 0.5 t_gen for W_E), not
  in a step at the grok; LASER's premise holds after cleanup, and partly in the late plateau.

## Nov 24: rules 34-35 and the rule-33a confound check, fixed BEFORE running. Decisions by Rhea (Q&A with Claude), wording by Claude
- Rule 34 (freezing specificity, prefix ct34): W_U frozen from start 0.5 (lr x0, no decay; train.py --lr_scale w_u:0),
  6 old bases, eval every 100. PRIMARY (Rhea: freezing W_U still groks): groks within the budget in >= 4/6 -> PASS. A
  pass means rule 29 B's "frozen W_E never groks" is specific to W_E, not generic to freezing a matrix.
- Rule 35 (multiplication with the right basis, prefix ct35): Z_113^* is cyclic (generator 3); token a = 3^l(a). On the
  six rule-28 multiplication bases at start 0.5 (nearest checkpoint to 0.5 of the clean grok), 10-step evaluation:
  we_logfour = W_E onto constant + top-K_log frequencies over the discrete log l(a); we_logrand0 = constant + 2 K_log
  random directions rescaled to we_logfour's norm; we_four = the index-Fourier projection (K_idx). K per basis by rule
  22's s* share rule on that basis's spectrum. PRIMARY A: we_logfour sooner than we_logrand0 in >= 4/6. PRIMARY B:
  we_logfour sooner than we_four in >= 4/6 (Rhea: both).
- Rule 33a follow-up (EXPLORATORY, as 33a): partial Spearman rho(four/w_e, T | start fraction), and rho within each
  start fraction, on explore and held-out.
- Code: train.py modes logfourier / logrtok (+ perm_gen, log_order); cut_train_plan.py wu_lr0; src/mult_plan.py;
  src/v34_summary.py; we_stat_vs_T.py partial(); run_v34.sh. Old versions in scripts/old/*_pre_v34.py.
- Nov 24: v34 results (notes/v34_rule34_35.md; 24 runs, 0 failed).
  RULE 34 (freeze W_U from 0.5 still groks): 2/6 -> FAIL. W_U frozen never groks in all 3 wd 1 runs and in wd3_s2; the
  other two wd 3 runs grok late (13855 vs restart 6755; 6300 vs 3800). CORRECTION to the reading of rule 29 B: frozen
  W_E's "never" (6/6) is NOT specific to W_E; freezing the readout blocks the grok about as often (4/6). Rule 29 B shows
  W_E must keep changing, as must W_U; it does not single out the embedding. The embedding-specific evidence remains the
  edits (rules 19, 22, 24 reinit_only, 30, 32), not freezing.
  RULE 35 (multiplication, discrete-log Fourier): A (sooner than its matched random) 4/6 -> PASS; B (sooner than
  index-Fourier) 4/6 -> PASS. Where it works, T = 160-430 steps (addition-like); the two misses (tf_s2: 8710; wd3_s2:
  4450, both slower than random) are the same seed and the only runs where the s* rule picked K = 3 (log-frequencies
  {12, 44, 46} in both); the four successes had K = 4-5. EXPLORATORY: echoes the wd3_s0 re-init plateau, where K = 3
  stalled and K = 4 grokked. With rule 28 this makes the boundary two-sided: the wrong basis fails, the right basis works.
  RULE 33a follow-up (EXPLORATORY): partial Spearman rho(four/w_e, T | start fraction) = -0.57 explore, -0.86 held-out
  (raw -0.64 / -0.87); within start fraction: explore -0.60 (0.25), -0.61 (0.5), -0.32 (0.8), -0.09 (0.1, n = 6);
  held-out -0.96, -0.84, -0.77. Start time does not explain the relation; the held-out within-start values still mostly
  reflect the cut-vs-restart split (two conditions only).

## Nov 24: K check (v36, EXPLORATORY; Rhea asked whether "K = 3 traps the network" is chance). Outcome rule fixed BEFORE running
- Multiplication, log-Fourier projection at the same 0.5 checkpoints as rule 35, K forced: K = 4 on the two s2 runs
  that failed with K = 3 (tf_s2, wd3_s2); K = 3 on four runs that succeeded with K = 4-5 (tf_s0, tf_s1, wd3_s0,
  wd3_s1). 10-step evaluation, prefix ct36.
- Reading fixed now: "K matters" if BOTH s2 runs with K = 4 grok within 600 steps AND >= 3 of the 4 forced-K = 3 runs
  take more than 2 x their rule-35 T. "Seed/frequency-specific, not K" if the s2 runs stay slow (> 2000 steps) AND
  <= 1 of the 4 forced-K = 3 runs slows by 2x. Anything else: "mixed, unresolved". Descriptive, not a registered rule.
- Nov 24: K check result (v36, EXPLORATORY; notes/v36_kcheck.md; 6 runs, 0 failed). By the reading fixed beforehand:
  MIXED, UNRESOLVED. K = 4 rescued tf_s2 completely (8710 -> 380 steps) but not wd3_s2 (4450 -> 3740); forcing K = 3
  slowed 1 of 4 previously-fast runs by > 2x (tf_s0 430 -> 1160; the others 1.06-1.6x). The number of kept frequencies
  can matter in a given run, but "K = 3 traps the network" is not a general rule. Report as such.
- Nov 24: training-dynamics observation (EXPLORATORY, read from metrics.npz, no new runs): after every structure-
  guided cut the network RE-FITS the training set first and generalizes afterwards - a small memorize-then-generalize
  inside the post-cut window. Medians (range): Fourier cut ct32: train acc 0.07 at the cut, train >= 0.95 after 80 steps
  (50-130), clean test >= 0.95 after 230 (130-610), train first in 18/18 [CORRECTED Nov 24: the first one-off count
  missed one run because a file was being written; src/posthoc_checks.py section G is the reproducible version]; 2-layer ct27: 80 / 165, 6/6; p = 97 ct22:
  100 / 460, 3/3; multiplication log-Fourier ct35: 100 / 410, 6/6. The post-cut window is itself a miniature grok:
  ~80-100 steps to re-memorize, then ~100-400 steps to generalize.
- Logs and metrics: 1130 log files (16 MB) and 968 metrics.npz + config.json (15 MB) are kept on disk; logs/ and runs/
  are gitignored, so none of them are in the repository yet.
- Nov 24: src/posthoc_checks.py now regenerates every number first computed by a one-off command (sections A-H in
  notes/posthoc_checks.md; figure figures/remem_then_generalize.png). All match the logged values except the ct32 row of
  the re-memorisation table, corrected above (median 230 not 210 steps, n 18 not 17). Rhea's standard from here: no
  reported number without a saved script that produces it.
- Nov 24: training-dynamics scan (EXPLORATORY; src/dynamics_scan.py -> notes/dynamics_scan.md, figures/dynamics_scan.png;
  thresholds fixed in the script before its first run, matching an earlier project's scan's for comparability; no an earlier project's file
  read). 968 runs. (1) Late drops (final > 0.05 below a >= 0.95 peak): 4 runs, 3 of them 2-layer wd 3 RANDOM-projection
  continuations (ct27 rand0: 0.996 -> 0.627, 0.984 -> 0.895, 0.990 -> 0.906), plus one factorial cell. (2) Train-loss
  spikes (> 10x the previous 5 evaluations' median after fitting) are common; the 2-layer continuations are the most
  unstable (35/36 runs with spikes, median lowest train acc after fitting 0.665) vs 1-layer (median 0.99-1.00).
  (3) Test loss moves before accuracy: in the 1-layer wd >= 1 base runs (addition and multiplication) all-pairs test loss
  falls below half its peak at 0.72-0.92 of t_gen; at wd 0.3, 2-layer wd 1 and p = 97 it does so far earlier (0.07-0.58),
  so the loss curve shows progress well before accuracy there. Test-loss peak at 0.03-0.46 of t_gen.
  Caveat: old base runs saved only all-pairs test accuracy, so their t_gen here (all-pairs) differs slightly from the
  clean t_gen used in the rules.
- Nov 24: read Jeong, Kim & Hwang, "Grokking as a Subspace Search" (arXiv 2611.30116, Nov 23 2026; PDF supplied by Rhea)
  and Sager et al., "Grokking Can Be Steered" (arXiv 2611.19477). Jeong et al. overlap strongly with this project:
  the "right subspace" of the embedding is computed from the group's table (for Z_n: one Fourier frequency); restricting
  the embedding to it removes the delay (S5 median 64,050 -> 150 steps; transformers of 1-12 layers; 12 groups); a random
  subspace never fits; top-16 principal directions of a converged net grok then stall at 0.97; projected once at init
  groks; and (Sec. 5.4) a MID-TRAINING rotation of the embedding toward the right subspace at step 5k cuts the delay 2.2x,
  at 30k only 1.4x; pushing alignment below chance is undone within 1,400 steps; a small planted alignment on another tied
  block flips which block wins (cf. our finding that the cut chooses the circuit's frequencies). Their projector uses the
  group table (oracle); they call it an instrument, not an accelerator. NOT in Jeong et al.: a projection onto the
  embedding's OWN current top frequencies read from the weights (no oracle) with a live trigger and sizing rule; the
  near-constant post-edit time across cut times (they report diminishing returns of a partial rotation); the LASER/SVD
  vs norm-matched random comparison during the plateau; the specific Nanda transformer / Z_113 / Z_97 / 2-layer /
  discrete-log results; re-memorise-then-generalise inside the post-edit window; the weight-decay-dependent factorial
  interactions. Sager et al.: the learning rule (credit assignment + optimizer normalisation, incl. Adam) sets circuit
  size without changing the Fourier algorithm - relevant to the Adam caveat in rule 29 and to Barlow R (concentrated
  circuits = correlated neurons).
- Nov 24: layer explorer (visual tool, no new claims), Rhea's choices: base run zp113_f03_tf_s0 only; four stacked layers
  W_E, MLP neurons, logits (W_L), W_U, each in fixed axes taken from the final checkpoint's two strongest logit
  frequencies, with the share of each layer's variance those axes hold; side panels: train/clean accuracy and loss,
  four/w_e, SVD-circuit overlap (W_E, W_U), neuron key-frequency share, W_L effective rank, redundancy R; shareable page.
  Export: src/export_layers.py (torch, run on the Mac) -> explore/layers_zp113_f03_tf_s0.json. A similar viewer exists in
  an earlier project (built separately there); disclosed in both reports. No code was copied between the projects.

## Nov 24 (evening): rules 36-38 ("how much can we strip out"), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Rule 36 (DESCRIPTIVE, no predictions by Rhea's choice; prefix ct36; start 0.5; 6 old bases; 10-step evaluation; reference
  = ct20 we_four, the full Fourier cut at 10-step evaluation): after the W_E Fourier cut, (a) we_four_freezeE: the
  projected W_E frozen (lr x0, no decay), everything else trains; (b) we_four_readout: ONLY W_U and W_out (+ its bias)
  train, everything else frozen incl. the projected W_E; (c) we_four_uniattn: attention weights replaced by uniform causal
  averaging (value and output projections still train). Reported: T and T / T(we_four).
- Rule 37 (DESCRIPTIVE, no prediction): strip the edit. Partial projection W_E' = (1 - alpha) W_E + alpha P_K W_E with
  alpha 0.25 / 0.5 / 0.75 (alpha 1 = we_four), and the full projection with K = 1 and K = 2. Same starts and reference.
- Rule 38 (strip the data; prefix ct38): 6 new base runs, p = 113, wd 1, seeds 0-2, train fraction 0.2 and 0.15, otherwise
  as before. Rule 22's recipe UNCHANGED (p = 113, 0.3-fraction calibration: m = 17.9, tau = 0.192, s* = 0.152) at the tmem
  and four triggers, plus (Rhea) the MIDPOINT between the two triggers when both fire. Conditions recipe / rand0 / restart,
  10-step evaluation. PRIMARIES (Rhea): recipe sooner than restart and than rand0 in >= 4 of 6, per trigger (tmem, four);
  the midpoint is reported, not judged. A trigger that never fires counts as not passing. Whether the untouched base run
  ever groks within 40k steps is reported.
- Code: train.py --train_only, --uniform_attn, fourier partial (alpha as the 4th field); cut_train_plan.py "X CUT spec"
  conditions; recipe_plan.py RECIPE_MID + train fraction from the base config; v18_summary.py midpoint rows;
  src/v36_summary.py; run_v36.sh. Old versions in scripts/old/*_pre_v36 / _pre_v38.
- Layer-explorer export finished on the Mac: explore/layers_zp113_f03_tf_s0.json, 190 frames, 4.9 MB.
- Nov 25: v36b results (rules 36-38; 0 failures; notes/v36_rule36_37.md, notes/v38_rule38_lowdata.md).
  RULE 36 (descriptive): after the Fourier cut at 0.5, (a) FREEZING the projected W_E changes nothing or helps:
  T = 0.5-1.0 x T(we_four) in 6/6 (120-180 steps), so the edit itself is sufficient and W_E need not move afterwards;
  (b) training ONLY the readout (W_U, W_out) never groks in 6/6: the MLP input side / attention values must reorganise;
  (c) uniform attention: 0.8-1.5 x T(we_four) in 6/6 (190-260 steps): the attention pattern is not needed.
  RULE 37 (descriptive): partial projection shows a steep dose-response; alpha 0.25 -> 7.9-32x slower than the full
  projection (close to the restart), alpha 0.5 -> 5.6-28x, alpha 0.75 -> 3.3-16x, alpha 1 -> 1x. The speedup needs nearly
  all of the non-Fourier part removed, not a nudge (cf. Jeong et al.'s alignment threshold of 0.85-0.93). K = 1: 1.2-6.1x
  slower than the full K, K = 2: 0.9-4.6x; even one frequency beats the restart by 3-25x.
  RULE 38: primaries FAIL by the pass mark (tmem vs restart 3/6, vs rand0 3/6; four trigger fired in only 2/6 runs ->
  2/6, the other four count as not passing). By train fraction: at 20%, neither the untouched base run, the restart nor
  the random projection groks within the 40k-step budget in 3/3, while the tmem recipe groks in 3/3 (1780-2620 steps
  after the cut) and the four and midpoint cuts grok in 2/2 where they fired (3700-14040 steps). At 15%, the four trigger
  never fires and nothing groks within the budget, recipe included (0/3). Reading: with too little data the right
  embedding structure makes generalisation reachable within the budget where plain training does not reach it (20%);
  below that (15%) it is not enough. "Never" means within the budget only.

## Nov 25: rules 39-41 (causal tests), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude. All DESCRIPTIVE (no predictions, Rhea's choice)
- Literature checked first (Nov 25 entry above in chat; papers read Nov 21-24): the time swap within one run is not in
  GrokTransfer (cross-model, at init) or Jeong et al.; removal mid-training late in the plateau is not in Jeong et al.
  (they remove from the start, or rotate below chance at step 5k, which "was undone within 1,400 steps"); W_in-only
  training after the edit was not found.
- Rule 39 (swap): on each of the 6 old bases, (a) start at 0.25 with W_E replaced by the W_E of the checkpoint nearest
  0.9 t_gen; (b) start at 0.9 with W_E from the 0.25 checkpoint; plus fresh restarts at 0.25 and 0.9 for comparison.
- Rule 40 (remove): at 0.8, project the top-K frequencies (strongest at that checkpoint; K = neuron-level key count) OUT
  of W_E's token rows, keeping the constant and everything else; plus a fresh restart at 0.8.
- Rule 41 (locate): after the Fourier cut at 0.5, train only W_in (blocks.0.mlp_in weight and bias); everything else
  frozen, the projected W_E included. Reference: ct20 we_four.
- All prefix ct39, 10-step evaluation, budget >= 1.5 x t_gen. Code: train.py --we_from and mode fourout;
  cut_train_plan.py WEFROM / we_fourout / we_four_winonly; src/v39_summary.py; run_v39.sh. Written from the cloud
  workspace and copied to the Mac (command access to the Mac was down Nov 25); old versions in scripts/old/*_pre_v39.py.
- Nov 25 (logged here for completeness): rule 36-38 results are in the entry above this one.

## Nov 25: rule 42 (sharpness + straight-line mode connectivity; saved checkpoints only, no training), fixed BEFORE the real run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Why: Power et al. 2022 App. A.5 (grokking in flatter regions) is an alternative explanation the project had not tested;
  mode connectivity (Garipov et al. 2018) was suggested by the professor and TA.
- Measures (Rhea: "also Adam-preconditioned"): plain top Hessian eigenvalue lam_max of the training cross-entropy (HVP +
  Lanczos, float64, CPU) and the Hutchinson trace (30 probes). The Adam-preconditioned version is NOT possible: checkpoints
  hold model weights only (no optimizer state), so it falls back to lam_max + trace, as the Q&A option said.
- Runs (Rhea): the 6 old bases and their ct15b continuations at start 0.5 (we_four, we_four_rand0, restart).
- Test (Rhea: mechanism), as REVISED before the real run: per base PASS if lam_max(we_four) < lam_max(rand0) at E1 (first
  checkpoint after the cut with train loss <= 0.01) and at E2 (clean acc >= 0.95), and lam_max(we_four) < lam_max(restart)
  at E2. Overall PASS if >= 4/6 (Claude's default threshold, the project's usual).
- Why revised: the smoke test showed 'restart' is the UNCUT base continuing (train loss 3e-7 at the cut), so the original
  E1 (train acc >= 0.95) put restart at step 0 with lam_max ~0 and the test would fail trivially; low cross-entropy loss
  alone shrinks the Hessian (Cohen et al. 2021 App. C). Rhea chose "match on train loss". DISCLOSURE: before this change
  Claude saw smoke numbers for ONE base (tf_s0), not at the event checkpoints: right after the cut lam_max 196 (Fourier)
  vs 240 (rand0); at +200 steps 7.3 (Fourier, loss 0.018) vs 32 (rand0, loss 0.056).
- Exploratory (labelled so): traces every 200 steps to +1000; lam_max at ~30 checkpoints of each base run; straight-line
  interpolation between the base run's checkpoint nearest (its all-pairs grok + the continuation's post-grok offset) and the
  continuation's last checkpoint (loss barrier, min clean acc, key-frequency overlap of the two ends).
- Code: src/sharpness.py (written in the cloud workspace; smoke-tested there on tf_s0 with torch 2.15 CPU). Output:
  notes/sharpness.md, figures/sharpness.png, per-run cache runs/<r>/sharpness.npz (resumable).
- Nov 25, rules 39-41 RESULTS (descriptive, no predictions; src/v39_summary.py -> notes/v39_rule39_41.md; 'restart' = the
  uncut base continuing; ratios = T / T of the restart at the same time):
  - Rule 39 (swap): starting at 0.25 with the W_E from 0.9 reaches the clean grok in 0.29-0.37x the restart's time, 6/6
    bases. Starting at 0.9 with the W_E from 0.25 is slower, 1.17-1.43x, 6/6. The late W_E alone does not reproduce the
    late model: the 0.25 + late-W_E runs still take longer than the plain restart at 0.9 (e.g. tf_s0 3560 vs 1390), 6/6.
  - Rule 40 (remove the top-K frequencies of W_E at 0.8): does not block the grok in any base. tf (wd 1): slower,
    1.13-1.39x, 3/3. wd 3: not slower, 0.67-0.98x, 3/3. The split follows weight decay (as in rule 21); 3 bases per arm.
  - Rule 41 (after the Fourier cut at 0.5, train only W_in and its bias): never reaches the grok, 6/6 (we_four with all
    parameters trained: 170-280 steps). With rule 36 (readout-only: never), neither W_in alone nor the readout alone
    finishes the grok after the edit.
- Nov 25, rule 42 RESULTS (src/sharpness.py -> notes/sharpness.md, figures/sharpness.png):
  - PRE-REGISTERED TEST: 0/6 bases pass -> FAIL. Every base fails the E2 comparison with the restart: the restart (uncut
    base continuing) reaches the clean grok at train loss ~0 and lam_max 0.000-0.037, while the Fourier-cut runs grok at
    train loss 0.004-0.064 and lam_max 1.5-25. The loss confound that the E1 revision removed is still present at E2.
  - EXPLORATORY breakdown (not the tested result): at the loss-matched E1 (train loss <= 0.01) the Fourier cut has a lower
    lam_max than rand0 in 4/6 bases (all 3 tf; wd3_s1), higher in wd3_s0 (2.45 vs 2.07) and wd3_s2 (4.55 vs 1.62).
    In the wd 3 Fourier runs E2 comes BEFORE E1: they grok (clean acc >= 0.95) at +200 steps, before train loss falls to 0.01.
  - EXPLORATORY, base runs: lam_max rises to ~13-29 during memorisation (steps 100-300), then falls with train loss and is
    ~0 (< 0.01) from about step 1500, thousands of steps before the grok. In this setup lam_max mostly tracks the training
    loss level; "flat before grokking" holds trivially here and does not single out the grok. Two late spikes in base runs
    (tf_s1 step 40000: lam_max 50.5, loss 0.0014; tf_s2 step 21020: 0.93) coincide with nonzero train loss.
  - EXPLORATORY, straight-line mode connectivity (18 lines; the 6 restart lines are a sanity check, since the restart is
    the same uncut trajectory: barrier <= 0.006 in 6/6). For the 12 edited lines (we_four, rand0): barrier > 1 in 4 lines
    (tf_s0 we_four 1.59, wd3_s1 we_four 1.55 and rand0 1.41, wd3_s2 we_four 1.17); these 4 are exactly the 4 lines whose two
    ends share <= 2/3 of their key frequencies. Lines with key overlap 1.00 have barrier <= 0.37 (wd3_s0 we_four 0.37,
    rand0 0.26; others <= 0.009); overlap 0.75 lines <= 0.12. Post hoc pattern, 12 lines; the ends also differ in training
    length and weight norm (e.g. tf_s0: base step 19010 vs cut run 10434).

## Nov 25: rule 43 (mode-connectivity replication on fresh seeds; saved checkpoints only, no training), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Why: rule 42 (seeds 0-2, exploratory, post hoc) found that the 4 edited lines with a loss barrier > 1 were exactly the 4
  whose ends shared <= 2/3 of their key frequencies; overlap >= 0.75 lines had barrier <= 0.37. This tests it on new seeds.
- Lines (Rhea: all 3 starts): fresh bases tf_s3-5 and wd3_s3-5, rule-32 continuations ct32_<base>_f{0.25,0.5,0.8}.
  CORRECTION to the Q&A option text: ct32 has no rand0 runs (rule 32 ran we_four and restart only), so there are 18 edited
  (we_four) lines, not 36. Restart lines are a sanity check only. Endpoints as in rule 42.
- Keys: definition-B ranking; K = definition-B count at the base endpoint, computed in the script (seeds 3-5 are not in
  notes/key_check.md); overlap = shared / K.
- Prediction (Rhea: threshold 0.5): a line follows it if (overlap <= 2/3 and barrier > 0.5) or (overlap > 2/3 and
  barrier <= 0.5). ("> 2/3" rather than ">= 0.75" so that no overlap value falls in a gap; identical for K <= 6.)
- Pass mark (Rhea): PASS if >= 80% of the edited lines follow it AND >= 3 edited lines have overlap <= 2/3; fewer than 3
  low-overlap lines -> INCONCLUSIVE; otherwise FAIL.
- Exploratory (Rhea: report norm ratio): ||W_cont|| / ||W_base|| per line and its Spearman correlation with the barrier,
  next to overlap vs barrier.
- Code: src/mode_conn.py (smoke-tested in the cloud workspace on tf_s0 / ct15b with only two base checkpoints, so the
  smoke numbers are meaningless and were not used). Output: notes/mode_conn.md, figures/mode_conn.png.
- Nov 25, rule 43 RESULTS (src/mode_conn.py -> notes/mode_conn.md, figures/mode_conn.png):
  - PRE-REGISTERED TEST: 15/18 edited lines follow the prediction (83%, mark 80%); 7 low-overlap lines -> PASS. Narrow:
    one more miss (14/18 = 78%) would have been a FAIL.
  - Low overlap (<= 2/3), 7 lines: 5 have barrier > 0.5 (0.74-2.11). The 2 misses are tf_s3 at 0.5 and 0.8 (barriers 0.17,
    0.11), both ending with keys [11, 23, 29] vs base [11, 29, 41]: one frequency swapped, which with K = 3 already counts as
    overlap 0.67. High overlap (> 2/3), 11 lines: 10 have barrier <= 0.5; miss wd3_s4 at 0.25 (overlap 1.00, barrier 0.58).
  - EXPLORATORY (Spearman over the 18 edited lines): key overlap vs barrier -0.56; norm ratio vs barrier +0.15; overlap vs
    norm ratio +0.24. The weight-norm difference between the ends does not account for the barrier.
  - Sanity checks: restart lines max barrier 0.126 (tf_s4 at 0.5; seeds 0-2: <= 0.006). One restart line (wd3_s4 at 0.8)
    shows key overlap 0.67 with barrier 0.0004, so the key-set estimate itself can flip one frequency at the margin.
  - Caveats: the 18 lines come from 6 bases (3 cut times each), so they are not independent; ends differ in training length.

## Nov 26: rules 44-45 (scale), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Source of the ideas (disclosed): an earlier project's width runs (notes/representations-widths.md there: steps to
  50% test accuracy 20,112 / 8,560 / 4,614 / 3,513 at d_model 128 / 256 / 512 / 1024, one seed each) and its archived
  Pythia behaviour measurements. Neither project's runs, code or results are used here; both reports disclose this.
- Rule 44 (width): the rule-22 recipe UNCHANGED (Rhea: calibration from width 128 kept: m[wd 1] = 17.897, tau = 0.1920,
  s* = 0.1522) on new base runs zp113_f03_tf_d{256,512}_s{6,7,8} (d_mlp = 4 x d_model, 4 heads, p = 113, wd 1,
  train_frac 0.3, checkpoint every 100 steps, stop 2000 steps after the all-pairs grok). Conditions at each trigger
  (tmem, four): recipe, rand0, restart; prefix ct44.
  PASS (Rhea: "beats both controls"): at EACH width, for BOTH triggers and against BOTH rand0 and restart, the recipe
  reaches the clean grok sooner in >= 2 of 3 seeds (8 cells, all must hold). A trigger that never fires counts as not
  sooner. Speedup ratios T(recipe) / T(restart) and the cut time as a fraction of the base grok are reported, not tested.
  Code: run_v44.sh, src/v44_summary.py (recipe_plan.py unchanged, via RECIPE_NEW / RECIPE_PREFIX).
- Rule 45 (Pythia, DESCRIPTIVE, no prediction - Rhea: "a first try"): Pythia-160m at steps 1k, 4k, 8k, 16k, 33k, 66k,
  100k, 143k; no training. Edit the input-embedding rows of the number tokens ' 0'..' 98': project onto constant +
  periods 2, 5, 10 (6 directions) vs a norm-matched random 6-dim projection (3 draws) vs rank-6 SVD; measure two-shot
  addition accuracy on all 2,500 pairs a, b in 0..49 (among the 99 answers, and over the full vocabulary). Also the
  share of the number embeddings' energy in the periodic subspace. Known already: periods 2/5/10 in number embeddings
  (Zhou et al. 2024; Convergent Evolution 2026). The projection removes magnitude information, so a drop in accuracy
  is expected and is not evidence against the periodic part. Code: src/pythia_edit.py (logic tested in the cloud on a
  tiny random GPT-NeoX with a stub tokenizer; the real model and tokenizer only run on the Mac).
- Rule 44 RESULT (Nov 27; notes/v44_rule44_width.md, src/v44_summary.py): **PASS**, 8/8 cells. Recipe sooner than rand0
  3/3 in every cell; sooner than restart 3/3 in 7 cells and 2/3 in one (width 512, tmem trigger). The miss is
  zp113_f03_tf_d512_s7: its base run grokked at 4600, before the tmem cut at 5400 (cut / base grok 1.17; restart T = 0),
  so that comparison is degenerate rather than a slower recipe. The recipe was not re-tuned for width. Reported, not
  tested: T(recipe) / T(restart) 0.06-0.10 at both widths; cut at 0.55-0.76 of the base grok. One continuation
  (ct44_..._d512_s8_four_restart) was rerun on Nov 27 after an iCloud read timeout killed the first attempt.
- Rule 45 RESULT (Nov 27; notes/pythia_edit.md, figures/pythia_edit.png, runs_pythia/pythia_edit.csv; descriptive, no
  prediction). FLOOR EFFECT: unedited Pythia-160m barely does two-shot addition here: acc among the 99 answers is at most
  0.031 (chance 1/99 = 0.010), and 0.000-0.022 over the full vocabulary. So the edit comparison is uninformative: the
  fourier (0.010-0.018), svd (0.008-0.015) and rand (0.001-0.008) edits all sit near chance at every checkpoint after
  step 1000. Reported as a null, not as evidence for or against the periodic part.
  Measurement that is informative: the share of the centred number-embedding energy in the periods-2/5/10 subspace goes
  from 0.061 at step 1000 (random 5-dim subspace: 0.051) to 0.131 by step 8000, then eases to 0.121 at 143000, i.e.
  about 2.4x the random share. This matches the known periodic structure (Zhou et al. 2024); not a new finding.

## Nov 27: rule 46 (v46, wrong-frequency control), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question (from notes/review_nov27.md point 7): does the W_E Fourier edit need W_E's OWN top frequencies, or does a
projection onto ANY K Fourier frequencies work as well? (The circuit forms on whatever frequencies the edit keeps.)
- Bases (Rhea): the fresh seeds zp113_f03_{tf,wd3}_s3-5. Starts (Rhea): 0.25, 0.5 and 0.8 of the base run's clean grok,
  same checkpoints, K (s* share rule), budget and 10-step evaluation as rule 32, so ct32 we_four and ct32 restart are
  the comparisons (no reruns).
- Condition we_fwrong<r>, r = 0, 1, 2 (Rhea: random non-top, 3 draws): W_E's token rows projected onto the constant +
  cos/sin of K frequencies drawn at random (draw seed r) from those NOT among W_E's top K at the cut, rescaled to the
  Frobenius norm of the real Fourier projection; '=' row untouched. 54 runs, prefix ct46.
- DESCRIPTIVE, no prediction (Rhea's choice). Reported (src/v46_summary.py): T per draw, mean over draws, draws that
  grok, mean / T(we_four), the frequencies kept; counts per start of bases where the wrong-frequency mean T < 600 (rule
  32's window), slower than we_four, sooner than restart. No pass mark; no condition, start or metric added after.
- Code: train.py mode fwrong (old version scripts/old/train_pre_v46.py; checked in the cloud at p = 31: kept frequencies
  disjoint from the top K, norm equal to the real projection's, '=' row unchanged), src/wrongfreq_plan.py,
  src/v46_summary.py, run_v46.sh.
- Rule 46 RESULT (Nov 27; notes/v46_rule46_wrongfreq.md; 54/54 runs, 0 failed; descriptive, no prediction). A projection
  onto K WRONG Fourier frequencies (none of W_E's top K) still groks in 54/54 runs, 170-960 steps after the cut (mean of
  3 draws 197-793), vs the restart's 650-21150. It is slower than the projection onto W_E's own top frequencies in 17/18
  base x start cells (mean / we_four 0.87-2.05, median 1.55; the exception is tf_s5 at 0.8, 0.87). Mean T < 600 in 4/6
  (0.25), 4/6 (0.5), 6/6 (0.8). Reading: most of the edit's effect comes from projecting onto SOME Fourier frequencies;
  using W_E's own top frequencies adds a consistent ~1.5x on top. This narrows the "reads its own frequencies" part of the
  contribution (review point 7). POST HOC comparison, different runs, not part of rule 46: on seeds 0-2 at 0.5 the
  norm-matched random token projection took 300-5300 steps (rule 19), so a wrong Fourier basis looks much closer to the
  real edit than to a random subspace; ct32 has no rand0 at these starts, so this is not a matched comparison.

## Nov 27: corrections and limitations from the independent review (a fresh Claude agent with no chat context, read-only copy of notes/ and src/; each item below re-checked by Claude against the cited table before logging)
- CORRECTION (rule 24 reading, Nov 22/23 entries): reinit_only vs from scratch is 4.3-35x faster (17897/4150 to
  14637/420; notes/v20_rule24.md), not "4-43x". Note the two quantities differ (steps after a cut at 0.5 vs absolute
  grok step from init).
- CORRECTION (rule 37, Nov 25 entry): "even one frequency beats the restart by 3-25x" is wrong. From
  notes/v36_rule36_37.md, restart / K = 1 is 5.4-9.1x (K = 2: 4.6-17.9x; wd3_s1 K2 0.9x of we_four). The restart column
  there is 100-step evaluation, the others 10-step.
- CORRECTION (rule 23, Nov 21 entry): the SVD subspace's Fourier overlap at 0.5 is 0.14-0.38 (notes/v16_rule20.md), not
  "0.18-0.20". The learned projector's overlap is still above SVD's in each base.
- LIMITATION (rules 19, 20 addendum, 22, 27, 29, 30, 38, 44, p = 97): the random control rand0 = w_e:K:rtok:0 uses
  generator seed 0 for EVERY base (train.py rtok branch; cut_train_plan.py, recipe_plan.py), so all bases with the same
  K and p get the SAME random token subspace. "6/6 sooner than rand0" samples the control's subspace variance only once
  per K value, not once per base. Report as "one fixed random draw".
- LIMITATION (rules 22, 44): two "recipe sooner than rand0" cells are counted although the tmem cut came after the base
  run's own grok (rule 22 wd3_s4: 70 vs 110; rule 44 d512_s7: 40 vs 50); those comparisons are degenerate.
- LIMITATION (rule 32): seeds 3-5 had already been cut at 0.43-0.64 of the grok in rule 22 (T 140-360 at the four
  trigger), so only the 0.25 and 0.8 cells were new information; K also differs by start (5-6 at 0.25, 2-3 at 0.8).
- LIMITATION (rule 46): no rand0 at the ct32 checkpoints, and the post-cut circuit was not checked (does it use the wrong
  frequencies or regrow the original ones?). Draw sets repeat across bases with the same K pool.
- LIMITATION (all rules): T is the FIRST evaluation >= 0.95 clean accuracy; staying above it is not required (relevant
  for the unstable 2-layer runs).
- Review verified ~30 RESULT numbers against their tables (rules 19, 22, 25, 29, 30, 32, 34-40, 44, 46, p = 97); all
  others matched. No code bug changing a headline number was found (checked: fourier/rtok/fwrong/fscale, clean-pair
  index, T and 'never' handling in v18/v32/v44/v46 summaries, no test data in triggers).

## Nov 27 (night): rule 47 (closing two review gaps), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- 47a (random control done properly; prefix ct47): at the rule-32/46 checkpoints (fresh seeds 3-5; starts 0.25, 0.5, 0.8;
  same K, budget, 10-step evaluation), W_E's token rows projected onto the constant + 2K random token directions,
  norm-matched to the Fourier projection (train.py rtok, unchanged), 3 draws per base (Rhea) with draw seed
  100 i + 10 s + r (i = 0 wd 1, 1 wd 3; s = base seed; r = 0-2) so NO two bases share a subspace (fixes the shared seed-0
  limitation of earlier rand0). 54 runs. DESCRIPTIVE, no prediction (Rhea). Reported (src/v47_summary.py): T for we_four,
  wrong-frequency Fourier (ct46 mean), random (mean of 3 and each draw), restart; counts per start of bases where random
  is slower than wrong-Fourier, slower than we_four, sooner than restart.
- 47b (analysis only; src/freq47.py): at the last checkpoint of every ct46 continuation (and ct32 we_four as reference),
  the neuron-level definition-B key set (Rhea; as rule 43; uses clean test accuracy, hindsight, analysis only) compared
  with W (frequencies kept by the edit) and O (W_E's original top K at the cut), both from the run logs. Reported: share of
  the final keys in W, in O, in neither; medians per condition and start. DESCRIPTIVE.
- No condition, start or metric added after seeing results. Code: src/rand47_plan.py, src/v47_summary.py, src/freq47.py,
  run_v47.sh (47b first, ~minutes; then 47a).
- Rule 47b RESULT (Nov 27; notes/freq47.md; 72 continuations; descriptive). Share of the final neuron-level keys that are
  the edit's kept frequencies W / the original top K O / neither (medians): we_four 1.00 / 1.00 / 0.00 at every start
  (reference, W = O). Wrong-frequency edit: start 0.25 1.00 / 0.00 / 0.00, start 0.5 1.00 / 0.00 / 0.00 (n = 18 each):
  the finished circuit is built on the injected wrong frequencies. Start 0.8: 0.50 / 0.50 / 0.00 (n = 18): about half of
  the keys are original frequencies that came back. Final keys are never outside W and O. Reading: early and mid-plateau
  the edit decides the circuit's frequencies; late in the plateau the rest of the network has committed enough to the
  original frequencies that they partly return. A boundary, not a clean switch.
- Nov 27: check prompted by an external review (pasted by Rhea): train.py --stop_after_grok triggers on ALL-pairs test acc
  >= 0.99 while T uses clean acc >= 0.95. Checked every ct* run with clean accuracy saved: 0 runs stopped before the end of
  their budget without reaching clean >= 0.95, so no T was cut short by the stopping rule.
- Rule 47a RESULT (Nov 28; notes/v47_rule47a_rand.md; 54/54 runs, 0 failed; descriptive). Norm-matched random token
  projection with a DIFFERENT subspace per base and draw, at the rule-32/46 checkpoints. Random still groks sooner than
  the restart in 18/18 cells, but is much slower than any Fourier projection early in the plateau: mean T random / mean T
  wrong-frequency Fourier = 1.95-20.6 at start 0.25 (random slower 6/6), 1.01-12.3 at 0.5 (6/6), 0.81-2.58 at 0.8
  (slower 4/6). Random T ranges: 350-14160 (0.25), 220-9510 (0.5), 150-1550 (0.8), vs we_four 130-610 and wrong
  Fourier 197-793. Draws within a base agree closely (e.g. tf_s3 0.25: 12510, 13950, 12590), so the fixed-seed limitation
  of the old rand0 did not hide large draw-to-draw variance here. Reading: a Fourier basis (any frequencies) is what ends
  the plateau quickly; a random subspace of the same size and norm helps only partly, except late (0.8) or in some wd 3
  bases where all edits are near the floor. "Random directions collapse the plateau" is NOT supported.

## Nov 30: rule 48 (EXPLORATORY J-lens lead; saved checkpoints only, no training), fixed BEFORE computing. Decisions by Rhea (Q&A with Claude), wording by Claude
Question (from Rhea's J-space class presentation): do the 2-layer models have a "readable" subspace in the middle of the
network in the sense of Gurnee et al. 2026's J-lens, how does it develop over training, and does the W_E edit change it?
- Models (Rhea): the 6 two-layer base runs zp113_f03_L2_{tf,wd3}_s0-2 (every saved checkpoint), plus the rule-27
  continuations ct27_<base>_{tmem,four}_{recipe,restart} (their first and last checkpoints; first = right after the edit).
- J-lens (simplified): h = residual stream at the '=' position after block 0 (input to block 1). For answer c,
  v_c = mean over inputs x of d logit_c(x) / d h(x) (perturbing h at '=' only). Inputs: a fixed random 3000 of the p^2
  pairs (seed 0). V = [v_c] centred over c (a shift common to all logits does not change predictions). J-span(r) = the
  top-r right singular directions of V. Simplification stated: the paper uses sparse non-negative combinations (a union
  of cones); this uses a linear span.
- Measures (Rhea: both), descriptive (Rhea: no prediction), r = 2K (K by rule 22's s* rule on W_E at the run's last
  checkpoint) and r in {2, 4, 8, 16, 32} (Rhea):
  (a) share(r) = variance of h (over the 3000 inputs, centred) inside J-span(r) / total, vs the mean over 5 random r-dim
      subspaces; over training for the bases, and first/last checkpoint for the continuations.
  (b) removal at the last checkpoint: mean-ablate h along J-span(r) (h -> h - P(h - mean h)) and report clean test accuracy,
      vs mean-ablating 5 random r-dim subspaces.
- Reported: per run tables, the step where share(2K) first exceeds 2x its random baseline relative to the clean grok,
  and a figure. Labelled EXPLORATORY; no pass mark; nothing added after seeing results.
- Code: src/jlens48.py -> notes/jlens48.md, figures/jlens48.png, runs/<run>/jlens48.npz.
- Rule 48 RESULT (Nov 30; notes/jlens48.md, figures/jlens48.png; EXPLORATORY, descriptive; 6 bases + 24 continuations).
  K by the s* rule was 1 in every 2-layer run, so r = 2K = 2 (the r sweep 2-32 gives the same picture).
  Bases: the J-lens span holds more of the block-1 input's variance than random near the grok (0.05-0.19 vs 0.013-0.019);
  it first exceeds 2x random at 0.78-0.90 of the grok in 4/6 and from step 100 in 2/6 (tf_s1, wd3_s1), so there is no
  consistent "onset". Removing it barely hurts the trained base models: clean acc 0.92-1.00 at r = 2 and >= 0.79 even at
  r = 32 (random removal 0.99-1.00): the readable directions are not necessary there.
  Continuations: right after the edit the share is at chance (0.011-0.035 vs 0.011-0.019) for recipe and restart alike, so
  the edit does not put structure into this subspace directly. At the end (1000 steps after each run's grok), recipe runs
  have a larger share than their restart in 11/12 (0.135-0.601 vs 0.022-0.155) and removing the span hurts them more in
  12/12 (clean acc 0.26-0.99 vs 0.98-1.00; random removal 1.00). Counts computed after seeing the table (post hoc).
  Reading (exploratory): edited models end with a compact, readable mid-layer subspace that their computation depends on;
  normally trained models spread the same readout over redundant directions. Caveats: linear span, not the paper's
  sparse cones; J-lens averaged over inputs; edited runs have spent far fewer total steps training than restarts; K = 1
  is a consequence of the s* threshold. A lead for future work, not a result of the report.

## Nov 30: rules 49-50 (closing the two items deferred on Nov 11), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Rule 49 (composite modulus; the Nov 11 rule-8 control): base runs zp111_f03_tf_s0-2 (n = 111 = 3 x 37) and
  zp115_f03_tf_s0-2 (n = 115 = 5 x 23), wd 1, train fraction 0.3, otherwise the rule-22/44 base settings (40k steps,
  eval and checkpoint every 100, stop 2000 after the grok). Then rule 22's recipe UNCHANGED (p = 113 calibration; both
  triggers; recipe / rand0 / restart; 10-step evaluation; prefix ct49) (Rhea: bases + recipe). DESCRIPTIVE (Rhea).
  Reported (src/v49_summary.py): t_mem, clean grok, K, W_E's top-K frequencies at the last checkpoint and which share a
  factor with n, and T per condition and trigger. The old LASER Q1-Q4 analyses are NOT rerun (Rhea). rand0 keeps the
  fixed seed 0 (as rules 22/44; limitation known).
- Rule 50 (per-matrix weight decay; the Nov 11 deferred causal test of the nuclear-norm account): from scratch, p = 113,
  wd 1, seeds 0-2: wdUO = decay ONLY on W_U and W_out (weights; 0 on everything else); wdxUO = decay on every parameter
  EXCEPT W_U and W_out (Rhea: both). Reference: wdall = decay everywhere, rerun with the same code (the old bases did not
  save clean accuracy). train.py --wd_mats / --wd_mode (checked in the cloud: decayed parameter counts as intended).
  DESCRIPTIVE (Rhea). Reported (src/v50_summary.py): t_mem, clean grok (never within 40k reported), final accuracies,
  effective rank and norm of W_L = W_U W_out at the last checkpoint.
- Code: run_v49.sh (rule 50 summary written before the ct49 continuations start), src/v49_summary.py, src/v50_summary.py,
  train.py (old version scripts/old/train_pre_v49.py). No condition or metric added after seeing results.
- Rule 50 RESULT (Dec 1; notes/v50_rule50_wd.md; 9 runs, 0 failed; descriptive). Within the 40k-step budget, ONLY the
  wd-everywhere reference groks (clean grok 16000-21900, 3/3). Decay only on W_U and W_out: never (3/3); memorises late
  (t_mem 1200-6000 vs 400-500), final clean acc 0.000, W_L = W_U W_out ends with tiny norm (0.7-0.9) but HIGH effective
  rank (54.5-61.1 vs 8.6-14.0 with decay everywhere). Decay on everything except W_U and W_out: never (3/3); W_L norm
  2369-2603, effective rank 55.6-58.0. Reading: the nuclear-norm account (decay on the factors W_U, W_out pushes W_L to
  low rank, which does the cleanup) is NOT supported in this form: decaying the two factors alone shrinks W_L's norm but
  does not make it low rank or produce a grok. Possible reason (hypothesis, untested): with no LayerNorm, scale can move
  from decayed to undecayed matrices. "Never" means within 40k steps only.
- Rule 49 RESULT (Dec 1; notes/v49_rule49_composite.md; 6 bases + 36 continuations, 0 failed; descriptive). All six
  composite-modulus bases grok (clean grok 12400-17400 at n = 111, 11800-19300 at n = 115). K by the s* rule = 1 in all
  six; the top W_E frequency shares a factor with n in 2/6 (24 with 111 = 3 x 37; 30 with 115 = 5 x 23), about the share
  of frequencies that do (19/55 for 111, 13/57 for 115), so no sign of factor frequencies being avoided or preferred.
  Rule 22's recipe, unchanged: T(recipe) 110-690 vs rand0 750-7010 vs restart 4560-13760; recipe sooner than both
  controls in 12/12 base x trigger cells (cuts at 0.28-0.61 of the base grok). The recipe transfers to composite moduli.

## Dec 1: rules 51-52 and closing the last deferred items, fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Rule 51 (curved mode connectivity, Garipov et al. 2018; the Nov 10/11 deferred "Bezier path"): the same 18 edited lines
  as rule 43 (fresh seeds 3-5 x starts 0.25/0.5/0.8, we_four) plus the 18 restart lines as a sanity check (Rhea), same
  endpoints (src/mode_conn.py pairing). Quadratic Bezier curve theta(t) = (1-t)^2 theta_0 + 2t(1-t) theta_c + t^2 theta_1,
  all parameters; theta_c initialised at the midpoint and trained with Adam (lr 1e-3, 1000 steps, t ~ U(0,1) each step,
  full-batch training loss, no weight decay); endpoints fixed. Along 21 evenly spaced t: train loss and clean accuracy.
  curve barrier = max train loss on the curve - mean of the two end losses (as rule 43). Reported beside the straight-line
  barrier recomputed with the same code, and the key-frequency overlap from rule 43. DESCRIPTIVE (Rhea).
- Rule 52 (prediction agreement; from the proposal, listed as not done on Nov 10): on the 12 base runs at the checkpoint
  nearest 0.8 of the clean grok and at the reference checkpoint (as Test 1, src/test1_keyproj.py, same K and key sets),
  W_U replaced by its rank-2K SVD truncation (svd) or by its projection onto the key frequencies' output directions (key).
  Share of clean test pairs where svd and key predict the same answer, and where each agrees with the uncut model.
  DESCRIPTIVE (Rhea).
- DROPPED (Rhea), with reasons: re-initialise + rank constraint (Nov 10/11): answered in the literature by Mehendale &
  Chopra 2026 (rank caps from initialisation do not speed grokking) and, for re-initialisation, by rule 24. NTK drift
  (Nov 10): a new method off the main story; not run. With rules 49-52 every deferred item from Nov 10-11 is now run or
  dropped.
- Code: src/bezier51.py, src/agree52.py, run_v51.sh.
- Rule 52 RESULT (Dec 1; notes/agree52.md; 12 bases; descriptive). Medians at the reference checkpoint: the rank-2K SVD
  cut of W_U and the key-frequency restriction predict the same answer on 0.610 of clean pairs; key vs uncut 0.978; SVD vs
  uncut 0.658. At 0.8 of the grok all three agreements are low (0.064 / 0.104 / 0.077), as all three models are mostly
  wrong there. Reading: on the finished model the key-frequency restriction behaves like the full model while the SVD cut
  does not, so the two are different edits (consistent with Test 1's subspace-mismatch reading), not two routes to the
  same predictions.
- Rule 51 RESULT (Dec 1; notes/bezier51.md, figures/bezier51.png; 36 lines, 0 failed; descriptive). A trained quadratic
  Bezier curve connects every pair with essentially no barrier: curve barrier <= 0.002 on all 18 edited lines (straight
  barriers 0.02-2.11) and all 18 restart lines; minimum clean accuracy along the curve 0.993-1.000 (straight line: as low
  as 0.356). Medians: low-overlap edited lines straight 0.79 -> curve 0.0005; high-overlap 0.14 -> 0.0001. Reading: the
  rule-43 barriers are a property of the straight line, not of separate basins. Solutions built on different key
  frequencies lie in one connected low-loss, fully generalising region (Garipov et al. 2018; Draxler et al. 2018 find the
  same for standard networks). Rule 43's PASS stands as recorded, but it should be described as "straight-line barriers
  track frequency overlap", not as "different frequencies are separate minima".

## Dec 1: rules 53-54 (from the TA's midterm feedback, received Dec 1), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
TA feedback (Nov 17, notes kept by Rhea): centre the report on "rank cuts are not cleanup" and "rank cuts speed up later
cleanup"; norm controls decide the second; add a cut rescaled back to the original Frobenius norm (Omnigrok, Liu et al.
2023); use W_L = W_U W_out for the cleanup question (rule 15's rest share is already computed with W_L cuts, neuron_q3.py);
check whether singular directions 2K+1..24 are non-key Fourier modes; report structure (two figures + table first,
rules and decision log in an appendix).
- Rule 53 (rescaled cuts; prefix ct53; 6 old bases; 10-step evaluation; src/cut_train_plan.py, CT_EVAL=10):
  wu_2K_onorm = W_U rank-2K SVD cut rescaled back to W_U's original Frobenius norm (train.py mode cutnorm), at starts 0.5
  and 0.8; we_four_onorm = the W_E Fourier projection rescaled back to the token rows' original norm (mode fouriernorm),
  at 0.5 (Rhea: both). Comparisons: the unrescaled cut and the restart at the same start and evaluation: at 0.5 the
  rule-21 10-step factorial runs ct23 fx_0100 (W_U 2K), fx_1000 (W_E Fourier) and fx_0000 (restart), same planner
  settings (deterministic; tf_s2 is known to drift ~100 steps between batches); at 0.8 wu_2K and restart are run fresh
  in this batch. 30 runs. DESCRIPTIVE (Rhea). Reported: T for each and ratios to the restart.
- Rule 54 (src/svdirs54.py; analysis only): for the 12 base runs at the reference checkpoint, each of the top 24 left
  singular directions of W_U and of W_L (over output tokens): share of its token-axis Fourier energy at the key
  frequencies, at its single strongest non-key frequency, and elsewhere; per run medians over i <= 2K and 2K < i <= 24,
  and how many directions beyond 2K have >= 0.5 at one non-key frequency (Rhea: W_L and W_U). DESCRIPTIVE (Rhea).
- Code: train.py modes cutnorm / fouriernorm (checked in the cloud: norms restored, '=' row untouched; old version
  scripts/old/train_pre_v53.py), cut_train_plan.py conditions wu_2K_onorm / we_four_onorm, src/svdirs54.py,
  src/v53_summary.py, run_v53.sh.
- Rule 54 RESULT (Dec 1; notes/svdirs54.md, figures/svdirs54.png; 12 bases; descriptive). Top 2K singular directions:
  mostly key-frequency energy (median share per run 0.61-0.99 for W_U and W_L). Directions 2K+1..24: almost no key energy
  (medians 0.00-0.05); their single strongest non-key frequency holds a median 0.10-0.55, the rest is spread over many
  frequencies (median 0.32-0.88). Clean non-key Fourier modes (>= 0.5 at one frequency) are rare: W_L <= 1 of 16-18
  directions in 10/12 runs, W_U <= 1 in 7/12; the exceptions are wd 0.3 seeds 0-1 (6-10 directions each, W_U and W_L)
  and, for W_U only, wd 3 seeds 0-1 (4-6). Reading: at wd >= 1 the directions beyond 2K are mostly NOT Fourier modes at
  non-key frequencies but diffuse; at wd 0.3 several are non-key Fourier modes (consistent with less complete cleanup).
  Together with Test 1 (key projection keeps 0.978 clean accuracy at p = 113) and rule 52, "best rank above 2K" at
  wd >= 1 reads as SVD's top directions mixing key and diffuse energy, not as extra Fourier circuitry.
- Rule 53 RESULT (Dec 2; notes/v53_rule53_rescale.md; 30 runs, 0 failed; descriptive). Rescaling a cut back to the
  matrix's ORIGINAL Frobenius norm changes almost nothing. W_U rank-2K cut, T / T(restart): at 0.5 0.42-0.92 unrescaled
  vs 0.35-0.92 rescaled; at 0.8 0.23-0.58 vs 0.27-0.60 (rescaled within about +-0.1 of unrescaled in every base). W_E
  Fourier projection at 0.5: T 170-280 unrescaled vs 170-310 rescaled (0.03-0.10 of the restart either way). Reading
  (answers the TA's Omnigrok question): the speedups do not come from the lower weight norm a cut leaves behind; with the
  norm restored, both cuts keep their speedup. Together with rule 18 (W_U: a random subspace of the same rank and norm
  does as well) and rule 30 (W_E: full-rank shrink to the same norm helps little), the W_U effect is about restricting to
  a low-rank subspace, and the W_E effect is about which subspace (Fourier) it keeps, not about norm.
- Dec 2: REPRODUCIBILITY CHECK (during a full project review; read from saved metrics, nothing run). The rule-50 reference
  runs zp113_f03_wdall_s0-2 use the same seeds and settings as the original bases zp113_f03_tf_s0-2 (config differences are
  only logging/stopping flags), but do NOT reproduce them: train loss differs from step 100 (s0: 1.215 vs 1.220) and the
  all-pairs grok step is 17897 vs 22800 (s0), 14637 vs 16100 (s1), 21020 vs 21200 (s2). Cause not identified (candidates:
  the virtual environment rebuilt on Nov 27, MPS non-determinism, train.py changes since Nov 3). Consequences: (i) a
  from-scratch run is a sample, not a bit-reproducible object; one seed's grok step moved by up to ~4900 steps (27%);
  (ii) grok steps must not be compared across batches run at different times; all rule comparisons are within-batch
  continuations from the SAME saved checkpoint (ct15b reproduced ct15 exactly), so no verdict changes; (iii) rule 50 was
  compared with its own same-batch reference, as designed. To state in the report's reproducibility section.

## Dec 2: rule 55 (POST HOC robustness checks on saved results; no training), fixed BEFORE computing. Decisions by Rhea (Q&A with Claude), wording by Claude
Defined after all results were seen; nothing here replaces a recorded verdict. Rhea's standard restated: no number is
reported from Claude's own arithmetic; only from a saved script run on the Mac.
- 55a (src/robust55.py, numpy): share of the restart's time. For every base x start of rules 32/46/47a (seeds 3-5):
  T(x) / T(restart) for the own-frequency Fourier edit, the wrong-frequency Fourier edit (mean of 3 draws) and the random
  subspace (mean of 3 draws); ranges and medians per start.
- 55b (same script): "stays grokked" (Rhea: never drops again). Sustained T = first evaluation from which clean accuracy
  is >= 0.95 at every later evaluation of the run (visible window: runs stop 1000 steps after all-pairs 0.99). For the
  runs of rules 22, p = 97, 27, 32, 44, 46, 47a, 49, 53: how many runs have sustained T different from first-crossing T,
  how many never sustain, and the recipe-sooner-than-control counts of rules 22, p = 97, 27, 44, 49 recomputed with
  sustained T, beside the first-crossing counts.
- 55c (src/keys55.py, torch): composite moduli. Neuron-level definition-B key set (Rhea: as rules 43/47b; uses clean test
  accuracy, hindsight, analysis only) at the last checkpoint of the six rule-49 bases; which keys share a factor with n,
  and the share of all frequencies 1..(n-1)/2 that do.
- Not run: p = 97 "key projection keeps only 0.60-0.69" (Test 1) stays an OPEN question, stated as such.
- Rule 55a/55b RESULT (Dec 2; notes/robust55.md; POST HOC; script run on the Mac). 55a, T(x) / T(restart), median (range):
  start 0.25 own Fourier 0.026 (0.018-0.058), wrong Fourier 0.042 (0.022-0.077), random 0.420 (0.150-0.660); start 0.5
  0.039 (0.027-0.074), 0.065 (0.038-0.126), 0.263 (0.128-0.713); start 0.8 0.098 (0.045-0.246), 0.133 (0.068-0.303),
  0.210 (0.097-0.258). So a random subspace removes a base-dependent part of the remaining time (most of it in some wd 3
  bases, about a third in some wd 1 bases) and any Fourier basis removes nearly all of it; late (0.8) the three are close.
  This replaces the Nov 18 and Nov 27 wording "most of the speedup comes from projecting at all". 55b: sustained T (never
  below 0.95 again within the run) differs from first-crossing T in some runs of every group (largest delay 590-1170
  steps), mostly restart (38/78) and random (34/107) runs, rarely Fourier edits (four 0/18, wrong 4/54, recipe 11/54).
  Three runs cross 0.95 but never stay there, all 2-layer wd 3 random controls (ct27 wd3 s0 four, s1 tmem, s2 four rand0).
  Recipe-sooner counts with sustained T are unchanged in 13 of 14 setting x control rows; 2 layers vs restart goes 12/12
  -> 11/12. No verdict changes. 55c (composite key sets) needs torch: pending.
- Dec 2: README.md rewritten as a factual summary and notes/project_status.md added (verdict table, rules 1-55); the
  Nov 17 versions are in notes/archive/. notes/checkin_status.md left as it was.
- Rule 55c RESULT (Dec 2; notes/keys55.md; POST HOC; run by Rhea on the Mac). Neuron-level definition-B key sets at the last
  checkpoint of the six composite bases have K = 3-4. Keys sharing a factor with n: 111 s0 [24, 27] of [24, 43, 27];
  111 s1 [6, 33] of [8, 6, 33, 26]; 111 s2 none; 115 s0 [30] of [30, 52, 13]; 115 s1 none; 115 s2 none. Script total:
  5 of 20 key frequencies share a factor with n; the share of ALL frequencies that do is 0.345 (n = 111) and 0.228
  (n = 115). Every run keeps at least one key that shares no factor with n. Reading: with 20 keys there is no evidence
  that factor-sharing frequencies are avoided or preferred; too few to test. This replaces the rule-49 note based on one
  W_E frequency per run. Rule 55 is complete.
- Dec 2: CODE FORMATTING ONLY, after tagging the previous commit `results-freeze`. `black -l 120 -t py39` on src/*.py and
  tools/runviz (black's own check: syntax tree unchanged). Verified on the Mac: all 18 numpy-only summary scripts re-run and
  every notes/*.md file byte-identical (scripts/check_notes.sh, new); cut_train_plan.py prints identical commands before
  and after. No logic, name or file location changed. Added: tests/test_edits.py (10 invariant tests of the edits and of
  the clean-pair definition), src/README.md (index generated from docstrings), notes/citations_dec2.md.
- Dec 2: due-diligence checks run in Claude's cloud sandbox AT RHEA'S REQUEST (verification, not results; CPU, torch 2.15):
  (1) an independent numpy re-implementation of the W_E Fourier projection, written from the rule's definition, applied to
  runs/zp113_f03_wd3_s4/ckpt_1900.pt matches the post-edit checkpoint saved by train.py in
  ct32_zp113_f03_wd3_s4_f0.5_we_four to 7e-9 (same frequencies [4, 8, 26, 54]); the '=' row and every other weight are
  unchanged by the edit. (2) Replaying that run with the formatted code gives T = 140, the logged value; train loss agrees
  to 7e-6 over the first 30 evaluations. (3) tests/test_edits.py: 10 of 10 pass.
- Dec 2: FULL CITATION VERIFICATION (notes/citations_dec2.md; Rhea asked for thoroughness after a titles-only pass). 26
  recent papers' pages read for title, authors and each attributed claim; 21 older papers confirmed by search. Errors found
  in our own notes: Sivasankar 2606.12966 was retitled and withdraws the causal claims we cited; Nguyen is a workshop
  paper; Fu et al. author order; Yildirim and Harwani claims overstated; several paraphrases were ours, not the papers'.
  Jeong et al. read in full: no own-frequency or wrong-frequency mid-training projection there. lit_novelty_nov27.md
  amended. Not done: full-text reading of the papers whose PDFs were truncated.
- Dec 2 (third citation pass, at Rhea's request): truncated papers re-read via arXiv HTML (7 now read in full, 5 to a named
  section); 21 older papers' pages fetched for full author lists; 39 .bib entries added (47 in total) from the verified lists (old .bib in
  scripts/old/bib_pre_dec2.bib). New facts: Mehendale & Chopra's SVD truncations are evaluation-only; Hampton et al. have no
  mid-training embedding edit; Kazanskii's regulariser needs no oracle basis; Jia's freezing result is after transfer and
  does not block takeoff. Details and remaining unread sections: notes/citations_dec2.md section D.

### Dec 2: figure provenance check and report-figure titles (no result changed)
- New `scripts/check_figures.py`: redraws figures from saved runs in a temp copy and compares pixels -> `notes/check_figures.md`. Numpy-only tier (run in the device VM): 20 identical, 2 differ only in text rendering, 8 stale (6 hold-out `*_laser_2K.png` drawn blinded before `open_search_rule.md` existed; `dynamics_scan.png` = Nov 24 snapshot of 966 runs; `open_search_spikes_explore.png` drawn before the Nov 17 code extension). Torch tier still to run on the Mac (`--all`).
- Incident: the first test run linked `src/` into the temp copy, so `summary_figs.py` (which locates `figures/` from its own path) wrote into the real `figures/`. `summary_fig1_training.png` restored from git (byte-identical to HEAD and the blog copy); the 4 re-created archived figures moved to `figures/_to_delete/`. Script fixed (src/, scripts/, tools/ now copied) and re-checked: nothing outside the temp copy changed.
- `src/figs_report.py`: titles changed from conclusion sentences to descriptions of what is plotted (Rhea's decision); y-label unified to "steps from the edit to clean acc. >= 0.95"; Fig 2 caption wrapped. Plotting code and data unchanged (diff = strings and caption position only; old version in `scripts/old/figs_report_pre_dec2_titles.py`).
- Stale figures (Rhea's decision): originals kept under their names as dated snapshots; Dec 2 redraws saved beside them as `*_dec2.png` (and `notes/dynamics_scan_dec2.md`, `notes/open_search_spikes_explore_dec2.md`). Dates and reasons in `figures/README.md`. `check_figures.py` now marks the originals DATED SNAPSHOT and checks the `_dec2` copies against the redraw (all 8 identical in the VM run).

## Dec 3: record gaps closed and a correction (hallucination / consistency check; no training, no new metric)
- New `src/v_part1_gaps_summary.py` -> `notes/v_part1_gaps.md` (numpy, reads saved laser.npz v7 and spectra.npz): rules 3 and 7
  (effective-rank onset, "uses t_gen" and online), rule 10 (attention cuts under rules 1-2), rule 12 (greedy composed cuts).
  Until now these had results only in the .npz files and laser_v7 logs. Descriptive read-out with each rule's own definition.
  Verification: its rule-2 unlock leads for the output-side cuts match notes/v6_results.md where the runs are the same.
- CORRECTION (rules 1-2). project_status.md, README and blog_outline.md said "No cut unlocks generalization early (NULL)".
  By rule 2 as written (validation-selected cut beats the uncut model by >= 5 points on the report half before t_gen),
  W_out 12/12, W_U 12/12, W_L 11/12 and W_E 4/12 runs DO unlock, late: lead 0.02-0.42 of t_gen (t_gen = all-pairs test
  accuracy >= 0.95, as laser.py defines it). W_in, the four attention cuts, random and bottom-k never do. What holds is the
  Nov 17 check: no cut reaches 0.95 more than one checkpoint before the uncut model (2/12 one checkpoint early). The three
  documents now state both; old versions in notes/archive/*_pre_dec3.md. Claude had also repeated the wrong "No" to Rhea in
  chat on Dec 3; corrected in the same session.
- Rule 17 (width sweep on HPC, Nov 16): never run, and never amended or closed after the Nov 17 note "nothing may run under it
  until it is". Closed now as NOT RUN. Rule 44 tests the rule-22 recipe at widths 256/512; it does not answer rule 17's
  Part 1 questions.
- notes/v6_results.md says it was generated by src/v6_summary.py; that script went to _to_delete/ on Nov 17 and was emptied.
  The file has no writer; it is superseded (pre correction 14, old 80k wd0.3_s2 run) and is kept as a historical record only.
- Citations from the proposal never verified (not in the .bib, not in any citation pass): the 2026 paper on single-matrix cuts
  of grokked solutions, DeMoss et al. (SVD as a complexity measure on grokking checkpoints), and the LASER follow-up paper.
  Verify before citing.
- Blog draft (Nov 17 skeleton): HTML-comment markers added at the rules 1-2 TODO, the "no shared basin" line (wrong after
  rule 51) and the "100-step evaluation grid" line. Prose untouched.
- Dec 3 walkthrough, steps 1-3 (data/groups/model/train core; laser.py; key_check.py, recompute_k.py). Docstring and comment
  fixes only, checked with new `scripts/ast_same.py` (syntax trees identical to HEAD with docstrings removed):
  groups.py ("rule 26" -> rules 28 and 35), model.py ("reproduces Nanda exactly" -> same architecture, listed differences),
  laser.py (header note on v6/v7 and the superseded output-axis K; wrong "(and a != b)" clean-pair comment; misplaced comment).
- CORRECTION (rule 14). README, project_status.md and blog_outline.md said "above 2K in 11 of 11 runs". notes/recompute_k.md
  (regenerated Nov 17 after the wd0.3_s2 120k rerun) has 12 rows and the rule-14 quantity holds in 12 of 12. The Nov 14
  "STILL OPEN: recompute_k.md lists wd0.3_s2 as excluded" item was resolved by that regeneration but never logged. Verdict
  unchanged (NULL for the 2K prediction); counts now 12/12.
- FOUND, not fixed (needs Rhea's OK, changes code paths): src/key_check.py globs runs/zp113_f03_* and loads laser.npz
  without a check, so it now crashes on the 27 later base runs (rules 27, 32, 44, 46, 50 bases) that have no laser.npz.
  The same unguarded pattern appears in src/fixed_points.py, open_search.py, sensitivity.py, progress_fig.py,
  transition_fig.py, all_measures_fig.py (to be confirmed by running). Saved outputs are not affected.
- Dec 3 (Rhea's OK): guards added so scripts that glob runs/zp113_f03_* skip runs without laser.npz (the 27 later base
  runs), which reproduces their original 12-run set: key_check.py, neuron_q3.py, fixed_points.py, sensitivity.py,
  open_search.py (one or two lines each; old versions in scripts/old/*_pre_dec3_guard.py). Before: fixed_points.py and
  sensitivity.py crashed on re-run (shown in a throw-away copy); after: both finish and rewrite notes/fixed_points.md and
  notes/sensitivity.md byte-identical. The torch scripts are checked on the Mac with scripts/check_guards.py.
  cut_mechanism.py, progress_fig.py, transition_fig.py and all_measures_fig.py already ran cleanly.

## Dec 3: rule 56 (LASER in Pythia-160m across training), fixed BEFORE any run. Decisions by Rhea (Q&A with Claude), wording by Claude
- Question: does a LASER cut (Sharma et al.'s own procedure) help a small language model, and does its effect change over
  training? The project's only LLM run so far (rule 45) tested the W_E edit on arithmetic and hit a floor; LASER itself
  was never run in an LLM. DESCRIPTIVE, no prediction (Rhea: "descriptive is fine"). No pass mark.
- Model and checkpoints: Pythia-160m (12 layers), the 8 checkpoints of rule 45 (steps 1k, 4k, 8k, 16k, 33k, 66k, 100k,
  143k). No training.
- Task (Rhea): Bios Gender, one of LASER's benchmarks. Data: the bias_in_bios test split; a fixed random 1,000 bios
  (seed 0), each truncated to its first 256 tokens. Prompt: "<bio>\nIs this person male or female? Answer:"; scored as
  correct when the right one of " male" / " female" gets the larger next-token logit (LASER's classification scoring:
  the true label gets more probability than the other label). Chance = 0.5.
- Cut (Rhea): the MLP input matrix (dense_h_to_4h) of ONE layer at a time, every layer 0-11, replaced by its rank-k SVD
  truncation, k = round(rho x 768), rho in {0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01} (LASER's grid).
- Selection (Rhea: LASER's own protocol): per checkpoint, the (layer, rho) with the highest accuracy on a fixed 20% of the
  bios (200, seed 0) is chosen, with "no cut" as a candidate (ties -> no cut, then larger rho); accuracy is reported on the
  other 80% (800). Reported per checkpoint: uncut accuracy, selected (layer, rho), its report-split accuracy and the gain
  (cut minus uncut); also the full layer x rho grid (both splits) in runs_pythia/laser56.csv.
- Reading fixed now: if the uncut model is within 0.05 of chance (0.45-0.55 report accuracy) at a checkpoint, that
  checkpoint is reported as a floor, not as "no gain". No new measure is added after seeing the results.
- Code: src/laser56.py (logic tested in the cloud on a tiny random GPT-NeoX with a stub tokenizer and stub data; the
  real model, tokenizer and dataset only run on the Mac). Outputs: runs_pythia/laser56.csv, notes/laser56.md,
  figures/laser56.png. Smoke test first: --smoke (one checkpoint, 50 bios, two layers).
- Rule 56 smoke test (Dec 3, Mac): label check passed (bios with more she/her than he/his: code 0 0.000, code 1 0.857 ->
  female = code 1); uncut final checkpoint on the 50 smoke bios: 0.500 (10) / 0.600 (40), too few to judge. Crashed at the
  SVD: MPS has no float64 (tensor was cast before moving to CPU). Fixed (move to CPU, then float64); no logic change.
  Added --baseline (decided before any cut result was seen): uncut accuracy on all 1,000 bios at the last checkpoint. If
  its report accuracy is within the floor band (0.45-0.55), the grid is not run and Rhea decides what to do; any change of
  prompt or task would be logged here as a post hoc change.

## Dec 3: EXPERIMENT FREEZE (Rhea's decision)
- Rule 56 is the last rule. No new experiment, analysis rule or measure is added after this line; ideas go to the report's
  future-work section (product-cut W_L train-after-cut, edge-of-stability backups, J-space follow-up in a deeper model).
- Still allowed: finishing rule 56 as registered (baseline check, then the grid or a floor report), re-runs that check
  saved outputs (check_notes.sh, check_guards.py, check_figures.py, tests), and comment/docstring-only cleanup verified
  with scripts/ast_same.py. Any bug found in a script that produced a reported number is logged here with its effect.
- Rule 56 BASELINE (Dec 4, Mac; python src/laser56.py --baseline): label check on all 1,000 bios: bios with more
  she/her than he/his: code 0 0.000, code 1 0.897 -> female = code 1. Uncut Pythia-160m at step 143000: accuracy 0.580 on
  the 200 selection bios, 0.487 on the 800 report bios. The report accuracy is inside the pre-set floor band (0.45-0.55),
  so by the rule the layer x rho grid is NOT run. Rule 56 result: FLOOR - Pythia-160m does not do this task with this
  prompt at its final checkpoint, so a LASER gain cannot be measured. Like rule 45, uninformative about LASER.
- Dec 4 (Rhea): figure style standard written in figures/README.md (time on x left to right; title "y vs x" with measure
  and unit; grey subtitle; axis units and scale; plain-word legends). New scripts/fig_data_check.py records what each
  figure plots (lines, points, bars, images, axis scales; not text) under the git-HEAD version and the edited version of
  a script and compares them; checked both ways (a doubled-data edit is caught; a label edit passes). Pilot:
  src/two_timescale_fig.py relabelled, plotted data SAME. The two report figures are left as they are (Rhea's call).

## Dec 4: freeze lifted for rule 57 (Rhea: "new analyses is fine", "I have time"). Rule 57 fixed BEFORE any code or run. Decisions by Rhea (Q&A with Claude), wording by Claude
Question (Rhea): is the low-loss valley that joins grokked solutions the "Fourier" valley, how close are trained solutions to
the algorithm's family of weights, does gradient descent push toward the circuit during the plateau, and is that push
causal or only correlated? A-D are DESCRIPTIVE (no pass marks, Rhea); E is the causal test (Rhea: add it).
Runs (Rhea): fresh seeds only. Bases zp113_f03_{tf,wd3}_s{3,4,5}; continuations ct32_<base>_f{0.25,0.5,0.8}_{we_four,restart}
(the 18 + 18 lines of rules 43 / 51). Key frequencies: neuron-level definition B (def_b_K as in mode_conn / bezier51 /
keys55) at the checkpoint named in each part.
- 57A Fourier labels along the low-loss curves. Re-fit each rule-51 quadratic Bezier curve with bezier51.py's exact
  procedure and seeds (check: the re-fit curve barriers must equal notes/bezier51.md), keep the middle point, and at t = 0,
  0.05, ..., 1 on the curve AND on the straight line report: train loss, clean accuracy, four/w_e (open_search definition:
  share of W_E's non-constant Fourier energy in its 5 strongest frequencies), the neuron-level K (definition B) and the
  overlap of the top-K neuron frequencies at t with those at t = 0 and at t = 1.
- 57B Idealized trained model. For each base's last checkpoint and each ct32 we_four continuation's last checkpoint:
  the "idealized" model = the same weights with W_E's token rows projected onto constant + the run's key frequencies
  (cos and sin over the token index) and W_U's rows projected the same way over the answer index; everything else
  unchanged. NOTE (clarification written before running): restricting MLP neurons to key 2-D modes is an operation on
  activations, not weights, so it is MEASURED (key-mode share of neuron activation energy, rule-15 split) rather than
  imposed; the option text promised it as part of the idealization. Reported: clean accuracy and train loss of trained vs
  idealized; share of W_E and of W_U energy inside the key subspace; neuron key-mode share; a rule-51-style Bezier curve
  between trained and idealized (barrier on train loss, min clean accuracy along it), same optimiser settings as rule 51.
- 57C Gradient share in the circuit over training. At every saved checkpoint of the 6 fresh bases: G = gradient of the
  full-batch training cross-entropy (no weight-decay term) with respect to W_E's p token rows; share =
  ||P G||^2 / ||G||^2 with P the projection onto constant + key frequencies over the token index (keys: definition B at
  the base's LAST checkpoint, i.e. the circuit the run ends with: hindsight, stated as such). Also the same share for the
  actual change of W_E between consecutive checkpoints (includes AdamW and weight decay), and for W_E itself. Baseline:
  (2K + 1) / p, the share a random subspace of that size holds on average. x-axis: step / clean grok step.
- 57D Loss-surface picture. Base zp113_f03_tf_s3, edit at 0.5 (ct32_zp113_f03_tf_s3_f0.5_we_four). Plane through the base
  checkpoint the edit started from (origin), direction 1 = base last checkpoint - origin, direction 2 = edited start
  (W_E projected) - origin, Gram-Schmidt orthogonalised over ALL parameters. Grid 41 x 41 over [-0.25, 1.25] in both
  coordinates; train loss and clean test error at each point. Projected onto it: the base's checkpoints from the origin
  on, the edit jump, and the continuations' end points (ct32 we_four and restart save only first and last checkpoints).
  Reported with each projected point's off-plane distance as a share of its distance from the origin.
- 57E Causal test (new continuations). From each fresh base's checkpoint at 0.25 of its clean grok (the ct32 f0.25 start),
  continue training as ct32 (same steps budget, 10-step evaluation, stop 1000 steps after the all-pairs grok, AdamW, wd)
  with ONE change: after every optimiser step the component of W_E's token rows inside a fixed subspace is reset to its
  value at the start, i.e. held fixed. Conditions: hold_key = constant-free key-frequency subspace (2K dims; keys =
  definition B at the base's LAST checkpoint, hindsight) ; hold_rand = a random 2K-dim token-axis subspace (seed 0 per
  base) [CORRECTION Dec 5: the same seed 0 for every base, so bases with the same K share ONE random subspace
  (tf_s3, tf_s4 and wd3_s4: K = 3, 6 directions). Not a per-base draw. Claude's design error; see the Dec 5 entry]. Compared with ct32_<base>_f0.25_restart (same start; continuations from the same checkpoint reproduce, Dec 2) [CORRECTION Dec 7: to float noise, not bitwise; see the Dec 7 entry].
  Reported: T = steps to clean accuracy >= 0.95 (and sustained, rule 55b), never-grokked counts within the budget.
  Implementation: train.py --hold_we "key:<freqs>" | "rand:<dim>:<seed>" (default off: existing behaviour unchanged,
  checked by tests/test_edits.py and a replay of one ct32 continuation).
- Code: src/landscape57.py (A, B, D), src/grad57.py (C), src/hold57_plan.py + train.py --hold_we (E), src/v57_summary.py.
  All torch, run on the Mac. Logic tested in the cloud on tiny models where possible.
- Rule 57 code (Dec 4, before any real run): src/r57_common.py (rule-51 helpers copied unchanged: syntax trees identical
  to bezier51.py's functions), src/landscape57.py (A, B, D), src/grad57.py (C), src/hold57_plan.py + src/v57_summary.py
  (E), train.py --hold_we (old version scripts/old/train_pre_v57.py), run_v57.sh. Tested in the cloud on a fake p = 23
  base with fake grok curves (code check only, no result): every part runs; train.py without the flag gives the same
  metrics as the old train.py (same seed, 60 steps); with --hold_we the held part of W_E changes by < 1e-7 over 60 steps
  while the free part changes by 0.19. One change to 57D BEFORE any real run: the grid now covers every projected point
  with a 25% margin (the fixed [-0.25, 1.25] square left the edited points outside it on the test data). R57_BASES /
  R57_STEPS environment overrides exist only for code tests; the real run uses neither.
- Dec 4 record fixes (Rhea: "yes fix those"): (1) src/v_counts_summary.py -> notes/v_counts.md prints the two status-table
  counts no script printed (best rank above 2K: 12 of 12; rank-2K cut halfway on rest share: 0 of 12). (2) v18_summary.py's
  pass mark now follows the number of bases (>= 4 of 6; >= 2 of 3 for p = 97, as fixed Nov 22); notes/v22_rule22_p97.md
  regenerated and now reads PASS (pass: >= 2 of 3) instead of "incomplete (3/6)"; the seeds 3-5 file is byte-identical;
  old file notes/archive/v22_rule22_p97_pre_dec4.md. (3) check_notes.sh now also re-runs fixed_points.py,
  interp_summary.py, cut_mechanism.py (torch) and the p = 97 summary; inventory.py is left out because it lists the files
  present. New notes files written by a summary script are reported as NEW, not failed. Result: 24 scripts re-run,
  every notes file identical. (4) blog_outline.md section 9: every "why" or summary phrase traced (SOURCED /
  INTERPRETATION / CHECK); one overstatement fixed (freezing W_U blocks the grok in 4/6, not always).
- Working practice from Dec 4 (Rhea): a count in a summary must be printed by a saved script; a claim about a paper must name
  where it was read; what a result MEANS is asked of Rhea, not assumed.
## Dec 4: idea lineage
- notes/idea_lineage.md started (Rhea: "keep track of the results that inspire new ideas"): result or remark -> experiment it led to, who raised it, where written. New ideas are logged there when proposed.

## Dec 4 (night): zeroing W_E's key-frequency part (internal labels 57F, 57G), fixed BEFORE any code or run. Decisions by Rhea (Q&A with Claude), wording by Claude
Why (notes/idea_lineage.md row 21): the hold runs (57E) freeze the key part of W_E at its value at 0.25 of the grok; they do
not remove it. Rhea: "so its an ablation right" -> test whether the key directions of W_E are needed, in two ways (Rhea: both).
DESCRIPTIVE, no pass marks (Rhea: "proposal good").
- 57G Ablation of the trained model, no training. At each fresh base's LAST checkpoint: W_E's token rows with their component
  in the key subspace set to 0 (key = cos/sin of the definition-B keys at that checkpoint, 2K directions, no constant: the same
  basis as --hold_we key), everything else unchanged. Control: the same for a random 2K-dim token-axis subspace (the
  --hold_we rand:<2K>:0 basis). Reported: clean accuracy and training loss, intact / key zeroed / random zeroed; share of
  W_E's squared norm removed by each.
- 57F Ablation during training. Same start, budget and settings as 57E (ct32 f0.25 start, 10-step evaluation, stop 1000 steps
  after the all-pairs grok). Before the first step W_E's component in the subspace is set to 0, and it is kept at 0 after
  every step. Conditions: zero_key (key basis as 57G, keys from the base's last checkpoint: hindsight) and zero_rand (random
  basis as 57G). Comparison: ct32_<base>_f0.25_restart and the 57E hold runs. 12 runs, prefix ct57z.
  Implementation, no change to train.py: the start checkpoint with that component set to 0 is saved as
  runs/<base>/zero57_<key|rand>_start.pt, and the run uses --init_from that file with the existing --hold_we on the same
  basis, which holds the component at its starting value, here 0.
  Reported: T and sustained T (as 57E), never-grokked counts within the budget, AND the keys each run ends with (definition B
  at its last checkpoint) with how many of them are among the zeroed keys (also shown for the restart and 57E runs). Reason
  for the last measure (written before running): a run that groks may have built the circuit on other frequencies; T alone
  cannot tell that apart from not needing a Fourier circuit in W_E.
- Not added after seeing results: any other subspace, start, threshold or measure.
- Code (Dec 4 night, before any real run): src/zero57_common.py (subspace bases built with the same code as train.py
  --hold_we; zeroing done in float64), src/ablate57.py (57G -> notes/ablate57.md), src/zero57_plan.py (57F: writes
  runs/<base>/zero57_<key|rand>_start.pt and the 12 commands; asserts the start equals the ct32 restart's),
  src/v57z_summary.py (57F -> notes/v57z_rule57F.md), run_v57z.sh. train.py NOT changed (run_v57.sh was running).
  Cloud code test on the fake p = 23 base (mechanics only, no result): every script runs; the zeroed component is 7e-9 of
  W_E's norm at the start and 1e-8 after 250 steps for both bases; the random basis equals train.py's rand:<2K>:0 basis.
  Run run_v57z.sh only after logs/v57.log ends with "ALL DONE".
- Rhea's reading, stated BEFORE any 57F/57G result (Dec 4 night), for outcome (a) "key-zeroed runs grok about as fast as
  the restart": "well then i would say its not necessary for generalization". Readings for (b) never grok while
  random-zeroed do, and (c) grok on different frequencies: not yet stated.
- Rhea's reading for (c), stated BEFORE any result (Dec 4 night), in reply to "groks about as fast but ends on different
  frequencies: still 'not necessary', or 'these frequencies are not necessary but some Fourier circuit in W_E is'?":
  "well if all form of fourier circuit does this then i would say the alter" -- clarified by Rhea: "i meant the latter",
  i.e. if the key-zeroed runs that grok all end on other key frequencies, the reading is "these particular frequencies
  are not necessary; some Fourier circuit is". Note: definition B always returns a key set; whether
  the end circuit is Fourier-sparse is read from its K (small K = few frequencies carry the accuracy), reported per run.
- "Fourier circuit" line for 57F, fixed BEFORE any result (Dec 4 night; Rhea chose "within normal range"): a key-zeroed or
  random-zeroed run that groks counts as ending on a Fourier circuit if its end K (definition B) is no larger than the
  largest K among the 6 bases (last checkpoint) and their restart and hold runs. Clarification written with it (Claude,
  follows Rhea's wording "groks ... but ends on different frequencies"): the label is given only to runs that reach clean
  accuracy 0.95; a run that does not grok gets "did not grok: no label", since definition B returns some K even for a
  model at chance. Implemented in src/v57z_summary.py (cloud code test on the fake base: labels and Kmax print).
- Dec 4: run_v57.sh finished (logs/v57.log "ALL DONE" 01:45 EST); no FAILED line, no traceback in any rule-57 log. 57A
  re-fit check: 36 of 36 curves give the same straight and curve barriers as notes/bezier51.md (4 decimals), printed by
  src/landscape57.py in notes/landscape57A.md. Outputs: notes/v57_rule57E.md, grad57.md, landscape57A/B/D.md and figures.
  Results not yet read by Rhea.
- Dec 5: run_v57z.sh finished (logs/v57z.log "ALL DONE" 00:55 EST); 12/12 runs, no FAILED line, no traceback. Outputs:
  notes/ablate57.md (57G), notes/v57z_rule57F.md (57F). Results not yet read by Rhea.

## Dec 5: more random draws for the hold and zeroing controls (POST HOC: added after seeing 57E/57F/57G results). Decision by Rhea ("yes"), wording by Claude
- Why: the random control in 57E, 57F and 57G used rand:<2K>:0 for every base, so bases with the same K shared one random
  subspace: the shared-draw limitation rule 47a had already fixed (Nov 27). Claude's design error, found after results.
- Added: draws r = 1, 2 per base with rule 47a's seed scheme, seed = 100 i + 10 s + r (i = 0 for wd 1 / tf, 1 for wd 3;
  s = base seed), so no two bases share a draw. Same basis code (QR of a Gaussian p x 2K matrix), same K, start, budget and
  settings as the existing runs. 57E: ct57_<base>_f0.25_hold_rand_r<r> (12 runs). 57F: ct57z_<base>_f0.25_zero_rand_r<r>
  (12 runs; zeroed starts runs/<base>/zero57_rand_r<r>_start.pt). 57G: the same two draws, no training.
- Reported separately, existing files unchanged: notes/v57r_rand_draws.md (T / sustained T per draw for hold and zero; end
  keys, K and the 'Fourier circuit' label for zeroed draws, Kmax as fixed Dec 4) and notes/ablate57r.md. The seed-0 draw is
  shown next to them, labelled "shared across bases with the same K". Descriptive; no new measure, threshold or start.
- Readings stated before any 57F result (Dec 4) stay as written; the random-draw results are labelled post hoc.
- Code (Dec 5, before any run): src/zero57_common.py gains a seed argument (default 0: basis and --hold_we argument
  identical to before, checked for key and rand at 3 key sets; old version scripts/old/zero57_common_pre_dec5.py) and
  draw_seed (rule 47a scheme; seeds 31, 32, 41, 42, 51, 52 for tf_s3-5 and 131-152 for wd3_s3-5, the same seeds as rule
  47a's draws r1, r2, which used a different construction). New: src/rand57_plan.py, src/ablate57r.py, src/v57r_summary.py,
  run_v57r.sh. Cloud code test on the fake base (mechanics only): every script runs; zeroed component 7e-9 of W_E's norm at
  the start and 1e-8 after 250 steps for both draws.

## Dec 5: per-base random draws for the transfer settings (Report Figure 2), POST HOC, fixed BEFORE any run. Decision by Rhea ("Rerun: 3 per-base draws"), wording by Claude
- Why: the random control in rules 22 (p = 97), 27 (2 layers), 44 (widths 256, 512) and 49 (n = 111, 115) is one draw
  (rtok seed 0) shared by every base: the limitation rule 47a fixed for the fresh seeds only (project_status.md: "transfer
  settings were not rerun with the per-base random control"). Report Figure 2 and the outline's "recipe sooner than random
  12/12" (n = 111, 115) rest on it. Found by Claude while listing open items (Dec 5), after these results were known.
- Runs: for each of the 42 existing *_rand0 continuations (6 settings x bases x triggers tmem / four), 3 new runs with the
  saved config.json unchanged (same init checkpoint, start step, K, budget, 10-step evaluation, AdamW) except the rtok draw
  seed and the name: <run without _rand0>_prand<r>, r = 0, 1, 2. Seed = 1000 j + 100 i + 10 s + r: rule 47a's scheme with a
  setting index j (1 p = 97, 2 two layers, 3 width 256, 4 width 512, 5 n = 111, 6 n = 115) so no two bases in any setting
  share a draw; i = 0 for wd 1, 1 for wd 3; s = base seed; the two triggers of one base share its draws (as rule 47a's
  starts did). 126 runs. Commands are rebuilt from config.json as scripts/replay_check.py does; before the new runs, one
  saved rand0 run is replayed with the current train.py (must print IDENTICAL), so old and new runs are comparable.
- Reported (src/v_prand_summary.py -> notes/v_prand.md; descriptive, no pass mark): per run T for recipe, no edit
  (restart), seed-0 random (labelled shared) and the 3 per-base draws with their mean (a draw that never groks makes the
  mean 'never', as rule 47a). Counts per setting, as in the existing claims and rule 47a: recipe sooner than random (mean of
  3); random (mean of 3) sooner than no edit.
- Report Figure 2 will use the mean of the 3 per-base draws as its random control (as Figure 1 does), whatever the result;
  the seed-0 draw is then dropped from the figure and kept in notes/v_prand.md.
- Nothing else added: no new setting, measure, threshold or start.
- Code (Dec 5, before any run): src/prand_plan.py (126 commands rebuilt from each rand0 config.json as replay_check.py
  does; checked that every command equals its rand0 config except the cut seed and the name; 63 distinct seeds = 21 bases
  x 3, each used by one base only; every config key is a current train.py option), src/v_prand_summary.py ->
  notes/v_prand.md (T and mean3 copied from v47_summary.py), run_prand.sh (replays ct22_zp97_f03_tf_s0_four_rand0 first
  and stops unless IDENTICAL). Verification (not a result): with the seed-0 column, the summary's counting reproduces the
  recorded "recipe sooner than random" for n = 111 + 115 (6/6 + 6/6 = 12/12). Report Figure 2's switch to the per-base
  mean (decided above) is made in src/figs_report.py after the runs. Start after run_v57r.sh ends.

## Dec 6: check of the outline sentence "lam_max tracks the loss level" (POST HOC: the sentence came from reading rule 42's EXPLORATORY table), fixed BEFORE computing. Decision by Rhea ("Rank correlation, no bar"), wording by Claude
- Data: the lam_max and training-loss values rule 42 cached at every checkpoint it measured (runs/<run>/sharpness.npz;
  24 runs: 6 old bases + their ct15b f0.5 we_four / we_four_rand0 / restart continuations). Nothing recomputed.
- Measure: per run, Spearman rank correlation rho between lam_max and training loss across its cached checkpoints (average
  ranks for ties), with the number of checkpoints. No bar: the sentence is rewritten to state the rho values.
- Code: src/lam_loss_check.py -> notes/lam_loss_check.md (numpy only).
- Dec 6: src/lam_loss_check.py run (VM on Rhea's Mac, numpy) -> notes/lam_loss_check.md, 24 runs. Rank code checked on known cases (+1, -1, ties). blog_outline.md section 9 line updated from CHECK to SOURCED (archive notes/archive/blog_outline_pre_dec6.md).
- Dec 6 walkthrough, automated pass: scripts/doc_audit.py compares the output files each src/*.py docstring names with the
  paths in its code (prints only, changes nothing). 40 files flagged; all but one are references to files the script reads
  (pipeline.md, key_check.md, recipe_calib.md) or paths built at run time (f-strings, env vars). One docstring fix:
  src/open_search_rsa.py "figures/...png" -> "figures/open_search_rsa_explore.png" (scripts/ast_same.py: SAME).
  Note: the Dec 4 bibliography edits were not in commit ca3bcdf (its git add listed blog/_posts, not blog/assets).
- Dec 6: run_v57r.sh finished (logs/v57r.log ALL DONE, Dec 5 18:16 EST); 24/24 runs, no FAILED line, no traceback. Outputs notes/v57r_rand_draws.md, notes/ablate57r.md. Not yet read by Rhea.

## Dec 6: figure restyle to the Dec 4 standard (labels only; no plotted data changed)
- src/figstyle.py: shared header(fig, title, subtitle): left-aligned "Y vs X" title, grey one-to-three-line subtitle, then
  tight_layout. Legend code names replaced by plain words; axis labels give units and "(log scale)"; time on x where the
  figure is over training.
- Restyled, 27 scripts (old versions scripts/old/<name>_pre_dec6_style.py): numpy - wd_fig, checkin_figs, dynamics_scan,
  open_search_spikes, posthoc_checks, laser_run_fig, open_search_rsa, rule15_time_fig, midpoint_fig, progress_fig,
  transition_fig, all_measures_fig, aligned_fig, summary_figs; torch - barlow_r, jlens48, laser_timing, postcut_trace,
  svdirs54, we_stat_vs_T, bezier51, mode_conn, sharpness, grad57, landscape57, filmstrip_fig, spectra.
- Checks: (1) the 14 numpy scripts: scripts/fig_data_check.py SAME for every one (run in the device VM; plotted data
  identical to git HEAD); (2) all 27: new scripts/text_only_check.py TEXT-ONLY (syntax trees equal once strings and
  text-setting calls are stripped; it reports DIFFERS on a deliberate data edit, checked); (3) bezier51.py and mode_conn.py:
  every function's syntax tree identical to HEAD (r57_common.py copies bezier51's). The 13 torch scripts still need
  fig_data_check on the Mac before their figures are redrawn: ./run_figcheck_mac.sh (stops if any is not SAME).
  landscape57 A and B are not re-run by it (hours); text_only_check only.
- Redrawn (numpy, device VM, scripts/redraw_figs.py: runs in the check_figures sandbox and copies PNGs in; never writes a
  dated snapshot, replaces its _dec2 copy; never creates a figure that is not already in figures/): checkin_rule15/16,
  dynamics_scan_dec2, open_search_rsa_explore/holdout, open_search_spikes_explore_dec2/_explore_postmem/_holdout_postmem,
  remem_then_generalize, rule15_over_time, transition_windows, aligned_average, cut_train_km, all_measures,
  summary_fig1_training, the 12 <run>_laser_2K (6 as _dec2). Pixel changes are text only.
- Incident, fixed: the first redraw pass re-created three figures that had been archived as stale on Nov 17
  (summary_fig6_wd, all_measures_progress, midpoints; their scripts still exist). Moved to figures/_to_delete/ as
  <name>_dec6_redraw_of_archived.png; redraw_figs.py now refuses to create a figure that is not already present.
- Tool fixes: fig_data_check.py puts src/ on the path (scripts that import siblings failed before), passes a script's
  check_figures job arguments (summary_figs needs runs), and deletes its throw-away copies (they filled the VM disk).
  check_figures.py JOBS gains grad57 and landscape57 D.
- Not restyled, with reasons: figs_report.py (Rhea's Dec 4 call: left as is); laser.py (core analysis script, version-
  checked; its 3 nanda113 diagnostic figures would need a full re-run to verify); interp.py (12 per-run figures, NOT REDRAWN
  tier); pythia_edit.py (figure needs the Pythia downloads); measures.py (its outputs are archived); laser56.py (no figure
  was produced: floor).
- Dec 6: project review document written by Claude for Rhea (Claude Doc "Grokking project review: results, lineage and open
  items": results per part with why each experiment was run, corrections, figure status, what is left, and reviewer-style
  notes). Reviewer points that name possible NEW work, none run, none registered (Rhea decides): norm-matched control for
  the trained-model key-zeroing ablation (the key part removes 62-76% of W_E's norm, the random part 2-7%); zeroing at the
  0.8 start; gradient share with per-checkpoint keys (no hindsight); sign-test p-values for cited counts; an unstructured
  noise control for cut-then-train; a figure for the hold / zeroing results.

## Dec 7: reproducibility correction; reviewer follow-ups fixed BEFORE any code or run. Decisions by Rhea (Q&A with Claude), wording by Claude
- CORRECTION (reproducibility). The Dec 3 replay (scripts/replay_check.py ct32_zp113_f03_wd3_s4_f0.5_we_four, run by Rhea
  on the Mac) printed "DIFFERENT metrics"; Claude missed it until Rhea pasted the terminal log on Dec 7. Read-out of the two
  metrics.npz files (device VM): T identical (140 steps); every metric within float noise (max |diff|: train loss 4.6e-6,
  test loss 2.1e-5, clean acc 4.8e-4), first differences at evaluations 2-5. So continuations from the same checkpoint
  reproduce to float noise, NOT bitwise; earlier "reproduce exactly" wording (Nov 18 ct15b, Dec 2) is superseded for runs
  made with the current train.py on MPS. Cross-batch comparisons (hold / zero runs vs the ct32 restarts) carry this noise.
- Replay gate (Rhea: "T equal + tolerance"): replay_check.py gains --tol: PASS if T (first clean acc >= 0.95 minus start)
  is equal AND every metric differs by at most 1e-3; run_prand.sh uses it.
- Trained-model ablation controls (57G; Rhea: all three; DESCRIPTIVE, POST HOC - the review raised them after results):
  at each fresh base's last checkpoint, beside the existing key-zeroed and random-zeroed rows: (i) shrink: W_E token rows
  scaled to the norm left after key-zeroing; (ii) random, norm-matched: a random token subspace (QR of a p x p Gaussian,
  rule-47a seed 100 i + 10 s + r, r = 0-2) with its leading m columns zeroed, m = the smallest m whose removal takes at
  least the key part's share of W_E's squared norm; (iii) top-SVD: W_E token rows' top 2K left singular directions
  zeroed. Reported: clean accuracy, training loss, share of norm removed, m. Code src/ablate57n.py -> notes/ablate57n.md.
- Zeroing at the 0.8 start (57F at 0.8; Rhea: key + 3 random draws; DESCRIPTIVE, POST HOC): exactly as 57F except the start
  = each fresh base's ct32 f0.8 start (asserted equal), random draws per base with the rule-47a seeds r = 0-2 (none
  shared). 24 runs, prefix ct57z8. Comparison: ct32_<base>_f0.8_restart. Reported as 57F: T, sustained T, never counts,
  end keys (definition B), K, overlap with the zeroed keys, and the "Fourier circuit" label with the Kmax as fixed Dec 4
  (bases, 0.25 restarts, 0.25 hold runs; not recomputed from 0.8 runs). Rhea's Dec 4 readings (a) and (c) apply as written.
  Code src/zero80_plan.py, src/v57z8_summary.py.
- P-values (Rhea: exact one-sided sign test, Holm across cited counts): the counts to test are fixed now in
  notes/cited_counts.md (every count in the status table and blog outline, written before any p-value is computed), tested
  against chance 1/2 in the direction the count states; Holm-adjusted across all of them. src/signtests.py ->
  notes/signtests.md.
- Figures (text or new descriptive figure; no new metric): rule-16 figure subtitle names the rule-18 random-subspace result;
  measure code names get a key file notes/measure_names.md built from src/open_search.py's docstring (not retyped);
  new src/holdzero_fig.py -> figures/holdzero.png: T per base for restart, key held, random held (3 draws), key zeroed,
  random zeroed (3 draws), at 0.25 (and 0.8 once those runs exist), log y.
- Run order on the Mac: run_dec7.sh (ablation controls, 24 zeroing runs at 0.8, summaries, figure), then run_prand.sh
  (126 runs). Not added: any other start, subspace, threshold or measure.
- Dec 7: src/signtests.py run (device VM, standard library) -> notes/signtests.md: 41 counts from notes/cited_counts.md (list written before any p-value). Holm-adjusted p < 0.05 in 3 of 41 (the three n = 12 counts: r26, r49a, r49b); no n = 6 count can pass after Holm (smallest raw p = 1/64, Holm factor up to 41). Binomial tails checked by hand: 6/6 -> 1/64, 5/6 -> 7/64, 12/12 -> 1/4096.
- Dec 7 code (before any run): scripts/replay_check.py --tol / --compare-only (old version scripts/old/
  replay_check_pre_dec7.py); checked on the existing Dec 3 replay: tol 1e-3 -> TOLERANCE PASS (T = 140 both), tol 1e-5
  -> TOLERANCE FAIL (so the check is not vacuous). run_prand.sh gate uses it (old version scripts/old/run_prand_pre_dec7.sh).
  src/ablate57n.py, src/zero80_plan.py, src/v57z8_summary.py written and tested in the cloud on the fake p = 23 base
  (mechanics only, no result): every script runs; the key-zeroed share in ablate57n equals ablate57's (0.105);
  norm-matched random removals >= that share; zeroed component of W_E 7e-9 at the 0.8 start and 1e-8 after training for
  key and random. Files on the Mac md5-identical to the tested ones. src/holdzero_fig.py (numpy) run in the device VM ->
  figures/holdzero.png (0.25 panel; its points match notes/v57_rule57E.md, v57z_rule57F.md, v57r_rand_draws.md by eye;
  the 0.8 panel appears once the ct57z8 runs exist). notes/measure_names.md built by copying the docstrings of
  src/open_search.py and src/open_search_extra.py. Subtitles: open_search_spikes points to it; checkin_rule16 names the
  rule-18 random-subspace result (text_only_check TEXT-ONLY for both). run_dec7.sh chains everything, then run_prand.sh.
- Dec 7 (registered before running; Rhea: "stage that for next"): drift check on a LONG continuation. run_dec7.sh first
  replays ct32_zp113_f03_tf_s3_f0.25_restart (T = 21150) with replay_check.py --tol 1e-3 -> logs/replay_long.log.
  Reading fixed now: if T matches or moves by tens of steps, float noise does not affect any claim; if it moves by
  hundreds, comparisons whose T differ by less than that move are reported as ties, not orderings. Descriptive; it does
  not gate the later runs.

## Dec 8: path-plane loss surface and four circuit-free views of training (POST HOC, DESCRIPTIVE; decisions by Rhea (Q&A with Claude), wording by Claude)

Written before any code for them exists or runs. Breaks the Dec 3 experiment freeze by Rhea's decision (Dec 8): analysis of
saved checkpoints and metrics only, no training. Purpose: figures and blog widgets only; no pass mark, no verdict, no new
claim; anything seen in them is post hoc. No Fourier basis, key frequency or edit enters any of them.

Run: base zp113_f03_tf_s3 (the rule 57 D base), every saved checkpoint (every 100 steps, step 0 to its last). Its
continuations ct32_zp113_f03_tf_s3_f0.5_we_four and _restart saved only first and last checkpoints (save_ckpts = ends),
so they appear as start / end snapshots only.

- Path-plane loss surface (Li et al. 2018, Sec. 7.2): centre = the last checkpoint; directions = the top two principal
  components of (checkpoint - last checkpoint) over all saved checkpoints, all parameters flattened together;
  coordinates in units of |step-0 checkpoint - last checkpoint|. Grid 41 x 41 covering every projected checkpoint with a
  25% margin (rule 57 D settings); at each grid point training loss and clean test error (rule 57 D evaluation code).
  Reported: share of the path's variance in the two components; each checkpoint's off-plane share (distance from the
  plane / distance from the centre).
- Embedding cloud: W_E's 113 token rows at each checkpoint, minus the last checkpoint's mean token row, projected onto the
  top-3 principal components of the last checkpoint's centred token rows (one fixed set of axes for the whole animation).
  Reported per checkpoint: share of that checkpoint's centred token-row variance inside the 3 axes.
- Answer table: for every pair (a, b) at each checkpoint, correct / wrong and the loss on the true answer; pairs marked as
  training, swapped-training (test pair whose swap is in training) or clean, from split.npz.
- Neuron surface: one MLP neuron's activation (ReLU output at the '=' position) over all 113 x 113 inputs at each
  checkpoint. Proposed choice rule: the neuron with the largest norm of its W_out column at the last checkpoint (ties:
  lowest index). PENDING Rhea's confirmation; not computed until she confirms or changes the rule.
- Path in metric space: each run as a 3-D curve of training loss, test loss (all test pairs; both log scale) and clean
  test accuracy, from metrics.npz, for the base, the 0.5 edit, the 0.5 restart, and the 0.5 wrong-frequency (ct46) and
  random-subspace (ct47) controls. Weight norm is not used: continuation runs did not log it.
Code: src/pathviews.py (checkpoint parts, torch) -> runs/zp113_f03_tf_s3/pathviews.npz, notes/pathviews.md;
scripts/blog_widgets.py (widgets).
- Dec 8 (code, before any run on the real data): src/pathviews.py and scripts/blog_widgets.py (pathplane, cloud, table,
  metricpath) tested in the cloud on a 7-checkpoint copy of the base (mechanics only, no result read): the table's clean
  accuracy equals r57_common.evaluate's at 3 checkpoints (assert); principal directions orthonormal (assert). Two static
  figures of the same registered quantities (no new metric), src/pathviews_figs.py: the path-plane surface as a contour map
  with the path on it, and a ridgeline of the clean-pair loss on the true answer at 10 evenly spaced checkpoints plus t_mem
  and T. Neuron surface still pending Rhea's choice rule (pathviews.py --neuron not run).
- Dec 8, after seeing the Dec 7 batch's logs (decisions by Rhea (Q&A with Claude), wording by Claude):
  (a) Long drift check: replay of ct32_zp113_f03_tf_s3_f0.25_restart gave T = 21100 vs 21150 (50 steps; runs stop
      1000 steps after the grok, so lengths differ; overlapping clean accuracy first differs by > 1e-3 at step 12950 after
      the start). By the reading fixed Dec 7 ("tens of steps -> no effect") float noise does not affect any claim.
  (b) run_prand.sh gate FAILED: replay of ct22_zp97_f03_tf_s0_four_rand0 gave T = 7800 vs 7820 (gate: T equal, metrics
      within 1e-3), so the 126 per-base random draws did not run. Rhea's decision: replay once more with no other change;
      if the gate passes, run them; if not, report them as not run. The gate itself is unchanged.
  (c) Neuron surface: Rhea asked for both proposed neurons in the same view: (1) largest norm of its W_out column at the
      last checkpoint, (2) largest mean activation over all 113 x 113 inputs at the last checkpoint (ties: lowest index for
      both). If both rules pick the same neuron it is shown once and the view says so.
  (b, cont.) The first gate replay is kept as runs/_replay_try1_ct22_zp97_f03_tf_s0_four_rand0 (moved, not deleted) so the second replay writes a fresh folder.
- Dec 8, second gate replay (Rhea's rule above): ct22_zp97_f03_tf_s0_four_rand0 replayed again -> T = 7610 (original 7820,
  first replay 7800). Gate FAILED again, so by Rhea's rule the 126 per-base random draws are reported as NOT RUN. Both
  replays kept: runs/_replay_try1_ct22_..., runs/_replay_ct22_.... Spread of T across the three runs of the same config:
  210 steps (fact only; whether this changes how close comparisons are read is Rhea's decision, not yet made).
- Dec 8, presentation changes to the two path-view figures, made AFTER seeing the first real-run versions (Rhea asked for them
  to be easier to read; same registered quantities, no new metric; src/pathviews_figs.py):
  path map: second panel with clean test error on the same plane (already saved in pathviews.npz), contours at whole powers of
  ten, 31 path dots equally spaced in time with arrows, labels "memorized" / "grokked" / "plateau" (Rhea's wording), shorter
  subtitle. Ridgeline replaced by figures/clean_loss_heatmap.png: share of clean pairs per loss bin at every checkpoint, median
  and quartiles on top; y axis floored at the 1st percentile of all pair-checkpoint losses (values below drawn in the bottom
  row, share stated in the subtitle); a zoom panel from step 25000, a window chosen after seeing the full-run panel. Old
  ridgeline moved to figures/_to_delete/clean_loss_ridgeline_dec8_replaced_by_heatmap.png.
- Dec 8, labels made consistent across the views (Rhea: "clear up confusion"; presentation only, after seeing the views):
  loss heatmap gains a training-pairs row (per-pair training losses were already in pathviews.npz; same axes and colour scale as
  the clean-pairs row); path map's right panel shows clean test accuracy (= 1 - the stored clean test error), teal = good in
  both panels; timeline and run-paths widgets now say that the logged test loss covers ALL test pairs while accuracy is on
  clean pairs; 3-D surfaces label the button "clean test error (1 - clean accuracy)". Neuron widget card showed 1.000 at
  step 0 where the true maximum is 0 (both neurons off for every input): fixed. Widgets built in the device VM by Claude
  (numpy only); wefourier needs torch and is Rhea's to run.
- Dec 9 (presentation only; Rhea asked to see the loss on the way down for the edit runs): wefourier widget gains a "show"
  toggle: clean test accuracy / training loss / test loss (all test pairs), read from each run's metrics.npz; dashed grey
  line in the loss views = the unedited checkpoint's own loss (the restart's first evaluation). No new run, no new metric.
  The weight-space path of an edited run is not available (continuations saved first and last checkpoints only).
- Dec 9 (style only; Rhea): selected buttons and sliders in every widget changed from orange to raddotcom's green (#4caf3f) so controls never share a colour with data. Fixed a drawing bug in the wefourier widget: in the 'full' view the after-edit line was drawn at full opacity instead of hidden (opacity 0 was read as unset); data unaffected.
- Dec 9 (spelling only; Rhea: 'color', not 'colour'): American spelling in all reader-facing text of scripts/blog_widgets.py, src/pathviews_figs.py, tools/runviz (template, README, one comment) and three figure subtitles (src/midpoint_fig.py, src/open_search_spikes.py, src/spectra.py; old versions scripts/old/*_pre_dec9_spelling.py; text_only_check TEXT-ONLY for all three). Also Centre -> Center, centred -> centered, grey -> gray in the widgets. Rebuilt: 9 widgets, the two path-view figures, the open_search_spikes figures (midpoints.png is archived, not re-created). Still to redraw on the Mac: spectra figures; wefourier widget.
- Dec 9: scripts/check_notes.sh reported notes/cut_mechanism.md DIFFERS (Dec 8). Rhea re-ran src/cut_mechanism.py on the Mac: the only difference is the header sentence (line 3): the file said 'wd0.3_s2 excluded as in rule 4', the script writes 'runs excluded by rule 4 are left out'. Every number is identical. The old sentence was stale (wd0.3_s2 is one of the 12 runs in the file's own tables since its 120k rerun). Line 3 replaced with the script's sentence (taken from Rhea's diff; old file notes/archive/cut_mechanism_pre_dec9_header.md), so check_notes.sh should now report it identical. The numpy matmul RuntimeWarnings on the Mac are the Apple-Silicon spurious warnings; outputs equal the committed numbers.
- Dec 9: README.md and notes/project_status.md brought up to date with the Dec 4-9 results (facts quoted from the notes files; no reading added; old versions notes/archive/README_dec2.md, notes/archive/project_status_dec2.md).
- Dec 9, record gaps closed (facts only): (1) rule 56 had no row in notes/project_status.md; added from the Dec 4 entry
  (floor, grid not run), and one sentence in README Limits. (2) The hold result was described in chat and in the review
  doc's peer-review note as "slows 4 of 6 runs and stops one"; notes/v57_rule57E.md gives T longer than the restart's by
  1,280 to 10,160 steps in 4 bases, by 30 steps in 1 (wd3_s4) and never reached in 1 (tf_s5). README and status now say
  exactly that. The same peer-review note said zeroing "does not slow" the runs; notes/v57z_rule57F.md gives longer in 3
  bases, shorter in 3. (3) No widget showed the transfer settings: new transfer.html (scripts/blog_widgets.py
  build_transfer) reads the first table of notes/v_prand.md (recipe, shared seed-0 random, no edit); the per-base random
  draws stay "not run". Open oddity for Rhea: v_prand.md row "width 512 | s7_tmem" has T no edit = 0.
  (oddity explained from notes/v44_rule44_width.md: for width 512, seed 7, the tmem trigger fired at step 5400 = 1.17 of that base's grok step 4600, i.e. after the base had grokked, so the no-edit run starts at clean accuracy >= 0.95 and T = 0.)
- Dec 9: blog post restructured (structure only; Rhea approved the section list and chose to open the post with the
  path views). blog/_posts/2026-04-27-rank-cuts-grokking.md now follows notes/blog_outline.md plus the Dec 4-9 parts:
  14 top-level sections, a [TODO] under each heading pointing to its outline section and notes files; her existing
  bullets, equations and the Future work notes are kept; title and description left for her (YAML comment). Five widgets
  embedded (answertable, rankcut, wefourier, transfer; pathplane3d linked). Previous version:
  notes/archive/blog_post_pre_dec9.md. Post figures refreshed from figures/ (12 files in blog/assets/img/...); the five
  Nov 15-17 copies moved to blog/_stale_figures/*_nov17_copy.png. One table of numbers was placed in the post (trained-
  model ablation, copied from ablate57.md / ablate57r.md / ablate57n.md) and is marked for Rhea to check.

## Dec 10: percent speedups for the talk (POST HOC, presentation units only; no new runs, no new measure)
Decisions by Rhea (Q&A with Claude), wording by Claude. Rhea asked for speedups as percentages instead of steps.
Same numbers already in the notes files, re-expressed; definitions fixed here before the script runs:
- Edit and controls (v32, v47): share of the restart's time saved = 100 * (1 - T_x / T_restart), same base and start;
  also the fold speedup T_restart / T_x.
- Cut-then-train (cut_train.md): time the restart still needed = restart grok step - start step; share saved =
  100 * (restart grok - cut grok) / (restart grok - start step). Negative = slower.
- Hold (v57_rule57E) and zero (v57z_rule57F, v57z8_zero80): percent longer = 100 * (T_x / T_restart - 1).
Script: scripts/pct_speedups.py -> notes/pct_speedups.md (reads the notes tables; computes nothing else).

## Dec 12: class submission (tooling only; no results touched)
- Class repo: github.com/Ced3-han/SDL26Fall-FinalProject; slug 2026-12-15-rm7722-rank-cuts-grokking (Rhea's NetID).
- scripts/make_submission.py copies blog/ (never written) into a clone of the class repo under the slug: date 2026-12-15,
  authors = Rhea Madhogarhia, NYU CSCI-GA.3033-134 (rm7722) (was Anonymous), tags/categories added, iframe paths given a
  leading slash per the class README, only the 12 figures and 5 widgets the post references copied.
- Checked in a scratch clone on the device VM: bin/check_local.sh PASSED (19 files); all 6 cited keys present in the .bib;
  img 2.6 MB, html 2.9 MB in total, every file < 10 MB. Not yet checked: Jekyll build (CI does it on the PR).

## Dec 12: plateau figure grok line (figure fix; Rhea: "we should fix the plateau figure")
- summary_fig1_training.png marked the grok at all-pairs test acc >= 0.95. Now marked at the CLEAN grok (first laser.npz
  checkpoint with clean test acc >= 0.95), the definition used everywhere else; subtitle changed to match. fig1 only;
  fig2-5 and their t_gen untouched. Clean grok steps 17897, 14637, 20602 (seed 1 moves from 14346; seeds 0 and 2 same),
  matching notes/cut_train.md "original run". Old script: scripts/old/summary_figs_pre_dec12_cleangrok.py; old PNG:
  figures/_to_delete/summary_fig1_training_pre_dec12_allpairs_grok.png. Redrawn with scripts/redraw_figs.py.
- Dec 12, checks: scripts/check_figures.py JOBS gain src/holdzero_fig.py and src/pathviews_figs.py (numpy writers that
  were never in the provenance check). Old version: scripts/old/check_figures_pre_dec12_jobs.py.
- Dec 12, reading of the replay spread (the Dec 8 open decision; decision by Rhea, wording by Claude): continuations on
  MPS reproduce to float noise, not bitwise; replays moved T by 0, 50, 20 and 210 steps. Rhea: "it doesn't matter too
  much" - no main claim changes (those effects are thousands of steps). Comparisons whose gap is under a few hundred steps
  (e.g. key part held, wd3_s4: +30 steps; random part held: +90 and +110 in two bases; own vs wrong Fourier at the 0.8
  edit) are described as within replay noise.
- Dec 12: notes/blog_outline.md gains "Questions from Rhea's own notes" blocks at the end of sections 1, 3, 4, 6, 7, 7b and 8
  (her questions from the vault, Stream, Apple Notes and the Oct 8 OH doc, each with a pointer to the data or "open"); the
  Kumar et al., Millière & Buckner and Minegishi et al. pages re-read Dec 12. Old version: notes/archive/blog_outline_pre_dec12_questions.md.

## Dec 12 (night): weight movement from initialization (POST HOC, DESCRIPTIVE; appendix only). Decisions by Rhea (Q&A with Claude), wording by Claude
Rhea approved one no-training readout as a lazy -> rich indicator (Kumar et al., arXiv 2310.06110), after all results were
seen: a NEW measure after results, so it supports no claim and goes in the appendix only. Fixed before the script runs:
- Runs: the 12 base runs (check_figures RUNS12). Every saved checkpoint; ckpt_0 is the initialization.
- Matrices: pos, W_E (embed.weight), W_Q, W_K, W_V (thirds of attn in_proj_weight), W_O (attn out_proj), W_in (mlp_in),
  W_out (mlp_out), W_U (unembed); biases skipped. Plus all of these together.
- Measures per matrix and checkpoint: relative distance from init r(t) = ||W_t - W_0||_F / ||W_0||_F, and norm ratio
  n(t) = ||W_t||_F / ||W_0||_F (needed because weight decay alone pushes r toward 1 as W_t shrinks to 0).
- Time axis: step / clean grok step (first laser.npz checkpoint with clean test acc >= 0.95, as summary_fig1); t_mem =
  first metrics.npz step with train acc >= 0.99.
- Reported (notes/weight_movement.md): r and n at the checkpoints nearest t_mem, 0.25, 0.5, 0.8, 1.0 x grok and the last
  checkpoint, per run, plus medians over runs. Figure figures/weight_movement.png: r vs step / grok, one panel per matrix,
  thin line per run, thick median. No pass mark, no threshold, no comparison is tested.
- Code: src/weight_movement.py (torch; runs on the Mac). Tested on one run in Claude's sandbox before Rhea runs it.
- Dec 13 (labels only; Rhea: "relabel with plain names"): src/laser_run_fig.py title/subtitle use plain names (no rule
  numbers; "clean grok step" instead of t_gen) and the top panel labels the dotted line "memorized" and the dashed line
  "grokked"; legend moved to center left so the labels do not overlap. scripts/text_only_check.py: TEXT-ONLY vs HEAD. Redrawn with scripts/redraw_figs.py (12 per-run figures; the
  dated Nov 17 snapshots kept, their _dec2 copies replaced). Old script: scripts/old/laser_run_fig_pre_dec13_plainnames.py.
- Dec 13 (Rhea): figures/archive_stale/summary_fig3_q3_removed.png and summary_fig5_q2_rank.png moved to figures/_to_delete/ (*_stale_nov9.png); reasons in archive_stale/README.md.
- Dec 13 08:17: src/weight_movement.py run by Rhea on the Mac (12 runs) -> notes/weight_movement.md, figures/weight_movement.png, runs/<r>/weight_movement.npz. Clean grok steps match notes/cut_train.md for tf_s0-2. Readings are Rhea's.
- Dec 13: presentation_figures/ = copies of the talk figures, named by slide number of Rhea's Google Slides scaffold (README inside). No figure changed.
- Dec 13 (Rhea: "move all corrected figures into figures"): figures/two_timescale.png redrawn from src/two_timescale_fig.py with scripts/redraw_figs.py (plain legend; byte-identical to notes/check_figures_diffs/two_timescale_redraw_dec10.png). Old Nov 24 file: figures/_to_delete/two_timescale_nov24_stale_legend.png (folder re-created; the earlier figures/_to_delete/ was no longer there on Dec 13). summary_fig1_training.png and the 12 *_laser_2K figures were already corrected in figures/.
- Dec 13 (Rhea): blog/assets/img copies of summary_fig1_training.png and two_timescale.png replaced with the corrected figures/ versions; all 12 blog figures now match figures/.
- Dec 13 (Rhea): loose figures/summary_fig3_q3_removed.png (Dec 2, untracked, withdrawn figure) moved to figures/_to_delete/summary_fig3_q3_removed_dec2_loose.png.

## Dec 13: src/arch_diagram.py (presentation schematic; no data, no results). Decision by Rhea, wording by Claude
- Schematic of the 1-layer transformer as built in src/model.py (W_E + pos -> W_Q/W_K/W_V, W_O -> W_in -> ReLU,
  512 neurons -> W_out -> W_U; bracket W_L = W_U W_out). One PNG per slide role in presentation_figures/keys/
  (orange = matrix changed by the experiment, blue = what is measured): plain, read_we, train_all, cut, cut_measure,
  cut_train, neurons, open_search, grad_we, edit, holdzero, edit_trace, all_weights. Rhea asked for one key per slide.
- Dec 13 (later): redrawn as a residual-stream diagram (4 attention heads each with W_Q W_K W_V, then W_O; + nodes where attention and MLP add back; W_L shown as a dashed link W_out to W_U); PNG + SVG. Earlier version kept in scripts/old/arch_diagram_pre_dec13_v2.py.
- Dec 13 (later 2): matrices drawn as grids with their weight shapes, colored with summary_figs.py CUT_COLORS (W_E pink, W_in amber, W_out blue, W_U orange, W_L green; attention/W_O grey); insets sketch the rank-k cut (U Sigma V^T, top k kept), the Fourier edit and hold/zero (illustrations, not data). Previous version: scripts/old/arch_diagram_pre_dec13_v3.py.

## Dec 13 (night): recolor ALL figures to the raddotcom palette (STYLE ONLY). Decisions by Rhea (Q&A with Claude), wording by Claude
- Baseline commit 46eceb0. New src/palette.py = raddotcom colors as in an earlier an earlier project/src/common.py
  (raddotcom src/lib/theme.js), plus a matrix mapping chosen by Rhea: W_E orange #ff8c42, W_U teal #4ecdc4, W_out blue
  #3498db, W_L green #4caf3f, W_in yellow #feca57, neurons purple #9b59b6; roles: accuracy neon green #39ff14 (Rhea),
  loss red #e74c3c, training grey #999999, ink #333333; edit orange, wrong frequencies teal, random subspace blue,
  restart/uncut #333 (as in the blog widgets). Rest share is a neuron measure -> purple. Old palettes: Dec 6 dataviz
  palette in summary_figs.py (W_E pink etc.) and matplotlib tab colors.
- Check: scripts/fig_data_check.py vs HEAD must print SAME for every edited script (only colors may change);
  torch scripts are checked on the Mac. Old script versions: git 46eceb0.
- Dec 14 (UTC) progress: fig_data_check SAME for all 22 numpy writers (two_timescale, holdzero, aligned, all_measures, checkin, figs_report, rule15_time, transition, laser_run_fig x12, summary_figs, wd, midpoint, progress, open_search_rsa, pathviews_figs, open_search_spikes, posthoc_checks, dynamics_scan); redrawn with scripts/redraw_figs.py. Accuracy lines neon #39ff14 at lw 2.4 (Rhea). Torch writers edited, NOT yet checked or redrawn (need the Mac): bezier51, landscape57, mode_conn, laser_timing, postcut_trace, sharpness, svdirs54, spectra, filmstrip_fig, laser (nanda), interp, laser56, measures, pythia_edit, slide_circle, weight_movement.
- Dec 13: src/edit_vs_cut_fig.py -> presentation_figures/edit_vs_cut.png: schematic of LASER cut (U_k U_k^T W) vs W_E Fourier edit (B B^T W_E) on one toy matrix; illustration, not run data.
- Dec 14: Mac fig_data_check vs HEAD 229a535: SAME for mode_conn, landscape57, laser_timing, postcut_trace, sharpness, svdirs54, spectra (25), filmstrip_fig, barlow_r; weight_movement SAME is vacuous (its recolor was already in 229a535) but git diff 46eceb0..229a535 shows one color string only; slide_circle FAILED in the check (needs a checkpoint argument), git diff shows color strings + palette import only.
- Dec 14: caption color words updated to match (mode_conn red->orange, laser_timing blue/red->light blue/coral, rule15 blue band->grey, spectra grey->neon green accuracy, svdirs54 key orange/non-key grey); laser.py k* line #e74c3c. rule15 redrawn in VM; the torch four need a Mac redraw.
- Dec 14: recolored copies refreshed in presentation_figures/ (all but s06b grad57, s08c bezier51, appendix laser_timing + mode_conn, which wait for a Mac redraw). Added s01_title_path_plane.png (= figures/pathplane_contour.png) for the title slide.
- Dec 14: blog images refreshed with the recolored figures (11 of 12; bezier51.png waits for the Mac redraw).
- Dec 14: 17 slide images in the Google Slides deck replaced with the recolored versions (uploaded by the Drive connector to the Drive folder presentation_figures_recolored_dec14, link-shared only during the swap, now Restricted and verified). Not yet replaced: slide 6 grad57, slide 8 mode connectivity (bezier51), appendix laser_timing and mode_conn, and Rhea's own slide-4 image.

### Dec 14 — layer keys and title path plane placed in the deck
Decisions by Rhea (Q&A with Claude), wording by Claude.
- Rhea approved ("yes, I want those") placing a layer key on each main slide and the path-plane image on the title slide.
- Keys (presentation_figures/keys/, from src/arch_diagram.py), top right, 120 pt wide: s2 key_train_all, s3 Method key_plain, s4 key_cut_measure, s5 key_cut_train, s6 key_open_search, s7 key_edit, s8 key_all_weights.
- Title slide: s01_title_path_plane.png (= figures/pathplane_contour.png) under the subtitle, caption "one run (seed 3), post hoc".
- Appendix laser_timing and mode_conn images replaced with the recolored copies.
- Drive folder presentation_figures_recolored_dec14 set back to Restricted; permissions checked (owner only).
- Still pending: grad57 and bezier51 (s06b, s08c, blog bezier51.png) after the Mac redraw finishes.
- Dec 14 (later): Mac redraw done (bezier51 08:10, grad57 08:12). Copied to presentation_figures s06b / s08c and blog bezier51.png (md5 match); deck images img_s06_..._grad57 and img_s08_..._mode_connectivity replaced; Drive folder restricted again (owner only). All deck figures now recolored.
- Open look issues (not fixed): bezier51 right panel symlog ticks print as 6.10419e-1 / -2.90674e-2; grad57 tf_s3 (#45b7d1) and wd3_s3 (#3498db) are two similar blues.
- Dec 14 cosmetic fixes, no rerun (Rhea: "no rerun but cosmetically fix them"):
  - grad57: new src/grad57_plot.py redraws figures/grad57.png from the saved runs/<base>/grad57.npz (no recompute). Six distinct run colors (tf_s3 #4ecdc4, tf_s4 #ff8c42, tf_s5 #4caf3f, wd3_s3 #3498db, wd3_s4 #9b59b6, wd3_s5 #e74c3c); same colors added to src/grad57.py. Old script in scripts/old/grad57_pre_dec14_colors.py.
  - bezier51: curves are not saved, so the PNG itself was edited: the two end tick labels on the right panel (6.10419e-1, -2.90674e-2) were replaced with "0.61" and "-0.03" (the same axis limits, rounded). No data pixels touched. Pre-edit PNG kept as figures/bezier51_raw_ticks.png. src/bezier51.py now formats these ticks itself for any future run (old copy scripts/old/bezier51_pre_dec14_ticks.py).
  - Both swapped into the deck (s06b, s08c) and the blog bezier51.png; Drive folder restricted again (owner only).
- Dec 14: Method slide gets an equations image (Rhea: "yes, add the math image"): src/method_eqs_fig.py -> presentation_figures/s03_method_equations.png/.svg (rank cut, Fourier edit, hold/zero, clean pairs, T, share saved; no data). Placed on slide 3; Drive folder restricted again.
- Dec 14: Rhea asked to collect her own ideas and analysis into the speaker notes. Added at the top of the notes on slides 5, 6, 7, 8, 9, 10, 11, labeled: quotes are hers (from this file and notes/idea_lineage.md: "cuts help cleanup", "do spikes across all measures line up with the grok?", "description, not mechanism", "Are these things tied or just correlations?", "so it's an ablation", the Dec 4 pre-result reading for zeroing, "the delay lives mainly in W_E", "Did we even try LASER in an LLM?"); other lines are Claude's paraphrase of her Dec 13-14 questions (gel-electrophoresis view, ball/acceleration and deep-valley questions, multiple solutions, known-structure speedup, algorithm discovery, mid-training vs init). Each paired with the facts that bound it.
- Dec 14 deck cleanup (Rhea chose all four: clear slide bodies, reorder notes, fix title typos + blank slide, draft titles for approval):
  - Working notes and class-template text on slides 2, 4, 5, 12 moved into each slide's speaker notes ("[Moved from the slide, Dec 14 cleanup]"); slide 6's working title copied into its notes (title kept until Rhea approves a new one). Slide 2 left header now "Grokking"; slide 4 title keeps Rhea's two questions, reminders moved to notes.
  - Speaker notes on slides 1-12 reordered: SAY (Rhea's story, ideas, questions) -> GRAPH-BY-GRAPH SCRIPT -> BACKUP facts (Claude). No lines dropped (checked line by line). Slide 1 notes gain a script for the title path-plane image; slide 8's stale "bezier51 pixel check" line updated. Verbatim backup of all notes before the change: notes/archive/speaker_notes_before_dec14_cleanup.md.
  - Title typos fixed (interpretability, rule, LASER); blank slide moved to the very end.
- Dec 14 (Rhea: "yes"): figure-level layer keys placed next to the figure they describe: s2 key_read_we (under the circle figure), s5 key_neurons (beside neuron redundancy), s6 key_grad_we (under grad57), s7 key_holdzero (under hold/zero) and key_edit_trace (above the first-1000-steps figure). edit_vs_cut.png (illustration, not run data) placed on the Method slide right of the equations. Drive folder restricted again (owner only).
- Dec 14 (b) deck consolidation (Rhea: "read all my notes to myself and you and address them, consolidate slides and notes"):
  - Order now: title, review, method, rank, initial conclusion, observation (spike plot), cut-vs-edit, final results, final results (cont.), other observations, future work, impacts & open questions, recap, QUESTIONS?, appendix. Open-questions slide merged into impacts (deleted after its text and notes moved). Results split in two (duplicate slide; notes split by graph).
  - Method slide: labels and plain text as slide text, math only as images (src/method_eqs_rows.py -> presentation_figures/method_rows/eq_*.png); cut/edit equations dropped there (they are on the cut-vs-edit slide).
  - Arrows + boxes on the spike plot (rows four/w_e, erank/w_l, four/w_u and their cluster at the grok line), with a callout.
  - Each of Rhea's in-notes questions answered in place ("[Claude, Dec 14, re: ...]"); answered working-note blocks removed from notes; verbatim backup: notes/archive/speaker_notes_before_dec14b_consolidation.md.
  - "DONT READ:" section appended to the notes of 11 slides (Rhea's request): each of her readings marked supported / partly / not tested, plus what every axis, mark, line and color means. Flags raised there: log x-axis hides plateau length; circle plane holds 29% of W_E; six-panel figure appears in two color versions (rank slide vs initial conclusion); first-1000-steps figure shows all base runs, quoted numbers are tf_s0; orange means 'wrong frequencies' in edit-vs-controls but 'the edit' in two-timescale/first-1000 and transfer uses blue for the edit.
  - Drive folder restricted again (owner only).

## Dec 14 (Claude): rank-slide swap, results color note, per-run table
- Rank slide: old-color six-panel (h5a4ca5dda51ec545_4_0) replaced with recolored s05c (Drive 1DD2blA-lFxne5XBfuqBYYexNIWRjbtRB), same position.
- FINAL RESULTS: bold 11 pt note s07_color_note: "Colors: TOP figure orange = WRONG frequencies, blue = own. BOTTOM figures orange = THE EDIT, blue = random."
- FINAL RESULTS: per-run table image img_s07_per_run_table (src/per_run_table_fig.py -> presentation_figures/s07_per_run_table.png, from notes/v47_rule47a_rand.md; 18 rows; wrong/random = mean of 3 draws). First-1000-steps figure shrunk to 3.0M wide; edit-trace key moved under it.
- Drive folder set back to Restricted, verified owner-only.
- Rhea approved: title-slide notes "Which means" line replaced with "dots equally spaced in time, so bunched dots mean the weights barely moved over those steps; the run is slow here" (the old "getting closer to the optimized solution" is unsupported: 2D projection, no distance-to-final measured). Method Restart row now "same checkpoint, no edit, fresh optimizer, keep training" (checkpoints hold no optimizer state). FINAL RESULTS notes: new BACKUP block from the Dec 3 OH doc (fresh optimizer, re-memorize then generalize, 34% chance bar, ~27% batch variation).
- Rhea approved: SHORT SAY drafts (labeled Claude, Dec 14) inserted at the top of the notes on 13 main slides, about 735 words total (~6 min); readings left as [your reading] where she has none; her notes untouched below.
- Dec 14 (Rhea approved): every main slide's notes rewritten to two sections, SPEECH (segues from the previous slide) + BACKUP (facts, anatomy, checks merged from old SAY/script/BACKUP/DONT READ). Full prior notes in notes/archive/speaker_notes_before_dec14c_two_sections.md. Aligned six-panel figure removed from INITIAL CONCLUSION (kept on the rank slide). RECAP notes: 'any Fourier basis saves 75-98%' corrected to own frequencies (75-98% is own, 18 cells).
- Dec 14 (Rhea approved): RECAP slide text 'any Fourier basis' -> 'its own Fourier frequencies ... wrong frequencies work almost as well'. INITIAL CONCLUSION: rest-share and neuron-redundancy figures enlarged to the left column's full width; neuron schematic (fkey_s05_neurons) shrunk to fit below. No stray 'B' on RECAP (was a truncated print of 'But').
- Dec 14 (Rhea approved) overstatement fixes: RES (CONT.) speech 'but some Fourier circuit is' -> 'the network just finds others'; FINAL RESULTS speech adds 'in 5 of 6 runs'; rank speech separates this run (15-25) from 12/12 above 2K; IMPACTS slide adds '(shown in modular arithmetic)'; FUTURE WORK drops unsourced '(prior work's method mostly fails here)'; results table header 'Random', 10 pt header row, caption 'Median % of the restart's time saved'.
- Dec 14: slide_circle CHECKED (cloud rerun of src/slide_circle.py on runs/zp113_f03_tf_s3/ckpt_30000.pt; nothing written to repo): image reproduces (4% pixels differ = font rendering only); measured angles 10/30/40 from number 0 = 63.6/78.3/29.1 vs 64/79/30 /113 turn; plane holds 29.4% of W_E squared norm; W_E top frequencies by power 29, 11, 41, 23 (0.292/0.244/0.225/0.114); radius CV 0.07. Results-table caption render checked.
- Dec 14 (Rhea approved): speeches on slides 2-10 rewritten to address her inline comments and mention every figure and schematic on each slide; REVIEW speech explains Nanda's 3 steps; cut-vs-edit explains why singular values and Fourier power are comparable (BACKUP: Eckart-Young, Parseval, bar scales differ); rank slide BACKUP maps proposal/TA/professor questions to where they are answered. Correction: cut-then-train figure shows 33/36 below zero (2 above, 1 tie), not 34. Grey 1.5 pt outlines on all schematics; orange 2.25 pt highlight boxes (hl_*) on slides 2, 4, 5, 8, 9, 10.
- Dec 14 (Rhea approved): speeches on slides 1-5, 7-9 rewritten from her edits and inline questions (rank-slide takeaway; INITIAL CONCLUSION 'cut never helps grok faster' corrected: cut alone doesn't clean up, cut-then-train does speed up but random subspace matches; neuron-redundancy segue; cut-vs-edit 'why it matters'). Color words in notes (grey/orange/green/purple/blue lines and markers) set in the matching color, bold. Slides 3 and 6 wording fixes.
- Dec 14 (Rhea approved): moved to appendix: OTHER INTERESTING OBSERVATIONS slide, new appendix slides 'gradient share on W_E' (grad57) and 'first 1000 steps after the edit' (duplicated from OBSERVATION / FINAL RESULTS, then removed from the main slides); tiny neuron schematic removed from INITIAL CONCLUSION. Speeches on slides 1-9 + RECAP rewritten with [POINT: ...] tags and MEANING lines; RECAP states findings on rank cuts, W_E and the edit, and the proposal (cut W_E to its strongest frequencies, not output-matrix rank). Claude mentions removed from appendix notes. Spoken length now ~2,050 words (~13-14 min at 150 wpm).
- Dec 14 (Rhea approved): LASER-slide and INITIAL CONCLUSION speeches cut to the transition (first test: cut doesn't generalize early; answer: cut isn't cleanup, speedup generic). 2K, rest-share, neuron-redundancy, 18-53% and shrink lines moved to those slides' BACKUP; rest-share highlight box removed from the LASER slide. RECAP ends with 'you need to know what shape the answer takes, not where in the network it's computed.'
- Dec 14 (Rhea approved): RESULTS (CONT.) speech condensed to two points (zeroing late: those frequencies not needed, it builds others; recipe transfers without hindsight); hold, colors and 20%-data lines moved to BACKUP with a 'careful' note; boxed-x highlight removed. Color audit of all speeches: every color word that names a graph element is colored, 'grey diamonds' fixed.
- Dec 14 (Rhea approved): neuron-redundancy figure moved to a new appendix slide (appx_neurons, enlarged, with its boxes and BACKUP); INITIAL CONCLUSION rest-share figure enlarged. Two-timescale figure on FINAL RESULTS enlarged into the freed space. Highlight boxes resized correctly (API stores shapes as 3,000,000 EMU x scale; earlier hl_s05_run1 and hl_s08_flat transforms had blown up and were fixed). Speech coloring extended to accuracy/series phrases (training accuracy grey, all-pairs test orange, clean test neon, uncut neon, W_U-cut accuracy teal, own blue, wrong orange, random teal).
- Dec 14 (talk given): Prof. Sharma liked it; feedback: cut the LASER parts of the experiment or move them to the appendix as a mention; the motivation should be about how we can get to generalization (faster).
- Dec 14 (Rhea approved): blog draft reordered per Prof. Sharma's feedback: intro reframed around getting to generalization sooner; new section 'Where is the delay?' (open search); key-part section before the recipe; LASER background + 'Rank cuts are not the cleanup' moved to Appendix > LASER rank cuts. Prose untouched (still TODO skeleton). Backup: notes/archive/blog_post_before_dec14_reorder.md.
- Dec 14 (Rhea approved): blog draft filled from her speaker notes, talk and chat answers + notes/*.md numbers (all sections drafted; 21 TODOs left: title/description DRAFT, figure captions for 4 widgets, open-search figure copy, recipe calibrated values, rule-37 alpha, lam_max rho, two related-work wordings, ablation table check, AI-use edit, early-signals section). Backup: notes/archive/blog_post_before_dec14_fill.md. CORRECTION propagated to deck: re-init 'trained W_E + fresh rest' is 4.3-35x (Nov 27 correction), not 4-43x (slide 8 speech, recap speech, slide 8 backup).
- Dec 14: palette audit of every blog and presentation figure (pixel check against matplotlib tab10): only the open-search spike plot still used tab10 run colors. src/open_search_spikes.py now uses palette.CYCLE (old script scripts/old/open_search_spikes_pre_dec14_palette.py); reran holdout and explore postmem: notes outputs identical (diff), figures recolored; old PNGs/notes in notes/archive/dec14_palette/. Copied to presentation_figures/s06_..._CODE_NAMES.png and blog open_search.png (now in 'Where is the delay?'). Deck image NOT swapped yet.
- Dec 14 (Rhea approved): src/figs_report.py recolored to the palette roles (edit/own/recipe orange, wrong teal, random blue, no edit grey; old script scripts/old/figs_report_pre_dec14_roles.py; layout masks identical to the old PNGs). report_actII / report_transfer copied to presentation_figures s07a/s07b and the blog. Deck: s07a, res2_transfer and the open-search image replaced (Drive folder link-shared during the swap, then Restricted, verified owner-only); FINAL RESULTS color note now 'orange = THE EDIT (own frequencies), teal = wrong, blue = random' on every figure; speeches, backups and blog captions updated and recolored.

- Dec 14: blog Background gained "Low rank and what a network needs" (LoRA, intrinsic dimension, nuclear norm framing; DRAFT for Rhea). .bib: +hu2022lora, li2018intrinsic, aghajanyan2021intrinsic (authors from arXiv/ACL pages; venues ICLR 2022, ICLR 2018, ACL-IJCNLP 2021). Backups in notes/archive/*_before_dec14_lowrank.*
- Dec 14: blog +Related work sentence and +Acknowledgments (Welch Labs, 3Blue1Brown, Plato's Key; DRAFT). .bib +cheng2026platoskey (authors/date from the post page). Backups notes/archive/*_before_dec14_platoskey.*
- Dec 14: blog title/description set to Rhea's wording (verbatim); TODOs filled with [QUOTED from ...] source text, not rewritten. Backup notes/archive/blog_post_before_dec14_quotes.md
- Dec 14: Background low-rank ending no longer claims number of directions does not matter (K never swept for addition); Future work +K sweep (multiplication K check numbers from notes/v36_kcheck.md). Backup notes/archive/blog_post_before_dec14_kfix.md
- Dec 14: Future work +subsection "Why it might matter" (ideas list; DRAFT). Backup notes/archive/blog_post_before_dec14_impact.md
- Dec 14: new section "Which parts of the transformer drive the delay" (DRAFT; causal vs observed vs no signal; re-init 4.3-35x corrected value). Backup notes/archive/blog_post_before_dec14_components.md
- Dec 14: src/open_search_export.py (per-run spike JSON + notes/open_search_spikes_perrun_holdout_postmem.md: all 8 measures split 3-3 split by weight decay, wd3 at grok; POST HOC), src/fig_gels.py -> figures/open_search_gels.png, src/build_spikeanim.py -> spikeanim.html widget; blog: gels + widget + descriptive paragraph after open_search figure; new section "Predictions that failed" (from project_status.md). Backup notes/archive/blog_post_before_dec14_gels.md
- Dec 14 figure audit: gels and spike widget moved to absolute training steps (log) with per-run grok lines (old relative-x versions: notes/archive/open_search_gels_relative_dec14.png, scripts/old/*_pre_dec14_logsteps.py); holdzero dots colored by role (restart grey, key orange, random blue); report_actII/transfer y labeled log scale with readable ticks; checkin_rule16 y label no longer overlaps subtitle; captions of aligned_average and open_search note per-run stretching. Old scripts scripts/old/*_pre_dec14_audit.py, old PNGs notes/archive/dec14_audit/. NOT fixed (needs a torch run on the Mac, refits curves): bezier51 panels have different y scales.
- Dec 14: gels + spike widget: one color per run (blues = wd 0.3, warm = wd 3), grok lines labeled s0-s2, legend lists each run with its grok step. Old scripts scripts/old/*_pre_dec14_runcolors.py
- Dec 14: SUBSET=1 python src/fig_gels.py -> open_search_gels_main.png (12 pre-registered + exploratory with largest spike at the grok in >= 3/6 runs: 22 of 53) in main text; full 53-row gels moved to the appendix.
- Dec 14: gels split in two: SUBSET=1 -> open_search_gels_main.png (22, main text), SUBSET=2 -> open_search_gels_rest.png (other 31, appendix).
- Dec 14: src/fig_plateau_story.py -> figures/plateau_story_scaled.png (x = share of each run's plateau) and plateau_story_steps.png (log steps). four/w_e at the grok 0.612-0.719 in all 6 held-out runs; crosses tau 0.192 at 0.26-0.52 of the plateau. Scaled figure in main text after the spike widget, steps version in the appendix (DRAFT).
- Dec 14: fig_plateau_story.py adds plateau_story_aligned.png (x = step / t_gen, log: groks aligned, curves shifted not stretched); y-axis labels added to all three versions; aligned version in the appendix after the steps version.
- Dec 14: novelty check (notes/novelty_check_dec14.md) folded into the draft: Liu 2022 sentence (Related work), "What is new here, to our knowledge" + "What others have seen in aggregate" paragraphs (DRAFT), TO CHECK comment block, Welch Labs citation in Acknowledgments. .bib +verma2026regimes, xu2026multitask, li2026lowrank, welchlabs2025complex. Backups notes/archive/*_before_dec14_novelty.*
- Dec 14: source check of the novelty-search papers (pages fetched): Liu quotes, Verma, Xu, Li confirmed; Sivasankar v3 withdraws v2 claims -> removed from the neuron-correlation sentence; Nanda App. D.1 numbers contradict its text (open). Draft TO CHECK block replaced by SOURCE CHECK; notes/novelty_check_dec14.md +Source check section; .bib notes updated. Backup notes/archive/blog_post_before_dec14_sourcecheck.md
- Dec 14 cleanup: removed stale front-matter comments (old title/description, done TODO, commented authors template), the TEMPLATE NOTES and DRAFT FILL comment blocks; moved unused blog assets (full 53-row gels PNG, 6 unused widgets) to notes/archive/unused_blog_assets_dec14/; blog/.DS_Store to _to_delete/. Backup notes/archive/blog_post_before_dec14_cleanup.md
- Dec 14: embedcloud and neurons3d widgets restored from notes/archive/unused_blog_assets_dec14/ as collapsible pop-ups (<details>, loading=lazy): embedding cloud after the plateau-story paragraph, neuron surfaces at the end of "Which parts of the transformer drive the delay". Backup notes/archive/blog_post_before_dec14_popups.md
- Dec 15: blog/_stale_figures (10 Nov 15-17 PNG copies, none used by the post) moved to notes/archive/stale_blog_figures_nov/ so it stays out of the course PR; earlier lines above that name blog/_stale_figures now mean this folder.
- Dec 15 (cosmetic only): darkened the raddotcom palette, same hues (map in notes/archive/pre_darken_dec15/color_map.json: e.g. orange #ff8c42->#e8711c, teal #4ecdc4->#1fa89f, blue #3498db->#1f6fb2, accuracy #39ff14->#2bc416). Applied to src/palette.py, the blog figure scripts, scripts/blog_widgets.py and the six built widget HTMLs (text replace); reran figs_report, holdzero_fig, checkin_figs, aligned_fig, two_timescale_fig, summary_figs (seeds 0-2), pathviews_figs, fig_gels (all three), fig_plateau_story, build_spikeanim, open_search_spikes (HOLDOUT=1 POST_MEM=1; notes output unchanged). Blog PNGs copied in. NOT redone: bezier51.png (needs torch). Old scripts scripts/old/pre_darken_dec15/, old PNGs and widgets notes/archive/pre_darken_dec15/.
- Dec 15: addressed Rhea's inline notes in the blog draft (her edited version saved as notes/archive/blog_post_rhea_edits_dec15.md): fact-checked grokking vacation story (Quanta 2024), setup table vs Nanda et al., answers to her bracketed questions, "recipe" renamed "method" in prose, figures (figs_report, fig_plateau_story) and transfer widget; pseudo-code for the method; Discussion section (DRAFT); predictions-failed restored as subsection with neuron-redundancy pop-up (barlow_r.png replotted by src/barlow_r_replot.py, y label no longer clipped); TOC rebuilt from headings and quoted; .bib +ananthaswamy2024grok, nosek2018preregistration, barak2022hidden, huh2024platonic.

## 2026-12-15 (afternoon)
- Post: architecture keys at 7 section starts; Setup "Interventions" bullet (cut, edit, hold, zero, restart); 0.95 sentence now cites steepness (0.5->0.99 within median 4.7%, max 6.8% of grok step, 12 base runs, open_search.npz); alpha defined with 0.25/0.5/0.75 numbers; failed-prediction figure pop-ups (summary_fig5_q2_rank, svdirs54, checkin_rule15, laser_timing, sharpness copied to blog img); 7 QUOTED fills rewritten as prose; spelling pass on Rhea prose (typos/caps only). Backup: notes/archive/blog_post_before_dec15_spelling.md
- Slug renamed to 2026-12-15-rm7722-whats-the-delay (post, bib, img/, html/; date 2026-12-15). Backup notes/archive/blog_post_before_slug_rename.md
- Submission files in submission/: 2026-12-15-rm7722-whats-the-delay.html (standalone preview, 16.5 MB), -rendered.zip (index.html + assets), -source.zip (post with HTML comments stripped, bib, img, html). Raw zip with comments: -source-raw.zip (not for submission). Old failed zip temp files moved to _to_delete/.
- Removed visible markers (description ??, low-rank ?? note, 2 QUOTED in Related work rewritten from notes/citations_dec2.md, 3 TODOs). Backup notes/archive/blog_post_before_dec15_markers.md
- Removed file paths/rule numbers/run codes from visible post text and widget captions (backups notes/archive/blog_post_before_dec15_markers.md, notes/archive/widgets_before_dec15_clean/). Threshold sentence now cites mirage_checks.md section A (4-6/6 at every T).
- Dec 15: figure titles (Figure 1-30, bold, above each figure), pathplane moved under the title, failed-predictions table colored (red x / amber ~), embedcloud suggested views + ring sentence (ring metric sd/mean of PC1-2 radius: 0.49 at 10k -> 0.39 at 24k -> 0.14 at 28k; grok 27,700). Backups notes/archive/blog_post_before_dec15_figtitles.md, embedcloud_before_views.html
- Dec 15: added "What is a group" pop-up (group axioms, Z_p, S_5, representations; irreps of S5 dims 1,1,4,4,5,5,6) in Fourier circuit section; S5 in Jeong sentence links to it.
- Dec 15 afternoon: moved "Which parts..." before negative results; headline table colors; sparse-subnetwork sentence (frankle2019lottery, minegishi2023bridging); answer table 600px wide; key-grid cell-count note; new figures edit_vs_cut, grad_share_we (+grad57 table), post_edit_first1000 (crop of s07e top row), freq_final_keys, holdzero_schematic, method_timeline (src/blog_extra_figs.py); pop-up tables from pct_speedups, keys55, robust55 55b, mode_conn summary, pythia_edit, signtests, transition_windows; gels now stretched plateau axis (src/fig_gels.py ALIGN=1; old steps version in a pop-up). Edit script scripts/old/blog_bigedit_dec15.py; backup notes/archive/blog_post_before_dec15_bigadd.md
- Dec 15: embedcloud ring/order chart + color-by-29a toggle (ring = 1 - sd/mean radius in PC1-2; order = |mean exp(i(theta - 2pi 29a/113))|; k=29 best fit 0.994 at end, next 0.05; order >= 0.9 at 24,900, ring >= 0.8 at 26,700, grok 27,700; backup notes/archive/embedcloud_before_ring.html). "Try it" lines before all 7 widgets. Backup notes/archive/blog_post_before_dec15_tryit.md
- Dec 15: "edit" (W_E edit) colored orange+bold in prose (107 places; not in headings, math, code, links, "no edit"); freq_final_keys wrong-frequency color purple -> teal to match the edit widget. Backup notes/archive/blog_post_before_dec15_editcolor.md
- Dec 15: AI-use sentence on exploring visualization techniques (Rhea). Added notes/blog_figure_sources.md (figure -> script -> manual step map).
- Dec 15: per-run open-search raster, spike animation, plateau-story steps/aligned moved into pop-ups (worse duplicates of shown figures); embedding caption adds angle = addition and size note; colored random subspace (blue), no edit/restart (grey), wrong frequencies (teal), bold. Backup notes/archive/blog_post_before_dec15_dedupe.md
- Dec 15: headline row "which frequencies" recolored amber (mixed): frequency identity matters little, Fourier vs random matters.
- Dec 15: "m-g plateau" colored hot pink #d6336c, bold (not in headings/figure titles).
- Dec 15: grad57 pop-up split into three tables (gradient / update / weights).
- Dec 15: "the figure/widget below/above" now name the figure number (11 places); heading renamed "Holding or zeroing the embedding's key part during training". Backup notes/archive/blog_post_before_dec15_figrefs.md
- Dec 15: all 18 tables numbered (Table N titles; pop-up summaries carry the number); "does the method still win" table reorganized to one row per setting (vs random / vs restart x groks first / stays grokked). Backup notes/archive/blog_post_before_dec15_tables.md
- Dec 15: verb uses of edit un-highlighted (edited/editing/"to edit"/"edits W_E"); color tags removed inside HTML comments; method block labeled pseudocode with pointers to src/recipe_plan.py and apply_cuts in src/train.py; time trigger = nearest saved checkpoint. Backup notes/archive/blog_post_before_dec15_verbs.md
- Dec 15: figures for hard tables (src/blog_table_figs.py: tbl_removal, tbl_lasting, tbl_signtests, tbl_transition; pythia_edit.png reused); caption color words colored (40); color key box under Figure 1; figure references renumbered. Backup notes/archive/blog_post_before_dec15_tblfigs.md
- Dec 15: grok_circle (crop of presentation_figures/s02_grokking_slide_circle_UNCHECKED.png, checked Dec 14) floated right in "Grokking and the cleanup phase"; composite-moduli widget (src/build_composite_widget.py -> composite.html) in Table 12 pop-up; figures renumbered. Backup notes/archive/blog_post_before_dec15_circle.md
- Dec 15: aligned_average recolored to one neutral color (src/aligned_fig.py; old in scripts/old/aligned_fig_pre_dec15_neutral.py); method_timeline: edit = orange, unedited accuracy = black; tbl_transition: accuracy black, measures blue (no clash with color key).
- Dec 15: plain-text section mentions linked (Setup, appendix x2, Limitations). Backup notes/archive/blog_post_before_dec15_seclinks.md
- Dec 15: citation/footnote pass: 8 footnotes (key frequencies, clean pairs, fresh optimizer, Fourier concentration, W_E rows, Holm, nondeterminism) + cites roy2007effective, dinh2017sharp, draxler2018essentially, nanda2023progress (all already in the .bib). Backup notes/archive/blog_post_before_dec15_cites.md
- Dec 15: appendix headings say "rank cut" (3 headings, links updated).
- Dec 15: TA feedback check: added W_E/W_in unlock counts and the weight-decay timing of the W_U unlock (notes/v_part1_gaps.md) and the rescaled W_U cut (notes/v53_rule53_rescale.md) to the appendix. Backup notes/archive/blog_post_before_dec15_ta.md
- Dec 15: K definition stated in main text (Fourier circuit) with footnote to new Appendix: Corrections; Appendix: Other observations (weight movement figure + same-seed keys); full verdict table (notes/project_status.md) in Rules and decision log. Backup notes/archive/blog_post_before_dec15_appendix.md
- Dec 15: thin colored left bar per H2 section (div markdown=1 wrappers; pink delay, orange edit/method, purple parts, red negative, grey context); key box explains. Backup notes/archive/blog_post_before_dec15_bars.md
- Dec 15: removed color tags inside math; roadmap line under the color key (section links in bar colors).
- Dec 15: answer widget green=correct/red=wrong (matches table marks; backup notes/archive/answertable_before_greenred.html); all m-g plateau mentions pink; colored terms bold only at first use; section bars 4px, darker grey. Backup notes/archive/blog_post_before_dec15_colorfix.md
- Dec 15: grok_circle recolored by pixel hue (orange a -> near-black, blue b -> mid grey; green a+b kept) so it does not clash with the color key; the PIL step is logged here (crop (0,0,1015,1000), hue 10-45 and 190-225, saturation > 0.35).
- Dec 15: m-g = memorization-to-generalization; 3-D path link -> pop-up widget; amber -> yellow (#c9a000); circle figure 34% width; figures renumbered. Key-color script edits: checkin_figs, aligned_fig, pathviews_figs, edit_vs_cut_fig, barlow_r_replot, summary_figs, figs_report (old in scripts/old/*_pre_dec15_keycolors.py); new src/pythia_replot.py; tools/figclean (text cleanup + overlap check at savefig). Backup notes/archive/blog_post_before_dec15_figfix.md
- Dec 15: scripts/run_torch_figs.sh (Rhea runs on the Mac: six torch figures with figclean + key colors; notes restored after). Key-color edits in laser_timing, grad57, sharpness, bezier51, svdirs54 (old in scripts/old/*_pre_dec15_keycolors.py). Post: one-sentence edit definition before Table 1; "In short" lines (from Rhea's own reading sentences) under three section headings; description capitalization.
- Dec 15: teal restored for cuts (km, edit_vs_cut, checkin16) and per-run lines (barlow, laser_timing, grad57, sharpness middle panel) at Rhea's request; run-color captions say colors are specific to the figure; key box notes teal uses; two_timescale and transfer widget moved to pop-ups; tied/pretrained-embedding limitation; Gemini review in AI-use. Backup notes/archive/blog_post_before_dec15_teal.md
- Dec 15: "this post" -> "this experiment" (Gemini line, Table 2 title and column, K correction).
- Dec 15: fractions (0.25/0.5/0.8 = share of the way to the run's own grok step) explained in the intro definition and Setup.
- Dec 15: fractions (0.25/0.5/0.8 = share of the way to the run's own grok step) explained in the intro definition and Setup.
- Dec 15: strip_edit figure (src/blog_strip_fig.py from notes/v36_rule36_37.md: alpha and K=1/2) in the edit section; future-work K bullet corrected (K=1,2 were tried); restricted-loss future-work bullet; key part defined in the Fourier circuit section; spike animation: One color default + By run toggle, default axis relative to the grok (backup notes/archive/spikeanim_before_onecolor.html). Backup notes/archive/blog_post_before_dec15_strip.md
- Dec 15: style block: bigger section headings (h2 2em with rule, h3 1.45em, h4 1.15em), smaller grey sans figure/table titles.
- Dec 15: spike animation default axis = m-g plateau stretched (memorized 0, grok 1; tmem from figures/open_search_spikes_holdout_postmem.json; backup notes/archive/spikeanim_before_plateauaxis.html); Setup explains lowercase k (cut rank) vs capital K (key frequencies).
- Dec 15: "Which parts of the transformer drive the delay" turned into Table 14 (part / evidence / finding; same numbers); tables renumbered. Backup notes/archive/blog_post_before_dec15_partstable.md
- Dec 15: Figure 7 answer-table widget now sits in the empty space left of the floated circle figure (BFC wrapper); circle stacks on narrow screens.
- Dec 15 (Gemini review 2): 'time saved' -> 'remaining time saved' in intro, Table 1, Tables 6/7 headers, conclusion; Setup sentence that both times are counted from the edit; own vs wrong frequencies 1.55x labeled a consistent direction, not a tested difference. Backup notes/archive/blog_post_before_dec15_review2.md.
- Dec 15 (Rhea approved, Gemini review 2): new title/description scoped to modular arithmetic ("toward the task's structure skips most of the wait"); conclusion hedged (embedding main bottleneck, W_U freeze blocks 4/6); method section notes time trigger needs one constant per wd, Fourier trigger single threshold and stronger (6/6 vs 5/6), neither tested at wd 0.3.
- Dec 15 (Rhea asked): ~70 prose colons replaced with periods/commas. Kept colons in headings and section-link names, figure/table titles, caption panel labels and legends, table column labels, before display equations and lists, and cue labels (In short, My reading, To see this yourself, Related). Backup notes/archive/blog_post_before_dec15_colons.md.
- Dec 15 (Rhea's comments): run defined in Figure 1 caption; color-key lead-in reworded (hers); roadmap explains key part; 'our' -> 'my' (5 places).
- Dec 15: svdirs54 y-label shortened (overlapped header, clipped); sharpness x-label shortened (clipped), empty middle legend removed, restart grey #6b6b6b; run_torch_figs.sh takes optional script names. Blog: anchors on every figure/table title, 115 in-text mentions linked, references added for 40 unreferenced figures/tables.
- Dec 15 (Rhea approved): Future work bullet linking to her separate an earlier project's training-time signal; typo 'representatve' fixed (spellcheck of all prose found no others).  Lead fact from an earlier project notes/check28.md (zp59_tf 4/5 MET, MLPs 0/5; exploratory).
- Dec 15 (Rhea approved, Gemini review 3): "wrong frequencies" renamed "other frequencies" (post 34x, wefourier widget labels, freq_final_keys, report_actII, tbl_signtests via label replace at plot time; notes keep old names); decomposition sentence (labelled her reading); restart vs uninterrupted remaining steps sentence (src/restart_vs_natural.py -> notes/restart_vs_natural.md, from notes/two_timescale.md); calibration + top-5 vs K sentences; Figure 3 caption shared draw; Future work task bullets merged; method_timeline no-edit curve grey #6b6b6b (training acc dashed); equation bridge sentence.
- Dec 15 (Rhea approved, figure review): Figure 35 (neuron redundancy) out of its pop-up; alpha reading sentence (labelled hers); pop-up with aligned_average next to Figure 13 (same image as Figure 42); Discussion cites Figure 30 hedged (every pair tested). Fixed: figure/table titles had been self-linked by the earlier linker (67 unlinked).
- Dec 15 (Rhea): figure/table captions smaller (0.8em), grey, indented with a faint left rule; 'In short' boxes unchanged.
- Dec 15: Figure 8 caption said orange for all-pairs test accuracy; the figure draws it black dashed (summary_figs recolor). Caption fixed.
- Dec 15 (Rhea's HTML comments, through Background): description wording; Fig 1 caption bold sentence, "One slice" removed; color key collapsible; m-g plateau = memorization to generalization; intro edits (her wording), LASER sentence corrected (cuts shorten but do not clean up; random subspace same), bolds she asked for, TL;DR, "my controls", "our method" (Table 1), 3-D pop-up summary, Figure 4 caption line, "Step through" (caption + answertable widget), humans-do-addition wording, Nanda cite on logit form, key-part definition bold, circle angle formatted, basis footnote.
- Dec 15: 'One slice, not the whole landscape' removed from Figure 1 image subtitle too (pathviews_figs.py rerun).
- Dec 15 (Rhea): label 'tldr;'.
- Dec 15: 'One slice' removed from the 3-D path widget; src/total_time_saved.py -> notes/total_time_saved.md (Rhea's question on total-time savings).
- Dec 15 (Rhea): description now states ~70% fewer total steps when edited at 0.25 (notes/total_time_saved.md: median 73%, range 70-74%).
- Dec 15 (Rhea): semicolons between full clauses -> periods (~85); kept in lists, legends, panel labels, key/definition lists, quotes, 'tldr;'. Backup notes/archive/blog_post_before_dec15_semicolons.md.
- Dec 15 (Rhea): clean-pairs paragraph rewritten (bold term, shortcut reason in text, Figure 8 link).
- Dec 15: Figure 30 caption notes the two panels' different y scales (bezier51 regenerated by Rhea's torch run).
- Dec 15 (Rhea's HTML comments, Setup -> transfer widget): bolds; zero; stretched-axis vs edit-fraction sentence; all 'In short' -> 'tldr:'; Where-is-the-delay tldr names W_E, W_U, W_L; repetitive 'lead not cause' trimmed; run-color words colored + italic note; 'measures' explained; Code names on new line; pop-up summaries reworded ('Wanna ...'); 'Notice that...' summary sentence; 'This section of the experiment changes/uses'; 'They differ in where it comes from' deleted; My reading (Table 6 evidence) replaces duplicate decomposition sentence; her delay sentence; Figure 11 pop-up location; Figure 6 caption links Figure 14; figures 88% width centered. src/recipe_plan.py renamed src/method_plan.py (imports and README updated). Sharpness paragraph fact-checked (notes/sharpness.md 0/6 FAIL; Spearman values in notes/lam_loss_check.md; Dinh et al. 2017 ICML).
- Dec 15 (Rhea): author url https://rheamad.vercel.app in front matter.
- Dec 15 (Rhea): description keeps both metrics (90-97% of remaining time; ~70% fewer total steps at 0.25).
- Dec 15 (Rhea, Claude review 2): 53 measures; intro Nanda attribution; vacation cite Quanta only; 'it' sentence; voice -> I (generic 'we' kept); conclusion trimmed + 'not a rank cut' wording; GitHub link; Pythia caption fixed and random line restored (pythia_replot.py averaged rand0-2); heading 'Why might low rank matter for grokking?'; dev-interp Discussion bullet (hoogland2024stagewise); unlearning clause (hu2025unlearning); duplicate Figure 32 replaced by pointer to the appendix copy, figures renumbered to 46.
- Dec 15 (Rhea): her questions added as text (edit-section opener; Limitations note on the shared random draw).
- Dec 15: fixed figure links double-decremented by the renumbering (Gemini review caught it); all link texts now match their targets.
- Dec 15 (Rhea): all hidden DRAFT/SOURCE CHECK/FUTURE WORK comments removed from the post (copy kept in notes/archive/blog_post_before_dec15_stripcomments.md).
- Dec 15 (Rhea): intro 'search or gradual alignment toward Fourier structure'.
- Dec 15 (Rhea asked): _to_delete/ permanently deleted (old stage zips, source-raw zip, stray temp files, figreview folders).
- Dec 15 (Rhea): AI-use statement notes Claude helped organize submission files.
- Dec 15 (Rhea): 'You might notice'; 'random subspace doing poorly'; Discussion timing bullet simplified.
- Dec 15 (Rhea): low-rank background moved from Background to Appendix > LASER rank cuts.
- Dec 15 (Rhea): collapsed pop-ups thinner (details/summary CSS).
- Dec 15 (Rhea): 'To test this, I intervene on W_E directly in the next section.'
- Dec 15 (Rhea): clean public history: one-commit branch clean-main; Honors ML mentions replaced with 'an earlier project'; README disclosure section removed; notes/archive, scripts/old, runviz egg-info untracked (kept on disk and in ../project-grokking-scaling-full-history.bundle).
- Dec 15 evening (Rhea): intro split into three subsections; decision log made readable (test numbers explained, grok step defined, internal names replaced).
- Dec 16 (Rhea, review with Claude): line fixes to the post, the widgets and docs/index.html (submission/ untouched). Edit-time button reads "0.25 of grok step" (Setup defines the fractions from step 0); base-run menu shows "weight decay 1, seed 3" etc.; niceTicks uses an integer index so no 3e-17 zero tick (all 7 widgets that share it). Text: intro gives the plateau as about 97% of the time to grok; "What I found" now matches Limitations on Pythia (floor); own-frequency edits at 0.8 keep all final keys in 4 of 6 runs and 2/3 in 2 (was "half"; notes/freq47.md), decision-log row 47b clarified; negative results: basins bullet names frequency-set basins, gives straight-line barriers and the 18+18 curves, notes the 15/18 pass does not survive Holm and that memorizing solutions were not tested; "just needing W_E to move" now leads with the x10 learning rate; hidden-circuit bullet marked unresolved (matches Tables 14-15); Discussion no longer says the stages are skipped (18/18 refit first); Related work states the 70-74% total-time saving (notes/total_time_saved.md); Conclusion "random subspace doing poorly" -> saving less (58-79%); AI-use link -> rheasrepos/whats-the-delay-grokking; Table 1 caption says 3 of 41 counts survive Holm.
- Dec 17 (Rhea, review with Claude): Setup and Table 2 now state the longer budgets (weight decay 0.3: 80,000 steps, 120,000 for seed 2; p = 97: 60,000; notes/key_check.md final checkpoints). Background: K = 2 to 4 (2 for fresh wd3 seeds 3 and 5, notes/ablate57.md); Corrections: 3-4 in seed 0-2 runs, K changes 4 -> 3 in two runs (wd0.3_s0, p97_s0), 2-4 in fresh seeds. Intro: memorizing about 1-3% of the time to grok (seed 3 about 1%), plateau 97-99%. Figure 13 caption: plateau length = grok step minus memorization step. Discussion: excluded loss improves by rising.
- Dec 17: typo "This figures shows" -> "This figure shows" (Figure 10 text); Early signals: "9 of 10 runs" now says which 10 (the runs with a valid reference checkpoint on Nov 12, before the wd0.3_s2 rerun; see the Nov 12 correction-14 entry).
