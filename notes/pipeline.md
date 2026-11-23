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
- `src/defect.py` — the Honors-ML defect code (kept; `measures.py` imports from it).

## Important: the Fourier-projected defect (v0) is degenerate
`defect.defect_from_embedding` projects the embedding onto ONE Fourier frequency and then fits 2×2 rotations to the
resulting 2-D coordinates. But a single-frequency component of any p-vector is exactly a circle, so the fitted maps
are exact rotations and the defect is ≈ 0 *by construction* — it was 0.0000 at every checkpoint of a run that never
generalised (smoke_zp23). It cannot measure anything. **This affects the Honors ML project's Result 1 as written.**

Fix used here (`defect.linear_action_defect`): take the embedding's own top-m principal coordinates (m = 2K = 10),
fit for each g the best linear map A(g) with A(g)e_h ≈ e_{g+h} over all h (overdetermined since m < p), then

    defect = mean_{g,h} ||A(g)A(h) − A(g+h)||_F² / mean_g ||A(g)||_F²        fit_residual = relative LS residual.

This asks "does the embedding carry a linear action of Z_p?" without presupposing the Fourier form. Sanity: ≈0.5–0.75
for random/memorising embeddings, falls steadily as the network approaches grokking (zp59_tf_s0: 0.75 → 0.27 while
test acc stayed at 0.3). Note defect and fit_residual are not independent: an exact linear action (residual 0) forces
defect 0 on span(E). Report both; the Honors ML bound should probably be stated in terms of the residual.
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
Neuron-level (Nanda / Honors ML ablate_leftover: keep only modes (0,0),(+-k,0),(0,+-k),(+-k,+-k) of the MLP neurons
over (a,b); smallest K within 0.01 of full clean-test accuracy): K = 3-4 in all 11 finished runs, identical at the
reference and final checkpoints (except wd0.3_s0: 4 -> 3). The W_L output-axis definition used in laser.py v6/v7 gave
K = 3-41 (10-41 in five runs): it also strips the readout's non-sinusoidal shape across the p answers (Honors ML's ~0.25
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
  as in Honors ML ablate_leftover: split neurons into key part / rest over (a,b); compare what the rank-k cut and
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
- CORRECTION (Oct 22 section "the Fourier-projected defect (v0) is degenerate"): the sentence "This affects the Honors
  ML project's Result 1 as written" is out of date and should not be repeated. It described the scaffold forked on
  Oct 21. The Honors ML README records the same bug as found and fixed there on Oct 21 ("defect v0 ... = 0 by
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
    Overlap with Honors ML (to be disclosed in both reports): that project has p = 113 transformer runs at
    d_model 64 (1 seed), 256, 512 and 1024 (2 seeds each), 30000 steps (its notes/figure-sources.md). This sweep
    trains its own runs with this repo's code; no Honors ML checkpoint, number or code is used. Claude read that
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
- Nov 22: Mac disk is at 100% (5.6 GB free); the Honors ML project's runs/ holds 91 GB. No further runs until space is freed.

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
