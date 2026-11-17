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
