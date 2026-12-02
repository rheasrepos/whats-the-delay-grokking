# Blog outline: claim -> evidence map (Nov 30; structure only, prose is Rhea's)
Each bullet = one claim the post can make, its numbers, where they come from, and how strong it is.
Labels: CONF = pre-registered and passed; FRESH = on seeds/models not used to design it; DESC = descriptive rule;
EXPL = exploratory/post hoc; NULL = pre-registered and failed. Numbers as logged in notes/pipeline.md (incl. Nov 27 corrections).

## 0. Structure (TA midterm feedback, Nov 17)
- Open with two figures and a short results table: figures/report_actII.png (any Fourier basis vs random vs no edit) and
  figures/report_transfer.png (recipe transfers), plus a 5-6 row table of headline results.
- Move the rules, the decision log and definitions to an appendix; keep the main text short and formal.
- TA's suggested spine: (1) rank cuts are not cleanup; (2) cuts speed up later cleanup, decided by the norm control.
  Our answer to (2): beyond norm, but a random subspace does as well for W_U (rule 18) -> which led to the W_E edit.

## 1. Introduction
- Question (from the proposal): can a LASER-style rank cut do grokking's cleanup? (Nanda 2023; Sharma 2024)
- Motivation (Rhea's notes): grokking spends most of training on a flat plateau; what is that compute for? Motivation
  only, not a result (the edit needs the basis supplied).
- One-line answer: no; but projecting the token embedding onto a Fourier basis mid-plateau ends the plateau in a few
  hundred steps. The delay looks like the embedding acquiring the right basis (cf. Liu 2022; Jeong 2026).

## 2. Setup
- Nanda task/model; p = 113 (and 97); 30% train; wd 0.3/1/3; clean test pairs (all-pairs plateau 0.27 is the swap symmetry).
- T = steps from the edit to clean acc >= 0.95 (first crossing). Pre-registration: notes/pipeline.md.

## 3. Act I: LASER cuts do not do the cleanup
- No cut unlocks generalization before the grok: rules 1-2 (NULL). checkin_status.md.
- Best rank is above 2K in 11/11 runs (correction 14, recompute_k.md) (NULL for the 2K prediction).
- Cut is not selective: 0/12 reach the rule-15 halfway mark (neuron_q3.md) (NULL).
- Training from a cut checkpoint groks sooner, 5/6 cells (rule 16, CONF) - but random subspace cuts of the same rank and
  norm do as well (rule 18; v14_norm_control.md): "beyond norm, but not the top directions".
- Not norm (TA's Omnigrok question; rule 53, DESC): the W_U rank-2K cut and the W_E Fourier projection rescaled back to
  the original norm keep their speedup (v53_rule53_rescale.md).
- Why the best rank exceeds 2K (TA's question; rule 54, DESC): directions beyond 2K carry almost no key energy and are
  mostly diffuse, not Fourier modes at other frequencies, except at wd 0.3 (svdirs54.md).
- Per-matrix weight decay (rule 50, DESC): decay only on W_U and W_out shrinks W_L but leaves it high-rank and never
  groks within 40k; decay on everything except them never groks either. Cleanup is not simply a rank penalty on W_L.
- SVD cut vs key-frequency restriction predict differently (rule 52, DESC): agree on 0.61 of clean pairs at the
  reference checkpoint; key restriction agrees with the full model on 0.98, the SVD cut on 0.66.
- SVD of W_E during the plateau is worse than a norm-matched random projection: 0/6 (rule 20 + addendum, NULL for SVD;
  v16_rule20.md, v29_rule29_30.md). SVD's subspace overlaps the circuit only after cleanup (rule 33c, laser_timing.md).
  Literature check: not found in prior work (lit_novelty_nov27.md, claim 3).

## 4. Act II: the embedding edit
- Fourier projection of W_E vs norm-matched random at 0.5: 6/6 sooner, median 550 steps (rule 19, CONF; one fixed random draw).
- Proper random control, a different subspace per base and draw (rule 47a, DESC, FRESH): random / wrong-Fourier
  1.95-20.6x at 0.25, 1.01-12.3x at 0.5, 0.81-2.58x at 0.8. Random still beats restart 18/18. v47_rule47a_rand.md.
- Wrong Fourier frequencies (rule 46, DESC, FRESH): 54/54 grok in 170-960 steps; own top frequencies median 1.55x faster.
  => the BASIS does most of the work; reading frequencies from the weights adds ~1.5x.
- Constant time after the edit (rule 32, CONF, FRESH; partly seen in rule 22): T < 600 at 0.25/0.5/0.8 in 5/6; restart
  650-21150 and shrinks with later starts 6/6. two_timescale.png.
- Not norm: full-rank shrink to the same norm, Fourier 6/6 sooner, median 4050 (rule 30, CONF).
- The edit sets the circuit's frequencies early, not late (rule 47b, DESC; freq47.md): final keys in kept set 1.00 at
  0.25 and 0.5, 0.50 at 0.8. Earlier: freq switch imposed by the cut (Nov 22, EXPL), stays through re-projections (rule 25).
- Needs almost all of the non-Fourier part removed: partial alpha 0.25 -> 7.9-32x slower (rule 37, DESC).
- The basis cannot yet be found from data: learned/gradient selectors fail (rule 23, NULL).

## 5. A recipe without hindsight, and where it transfers
- Composite moduli n = 111, 115 (rule 49, DESC): recipe sooner than random and restart in 12/12 cells.
- Trigger + K rule calibrated on seeds 0-2, applied unchanged: seeds 3-5 all 4 primaries PASS (rule 22, CONF, FRESH);
  p = 97 3/3 (CONF); 2 layers 6/6 (rule 27, CONF); widths 256/512 8/8 (rule 44, CONF, FRESH).
- Fails at 15-20% data by the pass mark (rule 38, NULL), though at 20% only the recipe groks within budget.
- Multiplication: index basis fails (rule 28), discrete-log basis works 4/6 (rule 35, weak). Basis: Nguyen 2026.

## 6. What it is not (mechanism checks)
- Sharpness: 0/6 (rule 42, NULL); lam_max tracks the loss level.
- Mode connectivity: STRAIGHT-line barrier > 0.5 follows key-frequency overlap 15/18 (rule 43, CONF, narrow), but a
  trained Bezier curve connects every pair with barrier <= 0.002 (rule 51, DESC): one connected, fully generalising region.
- Freezing W_E or W_U blocks the grok (rules 29B, 34): necessity is not W_E-specific. W_E lr x10 helps little (29A, weak).
- Re-init everything but the edited W_E: 3/6, seed-dependent (rule 24, NULL).
- After the edit: re-fit training set (~80-100 steps) then generalize (~100-400) (EXPL, posthoc_checks.md).

## 6b. Exploratory box (optional, appendix)
- J-lens lead (rule 48, EXPL): in 2-layer models the readable mid-layer span is not needed by normally trained models but
  is needed after the W_E edit (12/12); confounded by total training time; a single-task readout, not a workspace.

## 7. Limitations (say plainly)
- Robustness (rule 55, POST HOC; robust55.md): shares of the restart's time for own / wrong Fourier / random (55a table);
  with T = "stays above 0.95", recipe-vs-control counts change in one cell (2 layers vs restart 12/12 -> 11/12); three
  2-layer random-control runs cross 0.95 but do not stay there.
- From-scratch runs are not bit-reproducible across batches (pipeline.md Dec 2): comparisons are within-batch only.
- One task family; 1-2 layers; widths 128-512; wd 1 and 3 for edits. Pythia-160m: floor effect, LLM transfer untested.
- Many rules reuse the same 6 base runs; general claims rest on the FRESH rules. ">= 4/6" passes 34% of the time by chance.
- Old rand0 = one fixed draw (fixed by rule 47a). T = first crossing. Interpretations not tested: "memorization
  interference", "excess capacity".
- Honors ML overlap: shared scaffold origin, separate code and runs (disclose).

## 7b. Future work (questions, not claims)
- Can structure in the embedding stand in for data? Rule 38: at 20% train data only the edited runs grokked within the
  budget (restart and random did not); at 15% nothing did. Rule 38 FAILED its pass mark, so phrase as a question.
- A basis-free selector (rule 23 failed); a non-modular task; an LLM that can do the task (rule 45 floor).

## 7c. AI-use statement
- Rhea: every experimental decision, rule, prediction and pass mark (pipeline.md: "Decisions by Rhea"); the prose.
- Claude: code, runs set up, checks, rule wording, the Nov 27 independent review agent and literature search.
- Verification: no number without a saved script; independent review (notes/review_nov27.md, pipeline.md Nov 27);
  external Gemini audit. Prof. Sharma allows AI use.

## 8. Related work to contrast (titles verified Nov 28 unless marked)
- Jeong, Kim & Hwang 2026 (oracle subspace) - read the experiments section. Howe 2026 (wrong structure gives no
  speedup there; wrong FREQUENCIES do here). Hampton et al. 2026 (Fourier init). Mehendale & Chopra 2026 (rank from init).
  Liu et al. 2022. Nguyen 2026 (discrete log). Millière & Buckner (forthcoming): interventions validate mechanistic
  claims (verified Nov 30). Others in lit_novelty_nov27.md: UNVERIFIED.
