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

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- "Is the grok shift the cleanup? Is the plateau just the two losses moving in opposite proportions?" [vault: Progress measures (Nanda) notes, p. 2] -> heatmap, path map, rule 15 (0/12).
- "So grokking is not considered emergent?" [vault: Emergent abilities (Wei) notes] and "not scale emergence" [Stream, Nov 29] -> mirage thread: proposal footnote (Schaeffer et al. 2023), check-in threshold checks (mirage_checks.md, 0.5-0.99), dynamics scan (test loss leads accuracy in some settings; all-pairs loss).

## 2. Setup
- Nanda task/model; p = 113 (and 97); 30% train; wd 0.3/1/3; clean test pairs (all-pairs plateau 0.27 is the swap symmetry).
- T = steps from the edit to clean acc >= 0.95 (first crossing). Pre-registration: notes/pipeline.md.

## 3. Act I: LASER cuts do not do the cleanup
- Rules 1-2 (corrected Dec 3; was "NULL"): validation-selected W_out / W_U / W_L cuts gain >= 5 points before the grok in
  11-12 of 12 runs, but late (0.04-0.42 of t_gen), and no cut reaches 0.95 more than one checkpoint early (2/12 one
  checkpoint). Attention cuts (rule 10) never. v_part1_gaps.md, pipeline.md Nov 17.
- Best rank is above 2K in 12/12 runs (corrected Dec 3 from 11/11; correction 14, recompute_k.md) (NULL for the 2K prediction).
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

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- "Is SVD special, or does any removal work?" [OH oct 8 doc, LASER] -> rule 18: a random subspace of the same rank does as well (v14_norm_control.md).
- "Is it LASER-as-grokking-in-practice?" [vault: LASER notes, p. 8] -> all of Act I.
- "Excluded loss improving: is that what pruning is effectively doing?" [vault: Nanda notes, p. 2] -> rule 15, 0/12.
- "Rank over time: is there a pattern?" [vault: Nanda notes, p. 1] -> erank W_L falls at the grok (aligned_average.png); rules 3, 7.
- "Weight decay: does stripping learned weights let it grok?" [vault: Grokking (Power) notes, p. 2] -> v50: only decay on every matrix groks; shrink to same norm never faster than restart (0/6, v14).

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

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- "How do values persist from embedding -> attention/MLP -> unembed?" [vault: Nanda notes, p. 4] -> the W_E edit alone ends the plateau.
- "How is key frequency defined? What was retrofitted vs found?" [vault: Nanda notes, p. 7] -> K is defined twice: rule 22 (smallest K holding >= s* of W_E's non-constant Fourier power) vs the hindsight key part (Part 3); rule 32's K: CHECK before stating.
- "Which neurons matter? Are they part of the circuit?" [Apple Notes, Nov; _questions.md] -> neuron-level rest share (neuron_q3.md); neurons3d widget.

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
- Freezing W_E from 0.5 blocks the grok in 6/6 (rule 29B); freezing W_U blocks it in 4/6 (2/6 still grok, rule 34;
  corrected Dec 4 from "freezing W_E or W_U blocks the grok"). W_E lr x10 helps little (29A, weak).
- Re-init everything but the edited W_E: 3/6, seed-dependent (rule 24, NULL).
- After the edit: re-fit training set (~80-100 steps) then generalize (~100-400) (EXPL, posthoc_checks.md).

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- "Is grokking bouncing out of a flat minimum into a steep pit? What does the landscape look like?" [vault: Nanda notes] -> path map (one run, post hoc); flatness explains the edit 0/6 (rule 42); note this runs opposite to SAM's flat-minima story [vault: SAM notes].
- "Can a mode-connecting path grok?" [vault: Mode connectivity (Garipov) notes, p. 7] -> rule 51: curved paths between base end and edited end stay near zero training loss; straight lines cross barriers (rule 43, 15/18).
- "What do the residuals represent in the loss landscape and in terms of the embeddings?" [Stream, Nov 29; unanswered] -> open.

## 6b. Exploratory box (optional, appendix)
- J-lens lead (rule 48, EXPL): in 2-layer models the readable mid-layer span is not needed by normally trained models but
  is needed after the W_E edit (12/12); confounded by total training time; a single-task readout, not a workspace.

## 6c. Fact sheet: what forms when (Dec 4; facts with sources, for Rhea to write from; interpretation is hers)
- Circuit vs memorization in the output. MLP logits split exactly: logit = L_key + L_rest (key = the run's neuron-level key
  frequencies, rest = everything else; orthogonal over input pairs). Rest share s = |L_rest|^2 / |L|^2.
  At 0.8 of the clean grok s = 0.27-0.91 across the 12 base runs; at the end of training 0.008-0.21 (neuron_q3.md, rule 15).
- Memorization carries the training fit during the plateau: a rank-2K cut of W_U / W_out / W_L drops TRAINING accuracy
  from 1.000 to a median 0.12 / 0.25 / 0.30 at 0.5 of the grok (pipeline.md, Nov 17).
- The circuit is still growing late: between 0.8 of the grok and the end, the circuit part's norm ratio exceeds 1 in 7 of
  10 runs (pipeline.md, Nov 12, correction 14).
- Fourier structure appears in W_E before the grok: the four/w_e >= 0.192 trigger fired in every new run at 0.43-0.64 of
  the grok (rule 22, pipeline.md line ~693).
- "When does it first exist" depends on the measure: no-hindsight 10% onsets fire at 0.02-0.15 of the grok for almost
  every measure (pipeline.md line ~500); transition_windows.md shows measures moving at different times (EXPLORATORY).
- Grok time is not a fixed multiple of memorization time: the tmem trigger (m[wd] x t_mem, calibrated on seeds 0-2 to land
  at 0.5 of the grok) landed at 0.18-1.05 on seeds 3-5 (rule 22).
- Once Fourier structure is supplied, time to grok is roughly constant: 130-610 steps after an edit at 0.25 / 0.5 / 0.8
  vs 650-21,150 for the restart (rule 32, 5/6); any frequencies work (rule 46); a random subspace is slower (rule 47a).
- Which frequencies: set early and per seed (EXPLORATORY: same seed picks overlapping frequencies at wd 1 and wd 3,
  rule 22 note); an early edit redirects them, at 0.8 about half return (rule 47b).
- Reversals seen: re-memorize then generalize after an edit (rule 31, remem_then_generalize.png); repeated W_U cuts break
  and recover (rule 25); Adam "slingshot" spikes near the end (laser.py reference-checkpoint choice). Per-pair flips were
  not saved in this project (runs used --no_trajectories); an earlier project's counts forgetting events (disclose if cited).
- Weight decay: only decay on every matrix groks without supplied structure (rule 50); an earlier project's: with Fourier-restricted
  embeddings, no-weight-decay runs still grok (restrict2-summary.md, disclose).
- Math to state (standard, Nanda et al.): cos(w(a+b)) = cos(wa)cos(wb) - sin(wa)sin(wb), w = 2 pi k / p, for EVERY k;
  logit(c) = sum_k alpha_k cos(w_k (a+b-c)), maximal at c = a+b mod p.
- Related laws (verified Dec 2 pass): Omnigrok (weight norm; liu2023omnigrok); Khanh et al. 2606.13753, "The Weight Norm
  Sets the Grokking Timescale" (cite only what section A of citations_dec2.md records).

## 7. Limitations (say plainly)
- Robustness (rule 55, POST HOC; robust55.md): shares of the restart's time for own / wrong Fourier / random (55a table);
  with T = "stays above 0.95", recipe-vs-control counts change in one cell (2 layers vs restart 12/12 -> 11/12); three
  2-layer random-control runs cross 0.95 but do not stay there.
- From-scratch runs are not bit-reproducible across batches (pipeline.md Dec 2): comparisons are within-batch only.
- One task family; 1-2 layers; widths 128-512; wd 1 and 3 for edits. Pythia-160m: floor effect, LLM transfer untested.
- Many rules reuse the same 6 base runs; general claims rest on the FRESH rules. ">= 4/6" passes 34% of the time by chance.
- Old rand0 = one fixed draw (fixed by rule 47a). T = first crossing. Interpretations not tested: "memorization
  interference", "excess capacity".
- An earlier project's overlap: shared scaffold origin, separate code and runs (disclose).

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- "Is grokking only for small datasets? Only with weight decay?" [vault: Power notes] -> tested: wd 0.3, 1, 3; recipe fails at 15-20% data (rule 38). Not tested: no weight decay, larger data.
- "Is weight decay always optimally 0.3?" [Stream, Dec 3; unanswered] -> our runs do not measure an optimum.
- Reproducibility: replays move T by 0-210 steps (pipeline.md Dec 12, Rhea's reading).

## 7b. Future work (questions, not claims)
- Can structure in the embedding stand in for data? Rule 38: at 20% train data only the edited runs grokked within the
  budget (restart and random did not); at 15% nothing did. Rule 38 FAILED its pass mark, so phrase as a question.
- A basis-free selector (rule 23 failed); a non-modular task; an LLM that can do the task (rule 45 floor).

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- Lazy -> rich [vault: "Networks that start lazier take longer to grok"]: Kumar, Bordelon, Gershman & Pehlevan, arXiv 2310.06110 (verified Dec 12; abstract: grokking as "transitioning from lazy training dynamics to a rich, feature learning regime"; determinants: rate of feature learning, set by output scale, and alignment of initial features with the target). Not tested here: NTK drift was dropped Nov 10; no output-scale or init-scale sweep. Indicators we have, not plotted as lazy/rich: W_E's centred variance in its final top-3 axes 0.043 at step 0, median 0.104, 0.421 at the end (pathviews.md, one run); erank W_L falls at the grok; rule 24: trained W_E + fresh rest groks 4-43x faster.
- "Does activation smoothness change the edge of stability?" [_questions.md, Oct 9 idea 1] -> not done.
- Lottery ticket vs LASER [vault: LASER notes; OH oct 8] -> no magnitude-pruning or sparse-mask comparison here.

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

Questions from Rhea's own notes (added Dec 12; source in brackets; pointers are facts, the answers are Rhea's):
- Millière & Buckner, "Interventionist Methods for Interpreting Deep Neural Networks", forthcoming in Piccinini (ed.), Neurocognitive Foundations of Mind, OUP (PhilArchive MILIMF-2; re-read Dec 12). Affiliations in the PDF: Macquarie University and University of Houston (Rhea's Nov 28 Stream note says Oxford: check). Argument: probing alone cannot show causal use; "we need to intervene directly on the network to reveal its causal structure." Do not write that they say interventions are needed for every mechanistic claim. Our interventions: rank cuts, W_E edit, hold/zero, trained-model ablations, each with controls; correlational: open search, progress measures, path views. [Stream, Nov 28]
- Minegishi, Iwasawa & Matsuo, arXiv 2310.19470 (re-read Dec 12): grokked tickets "significantly reduces delayed generalization"; "not due solely to reduced weight norms" but "to the discovery of good subnetworks". Compare with our norm controls: shrink never faster (0/6), Fourier edit beats full-rank shrink to the same norm (6/6, rule 30), random subspace matches the rank cut (rule 18). Closest prior work for cut-then-train (checkin_outline.md row 5).

## 9. Claims check (Dec 4): every "why" or summary phrase above, traced
Status: SOURCED = the words are in the cited file; INTERPRETATION = a reading of the data written by Claude, not a
measurement (Rhea decides whether to keep, change or drop it); CHECK = needs a source before use.
- Sec 1 "The delay looks like the embedding acquiring the right basis" - INTERPRETATION.
- Sec 3 "Cut is not selective" - INTERPRETATION of the rule-15 count (measured: the rank-2K cut moves the rest share less
  than halfway to its end-of-training value in 0/12 runs).
- Sec 3 "beyond norm, but not the top directions" - INTERPRETATION; v14_norm_control.md's fixed wording is "beyond norm,
  but a random subspace of the same rank does as well".
- Sec 3 "Cleanup is not simply a rank penalty on W_L" - INTERPRETATION of the per-matrix weight-decay runs.
- Sec 4 "the BASIS does most of the work; reading frequencies from the weights adds ~1.5x" - INTERPRETATION (measured:
  wrong frequencies 170-960 steps, own frequencies a median 1.55x faster).
- Sec 4 "The edit sets the circuit's frequencies early, not late" - INTERPRETATION of freq47.md (measured: share of final
  keys in the kept set 1.00 / 1.00 / 0.50 at 0.25 / 0.5 / 0.8).
- Sec 4 "Needs almost all of the non-Fourier part removed" - INTERPRETATION of the partial-projection runs.
- Sec 4 "The basis cannot yet be found from data" - INTERPRETATION; measured: the two selectors tried did not find it.
- Sec 6 "lam_max tracks the loss level" - SOURCED (Dec 6, POST HOC): notes/lam_loss_check.md (src/lam_loss_check.py), Spearman rho per run; continuations have only 6-7 checkpoints each. Rhea to reword with the rho values.
- Sec 6 "one connected, fully generalising region" - SOURCED: min clean accuracy along all 36 curves >= 0.993 (bezier51.md).
- Sec 6b "a single-task readout, not a workspace" - INTERPRETATION.
- Sec 6c "Memorization carries the training fit" - INTERPRETATION of a measurement (the rank-2K cut drops TRAINING accuracy
  to a median 0.12-0.30); "the circuit is still growing late" = the key part of W_L's norm ratio exceeds 1 (measured).
- Sec 7 "'>= 4/6' passes 34% of the time by chance" - SOURCED arithmetic under a coin-flip null: P(X >= 4), X ~ Bin(6, 0.5),
  = 22/64 = 0.344; the null is an assumption.
- Claims about other papers: Sec 8 and section E of citations_dec2.md; DeMoss, Xu 2026 and Chen et al. were corrected on
  Dec 4 (citations_dec2.md section E). Use those wordings, not the proposal's.

