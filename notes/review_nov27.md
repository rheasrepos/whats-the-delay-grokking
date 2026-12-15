# Internal review before the freeze (Nov 27; by Claude at Rhea's request; reviewer-style, no new runs or metrics)

Read: notes/pipeline.md rules 19-45, README.md, notes/checkin_status.md, checkin_outline.md, and the headline tables of
v15_rule19, v18_rule22, v32_rule32, v44_rule44_width (numbers there match pipeline.md). Points are ordered by how much
they could change what the report claims.

## A. Claims that need narrower wording
1. "Sooner than restart" is a weak bar. The restart is the uncut run continuing; almost every perturbation tried beats it
   (random projection, SVD cut, full-rank shrink, every W_U cut). The informative comparison is against the norm-matched
   random projection (rand0). At start 0.5 (rule 19) rand0 alone already saves ~4250 of the ~4800 steps; the Fourier
   choice adds a median 550 on top (6/6). Rule 22: vs rand0 1010-2750 steps saved, vs restart 5070-9180. Headline numbers
   should lead with the rand0 margin, and "projecting at all" should be named as most of the raw speedup at 0.5.
   (Share of the restart's remaining time saved vs rand0, Nov 18: 0.90 at 0.25, 0.68 at 0.5, 0.50 at 0.8.)
2. "The embedding is the bottleneck" is only half supported. For: edits to W_E (rules 19, 22, 24 reinit_only, 30, 32, 36a).
   Against a simple "W_E is slow" story: W_E lr x10 helps little (rule 29A, 4/6, 350 steps) and less than W_U lr x10;
   freezing W_U blocks the grok about as often as freezing W_E (rule 34 correction). Safe wording: "the plateau length
   is set by W_E's structure (what is in it), not by how fast W_E can move."
3. Rule 24 (circuit "waiting" downstream) is 3/6, split: unresolved, not evidence either way.
4. Mode connectivity (rule 43) passed narrowly: 15/18, one more miss would have failed. Say so (already logged).
5. Sharpness: FAIL 0/6; say "no evidence the edit works through flatness", not "sharpness doesn't matter" (logged).
6. Scale: width 2x and 4x PASS (rule 44); p = 97 and 2 layers PASS; train fraction 0.2/0.15 FAIL by the pass mark
   (rule 38); Pythia is a floor effect (rule 45), so LLM transfer is UNTESTED, not refuted. One task family throughout.

## B. Missing control most likely to be asked about
7. Wrong-frequency Fourier projection. The edit keeps W_E's own top-K frequencies; rand0 keeps random directions. No
   continuation projects onto K Fourier frequencies that are NOT W_E's top ones. Since the circuit forms on whatever
   frequencies the projection keeps (Nov 22 frequency-switch note) and Jeong et al. find one right-subspace frequency
   enough, a random-frequency Fourier projection might be as fast. If so, reading the frequencies from the weights adds
   little over "any Fourier frequencies", and the "no oracle" novelty claim shrinks to "the basis is given, the
   frequencies are not needed". Either run it as a new rule or state it as an open limitation.

## C. Statistics
8. "Any amount sooner in >= 4 of 6" is a low bar: with a coin flip per run, P(>= 4/6) = 22/64 = 0.34; P(>= 5/6) = 0.11;
   P(6/6) = 0.016. The 6/6 results with large margins are strong; single 4/6 passes (rule 29A, rule 35 A and B) are
   weak and should be described that way. Several primaries had two or four tries (rules 20, 23, 25), and there are 45
   rules: report which passes would survive a stricter bar (descriptively, labelled post hoc), not as new verdicts.
9. Rules 16-21, 23-25, 29-31, 34, 36-41 all reuse the SAME 6 base trajectories (seeds 0-2 x wd 1, 3). Their passes are
   not independent replications. The fresh-seed rules (22, 32, 43, 44; also 27, 28, 38 new bases) are what support
   generality; cite those for any general claim.
10. Interventions use wd 1 and 3 only (wd 0.3 bases exist but no edits); train fraction 0.3 except rule 38.

## D. Novelty and citations
11. Jeong, Kim & Hwang (Nov 2026) overlap strongly (restricting the embedding to the right subspace removes the delay;
    mid-training rotation helps). Liu et al. 2022 and Howe 2026 make the representation-is-the-delay argument. Frame the
    contribution as the specific additions listed in pipeline.md Nov 23-24 (own-weights projection with a live trigger,
    near-constant post-edit time, SVD vs norm-matched random during the plateau, transfer tests, edit chooses the
    frequencies), not as the discovery that embeddings matter.
12. Several arXiv IDs (e.g. 2610.35112, 2611.03156, 2611.30116, 2611.19477, 2607.04333, 2603.05228) were found in earlier
    sessions; check each one resolves to the stated title/authors before submission.

## E. Housekeeping a reader will hit
13. README.md still describes rules 1-17 and the Nov 17 "answer so far"; notes/checkin_status.md is dated Nov 17. Both
    predate the main result (rules 19-44). Rhea to rewrite (her prose).
14. pipeline.md has a "[Rhea to fill in]" blank; an earlier project's README has "[RHEA: ...]"; confirm the GitHub repo is private.
15. Bibliography still to add: Garipov et al., Cohen et al. x2, Dinh et al., Yao et al. (PyHessian), Belkin et al.,
    Hewitt & Liang, Zhou et al. 2024, Convergent Evolution 2026, plus the papers in point 11.

## What holds up well
- Pre-registration discipline, nulls and FAILs reported, post hoc work labelled, corrections logged (rule 34, ct32 count).
- The two-timescale result (rule 32, fresh seeds, 5/6, restart shrinks 6/6) and the recipe on unseen seeds (rule 22,
  4 primaries) and across p = 97, 2 layers and widths 256/512 (8/8).
- The boundary pair: index-Fourier fails on multiplication, discrete-log Fourier works (rules 28, 35), though 35 is 4/6.
- Deterministic replication (ct15b identical to ct15 in 12/12).
