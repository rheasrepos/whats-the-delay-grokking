# Novelty check, Nov 27 (literature search by a Claude agent: web search + Consensus; not yet checked by Rhea)
CAVEAT: the papers below were found by the agent in search results; their ids, authors and content have NOT been verified
here (Rhea chose to skip the bibliography check for now). Read each one before citing or claiming anything against it.
Jeong, Kim & Hwang (2611.30116) could only be read at abstract level (arXiv rate-limited): read its experiments, esp. any
random / wrong-subspace controls, before finalising claims 1, 3, 5. Sager et al. (2611.19477) was not found by search.

| # | claim | verdict | closest prior work | honest phrasing |
|---|---|---|---|---|
| 1 | mid-training projection of W_E onto its OWN top-K frequencies; near-constant edit-to-grok time | PARTLY DONE | Jeong 2611.30116 (oracle subspace, mid-training rotation); Hampton 2611.03156 (Fourier init); Lin & Wang 2608.25813 (perturbations swept across the plateau) | "unlike oracle-subspace interventions, frequencies read from the model's weights; we observe a roughly constant edit-to-grok time". After rule 46: the basis, not the choice of frequencies, does most of the work |
| 2 | no-hindsight trigger + K rule, calibrated once, transferred to new seeds, p = 97, 2 layers, widths | PARTLY DONE | Sivasankar 2606.12966 (metric-triggered intervention); Kazanskii 2607.11666 (start-time sweep); Khanh 2604.13123 (predicting time-to-grok) | "a trigger-based schedule in the spirit of Sivasankar (2026), calibrated once and transferred unchanged" |
| 3 | SVD/LASER cut of W_E during the plateau is worse than a norm-matched random projection; SVD aligns with the circuit only after cleanup | NOT FOUND | Mehendale 2610.35112 (rank caps from init, post-hoc SVD); Yunis 2408.11804 (low rank appears at the grok) | can be claimed; frame against Mehendale and Yunis |
| 4 | random low-rank projection speeds grokking; norm-matched full-rank shrink much less | PARTLY DONE | Howe 2607.04333 (norm clamp, large speedup); Khanh 2606.13753 (weight norm sets the timescale); Lin & Wang 2608.25813; Harwani 2610.11206 | must discuss why our shrink control helps less while norm clamping helps a lot there |
| 5 | wrong Fourier frequencies nearly as fast; the edit chooses the circuit's frequencies | PARTLY DONE | Hampton 2611.03156 (random frequency sets at init give similar speed); He et al. 2602.16849 (initial frequencies decide learned ones) | "extends the init-time result to mid-training edits" |
| 6 | re-memorise then generalise after the edit | NOT FOUND | - | observation, with counts |
| 7 | multiplication: index Fourier fails, discrete-log Fourier works | NOT NOVEL (the basis) | Nguyen 2606.17399 "The Discrete-Log Clock"; Jeong 2611.30116 | "following Nguyen (2026), we use the discrete-log basis"; only the edit result is ours |
| 8 | straight-line barrier tracks key-frequency overlap | PARTLY DONE | Lin & Wang 2608.25813 (barriers between perturbed and baseline runs); Yunis 2408.11804 (connectivity when top singular vectors are shared); Tian 2610.00620 | "frequency overlap predicts the barrier, echoing Yunis et al." |
| 9 | sharpness tracks loss, not the speedup | PARTLY DONE | Harwani 2610.11206; Xu 2602.16967; Xu 2602.16746 | "consistent with Harwani (2026)" |
| 10 | freezing W_E or W_U mid-plateau blocks the grok; W_E lr x10 helps little | PARTLY DONE / tension | AlquBoj 2505.15624 (embedding lr helps); Mehendale 2610.35112; Jia 2609.18078 | report the conflict with AlquBoj and possible reasons (full batch, transformer, mid-training) |
| 11 | re-init everything but the edited W_E: seed-dependent | PARTLY DONE | GrokTransfer 2504.13292; Jia 2609.18078; Howe 2607.04333 | "a within-model variant of GrokTransfer; seed-dependent" |
| 12 | periodic number-embedding structure across Pythia checkpoints | PARTLY DONE | Zhou et al. 2024; Kantamneni & Tegmark 2502.00873; Fu et al. 2604.20817 (Convergent Evolution) | "a checkpoint-level trace; the structure itself is known" |

Also found (unreviewed, not papers): github.com/marshallchen99/grokking-mechinterp (post-hoc frequency surgery,
discrete-log re-indexing); github.com/yuseunghogi-commits/grokking-frequency-selection (frequency steering).

## Dec 2 corrections (after reading each paper's page; details in notes/citations_dec2.md)
- Claim 2: Sivasankar (2606.12966) is NOT a precedent for a triggered intervention: the current version withdraws its
  causal and predictive claims. Closest remaining: Kazanskii 2607.11666 (regulariser switched on mid-run, start sweep).
- Claims 1 and 5: Jeong et al. (read in full) have no own-frequency or wrong-frequency projection mid-training; their random
  subspace control is at initialisation. Hampton et al.'s random frequency sets are at initialisation.
- Claim 7: Nguyen 2606.17399 is an ICML 2026 workshop paper. Claim 9: Harwani's SAM mechanism is proposed, not shown.
- Yildirim: "over 20x" faster onset, not "removes the plateau". Fu et al. author order: Fu, Zhou, Belkin, Sharan, Jia.
