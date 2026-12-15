# Grokking post's core interventions survive novelty check

Of the seven claims checked, the three intervention results hold up as new, as far as a search through Dec 14 2026 can tell. Those are (a) the mid-plateau projection of $W_E$ onto its own top-$K$ Fourier frequencies against wrong-frequency and random-subspace controls, (b) LASER/SVD truncation during the plateau doing worse than a norm-matched random projection, and (c) weight decay having to act on all parameters. Each has neighbors, but none of them uses the same design. The three dynamics claims, (d) the weight-decay-dependent regimes, (e) output-side structure forming before the embedding's, and (f) neuron correlation rising at the grok, are partly anticipated. Prior work reports related scalar diagnostics or orderings, but not the per-matrix or per-neuron measurements in the post, so these should be presented as refinements, with credit to the earlier work. Claim (g), re-fit then generalize after the edit, was not found as a reported observation, but it is a natural consequence of the standard grokking sequence, so it should be stated modestly. For Related work, Liu et al. (NeurIPS 2022) is safe to cite for the idea that grokking comes from learning a structured representation of the input embeddings, which happens only in a "Goldilocks zone" of hyperparameters. The Welch Labs video is "The most complex model we actually understand," published Dec 20, 2025. Coverage of the newest papers is limited (see the last section), so "to our knowledge" wording is warranted throughout.

## Liu et al. frame grokking as embedding-structure learning

The paper is **"Towards Understanding Grokking: An Effective Theory of Representation Learning"** by Ziming Liu, Ouail Kitouni, Niklas Nolte, Eric J. Michaud, Max Tegmark and Mike Williams (MIT). It appeared at **NeurIPS 2022** (Advances in Neural Information Processing Systems 35). arXiv v1 is dated May 20 2022 and v2 Oct 14 2022 ([arXiv 2205.10343](https://arxiv.org/abs/2205.10343); [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2022/hash/dfc310e81992d2e4cedc09ac47eff13e-Abstract-Conference.html)). The paper's claims are:

- "generalization originates from structured representations."
- "generalization coincides with the emergence of structure in the embeddings" (Fig. 1 caption).
- Training falls into **four phases: comprehension, grokking, memorization and confusion.**
- Representation learning happens **only in a "Goldilocks zone"**, which contains both comprehension and grokking.
- Memorization follows when a fast decoder is paired with slow representation learning.
- "a certain amount of weight decay proves beneficial to generalization."

The quotes are from [arXiv PDF v2](https://arxiv.org/pdf/2205.10343v2).

Suggested Related-work sentence: *Liu et al. (2022) argue that grokking occurs when a network learns a structured representation of its input embeddings. Using an effective theory and phase diagrams, they show that this generalization happens only within a "Goldilocks zone" of hyperparameters such as decoder and representation learning rates and weight decay.* This sentence fits the post well, because the post's intervention acts directly on the input embedding and so tests Liu et al.'s claim causally.

## The three intervention results have no published match

**(a) Own-frequency projection of $W_E$: NEW.** No paper found projects the embedding, mid-plateau, onto the model's *own current* top-$K$ Fourier frequencies and compares that against wrong-frequency and equal-size random-subspace projections. The nearest neighbors differ in an important way:

- **Jeong/Kim/Hwang** ([arXiv 2611.30116](https://arxiv.org/abs/2611.30116)) use an oracle subspace with random controls only at initialization.
- **Hampton, Khan & Khan** ([arXiv 2611.03156](https://arxiv.org/pdf/2611.03156)) randomize frequency sets only at initialization.
- **Xu** ([arXiv 2504.13292](https://arxiv.org/abs/2504.13292)) is the remaining paper on the list you already had; this search did not re-check it.
- **Howe** ([arXiv 2607.04333](https://arxiv.org/pdf/2607.04333)) has the closest "wrong structure" control, but it is a supervised-contrastive loss, not a projection. True-structure priors generalized in 22/30 runs, a coherent-but-wrong sibling in 14/15, and random partitions in 0/20. "Only the true structure also accelerates grokking (up to 2.75×)."
- Other mid-training interventions change different objects, and none uses a Fourier projection with wrong-frequency controls:
  - representation mixing with a norm-matched control ([2604.13123](https://pith.science/paper/2604.13123))
  - the GeomDR spectral regularizer on hidden representations, with up to 52× speedups ([2607.11666](https://arxiv.org/abs/2607.11666))
  - embedding-specific learning rates and sampling ([2505.15624](https://arxiv.org/abs/2505.15624))
  - the R2G repel loss ([ICML 2026 poster](https://icml.cc/virtual/2026/poster/65146))

Suggested wording: *To our knowledge, prior Fourier-subspace interventions either fix an oracle subspace or randomize frequencies at initialization (Jeong et al.; Hampton et al.), or impose structure through an auxiliary loss (Howe). We instead project the embedding mid-plateau onto the model's own emerging frequencies, with wrong-frequency and random-subspace controls.*

**(b) Mid-plateau LASER truncation, worse than a norm-matched random projection: NEW.**

- Existing SVD work on grokking truncates *final* weights for evaluation only. Xu reports that per-matrix SVD "fail[s] at sub-full rank" ([arXiv 2602.18649](https://arxiv.org/abs/2602.18649)), and that SVD truncation, pruning and scaling all fail to preserve multi-task solutions ([arXiv 2602.18523](https://arxiv.org/pdf/2602.18523)).
- Other work caps rank from initialization (Mehendale & Chopra, [arXiv 2610.35112](https://arxiv.org/html/2610.35112v1)).
- The closest *mid-training* subspace edits project gradients rather than weights ([arXiv 2602.16746](https://arxiv.org/pdf/2602.16746)).
- Xu's evaluation-time failures fit the post's result, and are worth citing as supporting evidence.

Suggested wording: *Unlike post hoc SVD truncation of trained grokking models (Xu, 2026), we truncate during the plateau and continue training. Top-rank truncation underperforms a norm-matched random projection.*

**(c) Weight decay must cover all parameters: NEW.**

- Every paper read uses one global weight-decay coefficient. Nanda et al. show that removing weight decay entirely prevents grokking ([arXiv 2301.05217](https://arxiv.org/pdf/2301.05217)).
- The closest per-component work is Li's low-rank decay. It applies a nuclear-norm penalty only to attention and MLP matrices and does no layer-subset ablation ([arXiv 2606.04405](https://arxiv.org/html/2606.04405)).
- AlquBoj et al. note that uniform decay unbalances embedding updates, but they do not ablate it by layer ([arXiv 2505.15624](https://arxiv.org/pdf/2505.15624)).

Suggested wording: *Prior work removes weight decay globally (Nanda et al., 2023) or applies spectral penalties to block weights only (Li, 2026). We find that restricting decay to the output alone, or to everything except the output, prevents grokking in our runs.*

## Dynamics claims refine published regime and ordering results

**(d) Weight-decay strength changes where the transition happens: PARTLY ANTICIPATED.** That weight decay sets regimes and timescales is well established:

- Nanda et al. find that more weight decay groks faster ([arXiv 2301.05217](https://arxiv.org/pdf/2301.05217)).
- Verma reports a critical $\lambda_c$ and memorization, grokking and collapse regimes, using attention-head diagnostics ([arXiv 2605.20441](https://arxiv.org/abs/2605.20441)).
- Xu finds "distinct dynamical regimes" across weight-decay settings ([arXiv 2602.18523](https://arxiv.org/pdf/2602.18523)).
- Sivasankar and Pracher et al. derive a timescale proportional to $1/\lambda$ ([2606.12966](https://arxiv.org/html/2606.12966v2); [2609.26679](https://arxiv.org/html/2609.26679)).
- Xu's holographic paper describes "dynamically coordinated updates spanning all matrices" ([Consensus record](https://consensus.app/papers/details/w:f96ab434-cae4-45e3-92ae-226fe8b93d7f/)). That is close to the high-decay picture, but it is not tied to $\lambda$.

What is new is the per-matrix contrast: a transition confined to Fourier structure at $\lambda = 0.3$ versus reorganization across the whole network at $\lambda = 3$.

Suggested wording: *Weight decay is known to set distinct grokking regimes and timescales (Verma, 2026; Xu, 2026). We add a per-matrix view: at weight decay 0.3 the transition is confined to Fourier structure, while at weight decay 3 many matrices reorganize together.*

Note: one extraction of Nanda's appendix gave grok times that conflict with its own "larger decay groks faster" sentence, so check App. D.1 before quoting any numbers.

**(e) Output side reaches half-way before the embedding: PARTLY ANTICIPATED.** No paper states this ordering for Fourier structure:

- Nanda et al. track Fourier sparsity of both $W_E$ and $W_L = W_U W_{\text{out}}$ in Fig. 7 but do not say which leads ([arXiv 2301.05217](https://arxiv.org/pdf/2301.05217)).
- AlquBoj et al. report a supporting ordering in a different metric and architecture: "W drives early optimization progress, while E fine-tunes generalization" ([arXiv 2505.15624](https://arxiv.org/pdf/2505.15624)).
- Sivasankar finds that MLP frequency synchronization settles about 1,700 steps before the grok, but never measures the embedding ([arXiv 2606.12966](https://arxiv.org/html/2606.12966v2)).

Suggested wording: *Consistent with reports that downstream weights lead and embeddings refine later (AlquBoj et al., 2025), we find the MLP and output side reach their half-way point before the embedding's Fourier structure does.*

**(f) Neuron correlation rises at the grok: PARTLY ANTICIPATED.** No paper read measures pairwise MLP-neuron correlation over training. The closest results point the same way:

- Sivasankar's Frequency Synchronization Degree, a measure of frequency *sharing* rather than correlation ([arXiv 2606.12966](https://arxiv.org/html/2606.12966v2)).
- He et al.'s finding that neuron magnitudes "remain close across all neurons" ([arXiv 2602.16849](https://arxiv.org/pdf/2602.16849)).
- Verma's rise in attention-head cosine similarity around onset, from 0.93 to 0.995 ([Moonlight review](https://www.themoonlight.io/en/review/weight-decay-regimes-in-grokking-transformers-cheap-online-diagnostics)).

Suggested wording: *Neuron correlation rises at the grok, which cuts against the intuition that cleanup removes redundancy. This parallels rising frequency synchronization among MLP neurons (Sivasankar, 2026) and head similarity (Verma, 2026), though neither measures neuron correlation directly.*

**(g) Re-fit, then generalize, after the edit: NEW, but modest.** Grokking is by definition train-first, test-later, but no paper found reports this two-stage recovery after a mid-training perturbation. The nearest is a linear-model relaxation-rate result from a secondary summary that has not been verified ([arxivlens](https://arxivlens.com/paperview/details/grokking-on-the-weight-decay-clock-a-rate-hierarchy-from-softly-broken-symmetries-9820-8b1fc939)).

Suggested wording: *After the edit, the model first re-fits the training set and generalizes a few hundred steps later, a compressed re-run of the grokking sequence.* Give the lag next to the original plateau length.

| Claim | Verdict | Closest papers |
|---|---|---|
| (a) own vs wrong vs random Fourier projection | NEW | 2611.30116, 2611.03156, 2607.04333 |
| (b) mid-plateau LASER vs norm-matched random | NEW | 2602.18649, 2602.18523, 2610.35112 |
| (c) decay must cover all parameters | NEW | 2301.05217, 2606.04405, 2505.15624 |
| (d) regimes differ by decay strength | PARTLY ANTICIPATED | 2605.20441, 2602.18523, 2606.12966 |
| (e) output side before embedding | PARTLY ANTICIPATED | 2505.15624, 2301.05217, 2606.12966 |
| (f) neuron correlation rises at grok | PARTLY ANTICIPATED | 2606.12966, 2602.16849, 2605.20441 |
| (g) re-fit then generalize | NEW (modest) | none direct |

## Welch Labs citation and search limits

Suggested citation: **Welch Labs, "The most complex model we actually understand," YouTube, Dec 20, 2025, https://www.youtube.com/watch?v=D8GOeCFFby4** ([YouTube](https://www.youtube.com/watch?v=D8GOeCFFby4)). The date was read through a fetch tool, not raw metadata, but two independent secondary sources give the same date ([GIGAZINE](https://www.gigazine.net/gsc_news/en/20260112-most-complex-ai-model); [notes page](https://ruixen-fe.vercel.app/notes/welch-labs/2025-12-20_the-most-complex-model-we-actually-understand)). The video popularizes Nanda et al.'s modular-addition analysis, so cite it as an explainer next to [arXiv 2301.05217](https://arxiv.org/abs/2301.05217), not in place of it.

The search had five limits:

- **arXiv listings for Nov 27 to Dec 14 2026 could not be browsed day by day.** The arXiv API, the listing search and the Semantic Scholar API were blocked, so coverage of very recent papers depends on search engines.
- **Several full texts were not read**, so an appendix ablation could have been missed. These are:
  - Verma 2605.20441
  - Kazanskii 2607.11666
  - the ICML R2G paper
  - Xu's holographic paper
  - the later parts of He et al. and of Nanda's appendix
  - Omnigrok, Varma et al.
  - Nanda's LessWrong post
  - OpenReview ICLR 2027 submissions
- **Many quotes come from tool extraction and need spot-checking** against the PDFs before publication. This applies especially to Liu et al.'s Sec. 3.2 and 4.x quotes and to Nanda's weight-decay timings.
- Two sources are AI-generated secondary summaries, and their dates and details are unverified: the "Weight-Decay Clock" page and the Moonlight review.
- The Jeong 2611.30116 and Xu 2504.13292 entries come from your existing list and were not re-checked here.

## Conclusion

The post's strongest contribution is methodological. Earlier work tests Fourier or low-rank structure at initialization, after training, or through a loss. The post edits the weights *mid-plateau* against matched controls, and that is what makes (a) through (c) defensible as new. The dynamics findings are better presented as per-matrix and per-neuron resolutions of regime and ordering effects others have seen in aggregate, which is a more honest and still interesting framing. Finding (f) directly challenges the common "cleanup prunes redundancy" story, so it deserves careful controls, such as shuffled-neuron baselines, before the post leans on it.


## Source check (Dec 14, pages fetched after the report above)

- **Liu et al. 2205.10343** (ar5iv): both quotes verbatim in the abstract; Fig. 1 caption sentence verbatim. CONFIRMED.
- **Verma 2605.20441**: title, sole author Lucky Verma, submitted 2026-05-19. Attention-head diagnostics only (head cosine similarity, entropy, head re-initialization); no per-matrix analysis by weight decay. Regimes: memorization, developmental grokking, collapse; lambda_c = 0.0158; tested weight decays 0.003-0.07, {0.1, 0.5, 1.0, 2.0}, and 10. First ~40k characters verbatim, the rest from a tool summary.
- **Xu 2602.18523**: title, sole author Yongzhong Xu, PDF dated Feb 19 2026. "distinct dynamical regimes and a sharp no-decay failure mode"; lambda >= 0.5 fast, <= 0.3 slow. No per-matrix breakdown by weight decay. SVD of Delta W = W_grok - W_init from the final snapshot only. First ~40k characters verbatim.
- **Li 2606.04405**: title, sole author Mingyu Li (Beijing Normal University), "Preliminary Draft". Low-Rank Decay "applied only to attention and MLP weight matrices within transformer blocks". No layer-subset ablation. Read in full.
- **Sivasankar 2606.12966**: v2 title "Circuit Synchronization Precedes Generalization: A Causal Precursor to Grokking"; v3 (2026-10-11, current as of a copy from 2026-10-20) has the title in our .bib. v3: "This version withdraws the causal and predictive claims of v1." The FSD lead (+1,722 steps) is v2 only; v3 says synchronisation is weakly related to grokking time (pooled rho = 0.18). Do not cite v2 numbers. Verdict (f) above should drop Sivasankar as support.
- **Nanda et al. 2301.05217, App. D.1** (PDF p. 26): text says "larger amounts of weight decay lead to faster grokking"; numbers read ~3k epochs at 0.3, 5-10k at 1.0, 20k at 3.0 (the opposite). Section 5.3 and the Fig. 27 caption agree with the text. Unresolved; do not quote the numbers.
