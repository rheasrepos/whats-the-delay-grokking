# Citation verification (Dec 2, second pass; replaces the titles-only pass, kept in notes/archive/)
Method: each 2025-26 paper's arXiv page or PDF was fetched and read by a fetch agent; title, full author list and each claim
our notes attribute to it were checked against the page text. "Partly read" = the PDF was truncated (about 40k characters),
so later sections were not read verbatim. Older papers were checked by search (title, venue, ID) but their pages were not
fetched: take their .bib entries from the official proceedings page.

## A. 2025-26 papers: page read
| arXiv | title | authors (page order) | our claims: result |
|---|---|---|---|
| 2611.30116 | Grokking as a Subspace Search: Computing the Destination Before Training | Sunjae Jeong, Jaeseung Kim, Hyoseok Hwang (23 Nov 2026) | ALL SUPPORTED (read in full): subspace from the multiplication table; S5 median 64,050 -> 150; random subspace "never fits the training set" (at init); rotation at step 5k cuts the delay 2.2x, at 30k 1.4x. Its mid-training controls are only the rotation toward the right subspace and a rotation below chance alignment. It has NO projection onto the model's own current frequencies and NO wrong-frequency or wrong-subspace control mid-training |
| 2611.03156 | Dissecting Geometric Constraints in Grokking: Interaction-Dependent Acceleration in Modular Arithmetic | Zachary A. Hampton, Wasiq Khan, Bilal Khan | SUPPORTED (partly read): 2^4 factorial (projection, readout normalisation, logit scale, weight decay); Fourier-initialised embeddings; Z_113; 768 +- 243 vs 37,350 +- 7,873 epochs (baseline conditional on 8/25 runs crossing); five random five-frequency sets give 760-880 vs 720 +- 215 |
| 2607.04333 | Structure-Specific Representational Priors Causally Control the Grokking Delay | Gunner Levi Howe | SUPPORTED: true structure speeds, wrong structure "no faster than baseline", norm clamp median 8.6x, p = 97. CAVEAT: 2.75x is a best case; the median paired ratio in its Table 1 is 0.80 |
| 2610.35112 | Subspace Crystallization in Grokking: Rank Compression Tracks the Phase Transition | Shlok Mehendale, Paras Chopra | SUPPORTED (partly read): low rank from init does not speed grokking; capping the embedding's rank stops 15 of 20 runs. Exact wording is "a signature of grokking rather than its cause" |
| 2606.17399 | The Discrete-Log Clock: How a Transformer Learns Modular Multiplication | Huu Danh Nguyen | SUPPORTED; CORRECTION: it is a Mechanistic Interpretability WORKSHOP paper at ICML 2026, not main track |
| 2608.25813 | Mapping the Emergence of Regularization-Driven Dynamics in Grokking | Yiming Lin, Yuxuan Wang (6 Oct 2026) | SUPPORTED (partly read): weight-decay pulses only, 239,260 branches; TEST-loss barriers between perturbed and baseline checkpoints |
| 2606.12966 | Learned Structure Shows Up Earlier in the Task's Own Basis: A Controlled Look at a Synchronisation Precursor in Grokking | Achyuthan Sivasankar (NYU) | **OUR NOTE WAS WRONG.** Retitled; the current version WITHDRAWS its earlier causal and predictive claims; the "36-43% faster triggered intervention" is not in the text read. Do not cite it as a precedent for a triggered intervention |
| 2607.11666 | How to Tame Grokking: Representation Geometry as a Control Signal | Maksim A. Kazanskii | SUPPORTED with caveats (partly read): up to 52x is MLP modular addition with failures scored at the budget; transformers 1.48-2.01x; regulariser switched on mid-run; U-shaped start-time sweep |
| 2606.13753 | The Weight Norm Sets the Grokking Timescale: A Causal Delay Law | Truong Xuan Khanh, Doan Hoang Viet, Luu Duc Trung, Phan Thanh Duc | SUPPORTED |
| 2604.13123 | Spectral Entropy Collapse as a Phase Transition in Delayed Generalisation: An Interventional and Predictive Framework for Grokking | Truong Xuan Khanh, Truong Quynh Hoa, Luu Duc Trung, Phan Thanh Duc | SUPPORTED (norm-matched controls; entropy gap predicts remaining time) |
| 2610.11206 | Do Flatter Minima Drive Better Generalization? An Algorithmic Separation in Grokking | Mohnish Harwani | (a) flatness alone does not distinguish: SUPPORTED. (b) "SAM speeds grokking by destabilising memorisation": PROPOSED in a toy model, not demonstrated in trained networks. Venue not on the page (a NeurIPS 2026 listing appeared in search) |
| 2602.16849 | On the Mechanism and Dynamics of Modular Addition: Fourier Features, Lottery Ticket, and Grokking | Jianliang He, Leda Wang, Siyu Chen, Zhuoran Yang | SUPPORTED |
| 2609.18078 | Beyond Embedding Transfer: Architectural Interfaces, Iso-Parameter Scaling, and Preconditioner-Governed Consolidation in Grokking | Zeyu Jia | SUPPORTED (partly read) |
| 2610.00620 | Misalignment of Low-Loss Regions Causes Grokking | Yongding Tian, Zaid Al-Ars, Maksim Kitsak, Peter Hofstee | main claim SUPPORTED; "non-linear low-loss paths" is OUR wording, not theirs |
| 2602.16967 | Early-Warning Signals of Grokking via Loss-Landscape Geometry | Yongzhong Xu | SUPPORTED; NOTE its tasks are SCAN and Dyck-1, not modular arithmetic |
| 2602.16746 | Low-Dimensional and Transversely Curved Optimization Dynamics in Grokking | Yongzhong Xu | SUPPORTED |
| 2604.20817 | Convergent Evolution: How Different Language Models Learn Similar Number Representations | Deqing Fu, Tianyi Zhou, Mikhail Belkin, Vatsal Sharan, Robin Jia | SUPPORTED; CORRECTION: our notes had the author order wrong |
| 2603.05228 | The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology | Alper Yildirim (page: Yıldırım) | CORRECTION: the abstract says spherical topology reduces onset time "by over 20x", not that it removes the plateau; our "Fourier-initialised embeddings add little" claim is not in the abstract (unverified) |
| 2611.19477 | Grokking Can Be Steered: Selecting Desirable Solutions by Choice of Learning Rule | Pascal Sager, Pau Vilimelis Aceituno, Benjamin Grewe, Thilo Stadelmann | SUPPORTED |
| 2505.15624 | Mechanistic Insights into Grokking from the Embedding Layer | H. V. AlquBoj, Hilal AlQuabeh, Velibor Bojkovic, Munachiso Nwadike, Kentaro Inui | SUPPORTED (embedding lr x10 speeds; frozen embeddings slow; P = 97) |
| 2504.13292 | Let Me Grok for You: Accelerating Grokking via Embedding Transfer from a Weaker Model | Zhiwei Xu, Zhiyu Ni, Yixin Wang, Wei Hu (ICLR 2025) | SUPPORTED; their wording is "eliminates delayed generalization" |
| 2310.19470 | Bridging Lottery Ticket and Grokking: Understanding Grokking from Inner Structure of Networks | Gouki Minegishi, Yusuke Iwasawa, Yutaka Matsuo | SUPPORTED; the paper's term is "grokked tickets" |
| 2210.01117 | Omnigrok: Grokking Beyond Algorithmic Data | Ziming Liu, Eric J. Michaud, Max Tegmark | SUPPORTED: constrained weight norm "can almost eliminate grokking"; INCREASING the initial norm induces it |
| 2607.15495 | Verbalizable Representations Form a Global Workspace in Language Models | Wes Gurnee, Nicholas Sofroniew, Adam Pearce, Mateusz Piotrowski, Isaac Kauvar, Runjin Chen, Anna Soligo, Paul Bogdan, Euan Ong, Rowan Wang, Ben Thompson, David Abrahams, Subhash Kantamneni, Emmanuel Ameisen, Joshua Batson, Jack Lindsey | title and authors verified |
| 2602.16698 | Causality is Key for Interpretability Claims to Generalise | Shruti Joshi, Aaron Mueller, David Klindt, Wieland Brendel, Patrik Reizinger, Dhanya Sridhar | page read Nov 30 |
| PhilArchive MILIMF-2 | Interventionist Methods for Interpreting Deep Neural Networks | Raphael Milliere, Cameron Buckner (forthcoming, OUP, ed. Piccinini) | page read Nov 30 |

## B. Older papers: found by search with the stated title and venue (pages not fetched; authors not read from the page)
Power et al. 2022 (arXiv 2201.02177); Nanda et al. 2023 (ICLR); Liu et al. 2022, "Towards Understanding Grokking" (NeurIPS);
Sharma, Ash & Misra 2024 (ICLR; arXiv 2312.13558); Roy & Vetterli 2007 (EPFL record; EUSIPCO); Chughtai, Chan & Nanda 2023
(ICML, PMLR v202); Frankle et al. 2020 (ICML); Garipov et al. 2018 (NeurIPS); Draxler et al. 2018 (ICML); Entezari et al.
2022 (ICLR); Cohen et al. 2021 (ICLR); Cohen et al. 2022 (arXiv); Dinh et al. 2017 (ICML, PMLR v70); Yao et al., PyHessian
(arXiv 1912.07145); Hewitt & Liang 2019 (EMNLP, D19-1275); Yunis et al. 2024 (arXiv 2408.11804); Zhou et al. 2024 (NeurIPS;
arXiv 2406.03445); Kantamneni & Tegmark 2025 (arXiv 2502.00873; ICLR 2025 listing); Littwin et al. 2024 (NeurIPS; arXiv
2407.03475); Srebro, Rennie & Jaakkola 2004, "Maximum-Margin Matrix Factorization" (NIPS); Belkin et al. 2019 (PNAS; arXiv
1812.11118).

## C. What this changes in our notes
- notes/lit_novelty_nov27.md, claim 2: remove Sivasankar as a precedent for a triggered intervention (claims withdrawn).
- Claim 7: Nguyen is a workshop paper; still the prior art for the discrete-log basis.
- Claims 1, 3, 5 vs Jeong et al. (now read in full): their random subspace is applied at INITIALISATION and "never fits";
  ours is applied mid-training and still groks, more slowly. They have no own-frequency or wrong-frequency mid-training
  projection, so rules 46-47 are not in that paper. Howe's "wrong structure gives no speedup" is a wrong-structure LOSS
  prior from the start, not a wrong-frequency projection: different manipulations, state both.
- Earlier wording to drop: "Yildirim removes the plateau", "Harwani shows SAM destabilises memorisation", "Howe 2.75x"
  without "best case", "Tian: non-linear paths", the Fu et al. author order.

## D. Third pass (Dec 2): the truncated papers re-read, older papers' pages fetched, .bib written
Truncated PDFs were re-read through arXiv's HTML versions with offset reads.
| paper | verbatim coverage now | what the later sections add |
|---|---|---|
| Hampton et al. 2611.03156 | full | 760-880 vs 720 confirmed. The only projection is a per-forward-pass normalisation of the hidden vector; NO mid-training edit of the embedding. When the Fourier init is applied is not stated explicitly. Their stated limit: small modular-arithmetic transformers |
| Mehendale & Chopra 2610.35112 | to Section 9 (appendices D.3, E.4 not read) | rank caps are a fixed factorisation from initialisation. Their SVD truncations are EVALUATION-ONLY ("leave the rest of the network unchanged"): no cut-then-continue-training. Random subspaces of equal rank keep 22.7% (MLP) / at most 12.5% (transformer) accuracy |
| Lin & Wang 2608.25813 | full | barriers are LINEAR interpolation, TEST loss; no link to shared Fourier frequencies; also an l1 pulse |
| Sivasankar 2606.12966 | full | "We did not intervene on synchronisation, so we make no causal claim"; "We withdraw the causal claim"; the numbers 36 / 43 do not appear |
| Kazanskii 2607.11666 | to Appendix D | start steps {500, 1000, 2000, 4000, 8000, 16000}; U-shape clear for the MLP, not clearly for the transformer; the regulariser is computed from the model's OWN hidden representations (no oracle basis) |
| Yildirim 2603.05228 | to Section 4.1 | SHORTENS, does not remove: e.g. 54,160 (LayerNorm) vs 2,400 +- 353 epochs (bounded sphere) at lr 1e-4. Fourier init lowers the means further by 109-760 epochs; the paper does not say it "adds little". Venue not stated |
| Harwani 2610.11206 | full | SAM + weight decay up to about 4x faster on mod-97/113 addition (1-2 layer transformers); destabilising memorisation is shown only analytically in a 2-layer toy model. Venue not stated in the text |
| Jia 2609.18078 | full | the donor is a DIFFERENT model trained on a different operation; freezing {W_E, W_U} from t = 0 after transfer does not prevent takeoff, it reduces the post-peak relapse; no "re-initialise everything except the embedding within one model" experiment |
| Tian et al. 2610.00620 | to Section 3.1 (appendices not read) | curved low-loss paths (LLPF) between two independently trained GROKKED models; a memorising-to-generalising path was not found in the text read |
| Sager et al. 2611.19477 | to Appendix E.1 | claim supported for modular addition only (their stated limit); effective neurons about 154 (Adam) vs 254 of 256 |
| AlquBoj et al. 2505.15624 | full | MLPs only ("A key limitation of this work is its focus on MLPs"); the start step of the embedding learning-rate change is not stated |
| Liu et al. 2210.01117 (Omnigrok) | full | constant weight norm "largely eliminates grokking" (1-layer transformer, mod 113); no speed figure; venue not on the page |

Older papers: titles and FULL author lists read from the proceedings or arXiv pages (LASER, Chughtai, Dinh, Hewitt & Liang,
Zhou, Srebro, Roy & Vetterli, Kantamneni & Tegmark, PyHessian, Belkin, Power, Nanda, Liu 2022, Frankle, Garipov, Draxler,
Entezari, Cohen 2021, Cohen 2022, Yunis, Littwin). Venues for Nanda, Liu 2022, Garipov, Entezari and Cohen 2021 come from
a search index, not from the arXiv page. Littwin et al.'s author ORDER was read from a broken page header: check it.

Consequences for our framing:
- Rule 16/20-style "cut a checkpoint mid-plateau, then keep training" is not in Mehendale & Chopra (their truncations are
  evaluation-only), nor is a mid-training embedding edit in Hampton et al.
- Rule 43/51: Lin & Wang's barriers are linear and not tied to frequencies; Tian et al. connect two grokked models by a
  curve, as rule 51 does for edited vs unedited runs.
- Rules 29B/34 (freezing mid-plateau blocks the grok) vs Jia (freezing after transfer does not prevent takeoff):
  different settings; state both rather than cite Jia as agreeing.
- Rule 24 (re-initialise all but the edited embedding) is not in Jia; GrokTransfer remains the closest.
- Still not read word for word: Mehendale appendices D.3 and E.4; Tian appendices; Sager from Appendix F; Kazanskii
  Appendices D-G; Yildirim after Section 4.1.

The .bib (blog/assets/bibliography/) now has entries for all of the above, built from the author lists read here.

## E. Dec 4 pass: proposal citations, class papers, two bib fixes (pages read by a fetch agent; quotes <15 words)

Proposal citations (never checked before):
- "2026 paper: cutting single matrices destroys grokked solutions" = Xu 2026, arXiv 2602.18649, "Global Low-Rank, Local
  Full-Rank: The Holographic Encoding of Learned Algorithms" (single author; venue not shown). Multi-task modular
  arithmetic mod 97, shared-trunk transformers. Quote: "truncating the singular value decomposition of even a single weight
  matrix destroys performance." CAUTIONS: (1) it truncates the CHANGE dW = W_final - W_init, not W itself (laser.py cuts W);
  (2) internal inconsistency: intro says per-matrix rank 64 gives chance (~1%), its Table 4 lists 0.035-0.869 by weight
  decay; (3) Mehendale & Chopra (already in bib, 2610.35112) report the opposite for W: truncation to the top d_0.99
  directions "keeps at least 99.26% of test accuracy". The two are not direct contradictions (dW vs W, different ranks).
  Project's own number for comparison: rank-2K cut of W_out / W_U at the reference checkpoint, median clean error 0.33 /
  0.34 (interp_2K.md).
- DeMoss et al., "The Complexity Dynamics of Grokking", arXiv 2412.09810 (DeMoss, Sapora, Foerster, Hawes, Posner; arXiv
  page gives DOI 10.1016/j.physd.2025.134859, journal not named). Method read in full: complexity = size after SVD low-rank
  truncation (per-layer threshold on normalised singular values) + quantization + bzip2, accepted only if loss changes
  < epsilon; computed at checkpoints across training. Setup is close to this project: 1-layer transformer, p = 113,
  d_model 128, 4 heads, MLP 512. CORRECTION to the proposal's wording ("only to measure complexity, not to unlock
  generalization"): the measuring part is right, but they also train with a spectral-entropy regularizer ("penalizing
  their intrinsic dimension") plus weight noise to induce grokking. So: SVD is used to measure; a rank-related penalty is
  used during training; no post hoc cut is used to unlock.
- "LASER follow-up" = Chen, Bruna & Bietti, "Distributional Associations vs In-Context Reasoning: A Study of Feed-forward and
  Attention Layers", ICLR 2025 (arXiv 2406.03068). Abstract: feed-forward layers "tend to learn simple distributional
  associations such as bigrams". Fig 1: MLPs learn these "before attention develops in-context reasoning" (synthetic
  2-layer model). Pythia-1B: predicting "the" is learnt from ~10 steps, before the task; LASER on MLP weights at 14K steps
  raises the [IO]/"the" ratio 2.3x -> 12.3x. The mechanism is framed as a possible explanation, not shown. NOTE for the
  report: this paper ran LASER across Pythia (1B) training checkpoints on tasks Pythia can do (IOI, factual recall) -
  the closest prior work to rule 56, which hit a floor at 160m on Bios Gender.

Class papers (added to the bib, Dec 4):
- Frankle & Carbin, ICLR 2019 (poster), arXiv 1803.03635.
- Penedo et al., The FineWeb Datasets, NeurIPS 2024 Datasets and Benchmarks, vol 37, pp 30811-30849, arXiv 2406.17557.
- DeepSeek-R1: Nature 645, 633-638 (2025), DOI 10.1038/s41586-025-09422-z, title "DeepSeek-R1 incentivizes reasoning in
  LLMs through reinforcement learning"; arXiv 2501.12948 has a different title and credits "DeepSeek-AI". The received /
  accepted dates were not read verbatim: do not quote them.
- Yue et al., NeurIPS 2025 (oral), arXiv 2504.13837; two different authors are both named Yang Yue.
- Liu et al. (Dr. GRPO), "Understanding R1-Zero-Like Training: A Critical Perspective": COLM 2025 per the paper's own header
  (class PDF); arXiv 2503.20783 shows no venue; also an ICML 2025 AI for Math workshop poster.
- Shenfeld, Pari & Agrawal, "RL's Razor: Why Online Reinforcement Learning Forgets Less", ICLR 2026, arXiv 2509.04259.

Bib fixes: Littwin et al. author order confirmed on the NeurIPS 2024 page (order was already right; entry changed to
NeurIPS 2024). Omnigrok confirmed ICLR 2023 (poster, "top 25%"). Bib now 56 entries, no duplicate keys, braces balanced;
old version scripts/old/bib_pre_dec4.bib.
