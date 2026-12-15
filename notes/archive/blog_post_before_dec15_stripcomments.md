---
layout: distill
title: "What's the delay? Editing the embedding toward the task's structure skips most of the wait between memorization and generalization in modular arithmetic"
description: "Grokking models memorize fast and generalize late. In modular arithmetic, whose solution is known to be built from waves suited to sin and cos operations, nudging the embedding toward that wave structure partway through the wait makes the model generalize sooner, saving a median 90-97% of the remaining training time. Edited a quarter of the way in, it reaches generalization in about 70% fewer total training steps."
date: 2026-12-15
future: true
htmlwidgets: true

authors:
  - name: Rhea Madhogarhia
    url: "https://rheamad.vercel.app"
    affiliations:
      name: New York University

# must be the exact same name as the post
bibliography: 2026-12-15-rm7722-whats-the-delay.bib

# Each name must match its section heading exactly, or the links break.
toc:
  - name: "Introduction"
    subsections:
      - name: "Visualizing the memorization-to-generalization (m-g) plateau"
  - name: "Background"
    subsections:
      - name: "Grokking and the cleanup phase"
      - name: "The Fourier circuit: the model solution"
      - name: "Why might low rank matter for grokking?"
  - name: "Setup"
  - name: "Where is the delay?"
  - name: "Hypothesis: Editing the embedding ends the plateau"
    subsections:
      - name: "The edit and its controls"
      - name: "Time to grok after the edit"
      - name: "Which frequencies the circuit ends with"
  - name: "Is the embedding's key part needed?"
    subsections:
      - name: "Holding or zeroing the embedding's key part during training"
      - name: "Removing it from the trained model"
  - name: "A method without hindsight, and where it transfers"
  - name: "Which parts of the transformer drive the delay"
  - name: "Important negative results: what the m-g plateau is not"
    subsections:
      - name: "Predictions that failed, and what they showed"
  - name: "Discussion"
  - name: "Related work"
  - name: "Limitations and scope"
  - name: "Future work and open questions"
    subsections:
      - name: "Why it might matter: compute, data, and what we give models"
  - name: "Conclusion"
  - name: "AI-use statement"
  - name: "Acknowledgments"
  - name: "Appendix"
    subsections:
      - name: "LASER rank cuts"
      - name: "Early signals that need no hindsight"
      - name: "Corrections"
      - name: "Other observations"
      - name: "Rules and decision log"
---
<style>
d-article h2, main h2 { font-size: 2.0em; font-weight: 700; margin-top: 2.2em; padding-bottom: 0.2em; border-bottom: 1px solid #ddd; }
d-article h3, main h3 { font-size: 1.45em; font-weight: 700; margin-top: 1.8em; }
d-article h4, main h4 { font-size: 1.15em; font-weight: 700; margin-top: 1.4em; }
p[style="margin-bottom:4px"] { font-size: 0.85em; color: #444; font-family: -apple-system, Helvetica, Arial, sans-serif; letter-spacing: 0.01em; }
.caption:not([style*="border-left"]) { font-size: 0.8em !important; line-height: 1.5 !important; color: #555 !important; padding-left: 12px; border-left: 2px solid #e4e4e4; margin: 6px 0 1.6em 0; }
d-article img.img-fluid, main img.img-fluid { max-width: 88%; display: block; margin-left: auto; margin-right: auto; }
@media (max-width:760px){.circfloat{float:none!important;width:100%!important;margin:0 0 12px 0!important}}
</style>


<p style="margin-bottom:4px"><b>Figure 1.<span id="fig-1"></span> The training path of one run, on its two main directions of movement</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/pathplane_contour.png" class="img-fluid" %}
<div class="caption">
  Training path of one run (one model trained from scratch with its own random seed, here seed 3) on the plane of its two largest directions of movement. Left: training loss; right: clean test accuracy, same plane and path. <b>Dots are equally spaced in time, so bunched dots mean slow movement.</b>
</div>

<details class="caption" style="border:1px solid #ddd;padding:6px 10px;border-radius:6px"><summary><b>For readability, and to make sure you can follow along, here is the color key used throughout this experiment!</b> (click to open)</summary><b style="color:#e8711c">edit</b> = the $W_E$ Fourier edit (also orange in figures); <b style="color:#1fa89f">other frequencies</b> = the control that keeps the same number of frequencies, but not the model's own; <b style="color:#1f6fb2">random subspace</b> = the control that keeps a random subspace of the same size and norm; <b style="color:#6b6b6b">no edit / restart</b> = the control that continues training from the same checkpoint with nothing changed; <b style="color:#d6336c">m-g plateau</b> = the stretch between memorization and generalization. In tables, green ✓ = the effect is there, red ✗ = it is not, yellow ~ = mixed. The thin bar on the left of each section: <span style="color:#d6336c">pink</span> = looking for the delay, <span style="color:#e8711c">orange</span> = the edit and the method, <span style="color:#7d3c98">purple</span> = which parts drive the delay, <span style="color:#c0392b">red</span> = negative results, grey = context. In the rank-cut figures of the appendix, teal marks the cut (the color of $W_U$ in the model diagrams), and in figures that draw one line per run, teal or other colors mark runs; those captions say so.</details>

<div class="caption" style="padding:4px 10px"><b>Roadmap:</b> <a href="#where-is-the-delay" style="color:#d6336c">where is the delay?</a> &rarr; <a href="#hypothesis-editing-the-embedding-ends-the-plateau" style="color:#e8711c">the edit</a> &rarr; <a href="#is-the-embeddings-key-part-needed" style="color:#e8711c">is the key part (the part of $W_E$ the finished circuit uses) needed?</a> &rarr; <a href="#a-method-without-hindsight-and-where-it-transfers" style="color:#e8711c">a method without hindsight</a> &rarr; <a href="#which-parts-of-the-transformer-drive-the-delay" style="color:#7d3c98">which parts drive the delay</a> &rarr; <a href="#important-negative-results-what-the-m-g-plateau-is-not" style="color:#c0392b">what the <b style="color:#d6336c">plateau</b> is not</a> &rarr; <a href="#discussion">what it means</a></div>


<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Introduction

A small transformer trained on modular addition memorizes its training pairs in a few hundred steps, then spends tens of thousands more steps on a <span style="color:#d6336c">plateau</span> where test accuracy stays near zero, before it suddenly generalizes <d-cite key="power2022grokking"></d-cite> (<a href="#fig-8">Figure 8</a>). In fact, the folk story behind grokking comes from a story about an OpenAI researcher forgetting to turn off training for a seemingly failed model training attempt. By the team lead's account, the team member training the network went on vacation and forgot to stop it <d-cite key="ananthaswamy2024grok"></d-cite>. Grokking was seemingly an emergent ability where a model goes from being a bad model on unseen data, to a usable model that, even if it makes mistakes, is implementing a solution rather than memorizing and regurgitating. Nanda et al. <d-cite key="nanda2023progress"></d-cite> split training on this task into memorization, circuit formation and cleanup, and the point at which test accuracy jumps is generalization. Recreating Nanda's experiments (with a few tweaks, listed in [Setup](#setup); the optimizer is AdamW, as in theirs), in my runs, memorizing takes about 3% of the time it takes to grok (generalize). The <span style="color:#d6336c">plateau</span> (the time between memorization and generalization) is still only partly understood, and it seems to be most of training (it was the vacation of that one OpenAI researcher). <b>So I wondered if I could take a mechanistic interpretability approach to understanding what the model does as accuracy <span style="color:#d6336c">plateaus</span>, and how to better model the training of this one-layer transformer.</b> What besides accuracy ought I look at to understand what the <span style="color:#d6336c">plateau</span> is spent on, and how can I get to generalization sooner? I find in this project that understanding a pretty general basis of the problem structure<b>, that modular addition can be solved with a Fourier solution, is enough to shorten training time on modular addition.</b> This has been untested at scales larger than a two-layer transformer, and preliminary research on small language models like Pythia does not have conclusive results yet. 

I chose to scope this experiment at a toy transformer because Nanda et al. <d-cite key="nanda2023progress"></d-cite> found the exact algorithm this model ends up using, so the task comes <b>with a known answer to check against.</b> The initial inspiration for this research started from wondering if a LASER <d-cite key="sharma2024truth"></d-cite> rank cut resembled what happened during grokking's cleanup period, and if it was, then I may be able to reduce training time to reach generalization of the model to a solution type. Early on, I found that a LASER cut does not do the cleanup, even though cutting does shorten the <span style="color:#d6336c">plateau</span> somewhat, and a random subspace of the same rank shortens it as much ([Appendix: LASER rank cuts](#laser-rank-cuts)). <b>But, what does end the <span style="color:#d6336c">plateau</span> is an <span style="color:#e8711c">edit</span> to the very first layer, $W_E$, the embedding layer.</b> Mid-plateau, I keep only the few strongest Fourier frequencies of the token embedding $W_E$ and delete everything else (every other Fourier component of the 113 number rows is set to zero; no other weight changes). Training then generalizes within a few hundred steps (130-610, against 650-21,150 for the same checkpoint trained on without the <span style="color:#e8711c">edit</span>, a median 90-97% of the remaining training time saved), wherever in the <span style="color:#d6336c">plateau</span> the <span style="color:#e8711c">edit</span> is made, and <b style="color:#1fa89f">other frequencies</b> work almost as well as the model's own. Thus, the fact that they are Fourier frequencies, and that modular addition is known to reliably be solved using sin and cos (Welch Labs has a great video on this <d-cite key="welchlabs2025complex"></d-cite>), is enough to give the model the structure it needs. This points towards the idea that the period from memorization to generalizing is not just cleanup, but mostly a search or period of exploring structures until it lands on Fourier (Jeong et al. <d-cite key="jeong2026subspace"></d-cite> also frame grokking as a subspace search). The mechanism is untested here, but I hope that the visualization and measures I track throughout will inspire further readings and research on mechanisms of solution structure discovery in transformers or models at large!!


<b>tldr;</b> the <b style="color:#e8711c">edit</b> replaces the embedding $W_E$, partway through the <span style="color:#d6336c">plateau</span> (at 0.25, 0.5 or 0.8 of the way to the step where the run would grok on its own), with its own few strongest Fourier frequencies (the shape the finished model ends up using), and training continues. My controls keep the same number of <span style="color:#1fa89f">other frequencies</span>, a <span style="color:#1f6fb2">random subspace</span> of the same size, or change nothing (<span style="color:#6b6b6b">no edit</span>, the restart). Table <a href="#tab-1">1</a> summarizes the headline results.

<p style="margin-bottom:4px"><b>Table 1.<span id="tab-1"></span> Headline results (details and sources in each section)</b></p>

| Question | Result |
|---|---|
| (Preliminary question) Does a LASER cut do the cleanup? | <span style="color:#c0392b">✗ No, the rank-2K cut moves the non-circuit share halfway to its end value in 0 of 12 runs ([Appendix](#what-does-a-rank-cut-remove))</span> |
| Does training from a cut checkpoint grok sooner? | <span style="color:#c9a000">~ Yes, 33 of 36 runs (median 18-53% of the <b style="color:#6b6b6b">restart's</b> remaining time saved), but a <b style="color:#1f6fb2">random subspace</b> of the same rank does as well ([Appendix](#does-a-rank-cut-speed-up-the-training-that-follows))</span> |
| Does projecting $W_E$ onto its own top Fourier frequencies end the <span style="color:#d6336c">plateau</span>? | <span style="color:#2e8b2a">✓ Yes, 130-610 steps vs 650-21,150 for the <span style="color:#6b6b6b">restart</span>; median 90-97% of the <span style="color:#6b6b6b">restart's</span> remaining time saved</span> |
| Does it matter which frequencies? | <span style="color:#c9a000">~ Which frequencies, not really, since <span style="color:#1fa89f">other frequencies</span> save 87-96%, close to the model's own. Whether they are Fourier frequencies at all, yes, since a <span style="color:#1f6fb2">random subspace</span> of the same size saves only 58-79%</span> |
| Are the model's particular frequencies needed? | <span style="color:#c0392b">✗ No, zeroing them late slows grokking 59-221% (6/6), and the runs grok on other frequencies</span> |
| Does it need hindsight? | <span style="color:#2e8b2a">✓ No, my method, fixed on 3 seeds, transfers unchanged to new seeds, $p = 97$, 2 layers, widths 256/512, $n = 111, 115$</span> |

<div class="caption">Green ✓: the effect asked about is there (the <span style="color:#e8711c">edit</span> or method works); red ✗: it is not; yellow ~: mixed.</div>

<p style="margin-bottom:4px"><b>Figure 2.<span id="fig-2"></span> Steps to grok after the edit vs when it was made, by condition</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/report_actII.png" class="img-fluid" %}
<div class="caption">
  Steps from the $W_E$ <span style="color:#e8711c">edit</span> to clean accuracy $\geq 0.95$, by condition and <span style="color:#e8711c">edit</span> time (fresh seeds 3-5; one line per base run; <span style="color:#1fa89f">other frequencies</span> and random = mean of 3 draws). <b style="color:#e8711c">Orange</b> = own frequencies (the <span style="color:#e8711c">edit</span>), <b style="color:#1fa89f">teal</b> = <span style="color:#1fa89f">other frequencies</span>, <b style="color:#1f6fb2">blue</b> = <span style="color:#1f6fb2">random subspace</span>, <b style="color:#6b6b6b">grey</b> = <b style="color:#6b6b6b">no edit</b>. Own and <span style="color:#1fa89f">other Fourier</span> frequencies grok within hundreds of steps. A <span style="color:#1f6fb2">random subspace</span> of the same size is slower. <span style="color:#6b6b6b">No edit</span> is slowest.
</div>

<p style="margin-bottom:4px"><b>Figure 3.<span id="fig-3"></span> Steps to grok vs setting: the method on new seeds and settings</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/report_transfer.png" class="img-fluid" %}
<div class="caption">
  The method (when to edit and how many frequencies to keep, both read from $W_E$ during training and fixed on seeds 0-2) applied unchanged to new seeds and settings. <span style="color:#e8711c">Orange</span> = method, <span style="color:#1f6fb2">blue</span> = <span style="color:#1f6fb2">random subspace</span> (one shared draw for all runs, not one per run), <span style="color:#6b6b6b">grey</span> = <span style="color:#6b6b6b">no edit</span>.
</div>

### Visualizing the memorization-to-generalization (m-g) plateau

I will call the stretch between memorization and the grok the *<span style="color:#d6336c">m-g plateau</span>*.
Figure <a href="#fig-1">1</a>, at the top, shows one training run (seed 3) projected onto the two directions the weights moved most. Dots are equally spaced in time. The network memorizes by step 300 (it fits the training pairs without the general algorithm, in effect a lookup table) but does not generalize until about step 27,700. In between, the dots bunch up, which means the weights barely move for most of training. This view is post hoc and descriptive. The plane holds 91% of the path's variance and checkpoints sit a median 0.27 off it, so it is a representative cross section of the loss landscape, but not a complete representation of it. Figure <a href="#fig-4">4</a> shows the loss on each problem along the same run, and Figure <a href="#fig-5">5</a> shows the path in 3-D.


<p style="margin-bottom:4px"><b>Figure 4.<span id="fig-4"></span> Loss on each problem vs training step: training pairs vs clean test pairs</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/clean_loss_heatmap.png" class="img-fluid" %}
<div class="caption">
  Per-pair loss at every checkpoint of the same run: training pairs (top), clean test pairs (bottom). Clean pairs stay high, then drop together rather than one by one. Training-loss spikes start at about step 26,800, before the grok at 27,700. Loss and accuracy alone say little more than that every held-out problem flips near the grok.
</div>

<details>
<summary><b>Wanna see the model's path in 3-D?</b> (interactive; drag to rotate)</summary>
<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 5.<span id="fig-5"></span> The training path of one run in 3-D (interactive)</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/pathplane3d.html' | relative_url }}" loading="lazy" frameborder="0" scrolling="auto" height="700px" width="100%"></iframe>
</div>
</details>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Background

### Grokking and the cleanup phase

<div class="circfloat" style="float:right;width:34%;min-width:220px;margin:0 0 12px 18px">
<p style="margin-bottom:4px"><b>Figure 6.<span id="fig-6"></span> Numbers as angles: the trained embedding on its frequency-29 plane</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/grok_circle.png" class="img-fluid" %}
<div class="caption">
  Each number $a$ read from one trained run's $W_E$ (weight decay 1, seed 3, step 30,000), on its frequency-29 cos/sin directions. Numbers become angles, $a \mapsto 2\pi \cdot 29a/113$, and adding numbers adds angles, so $10 + 30$ lands on $40$, wrapping once around. This plane holds 29% of $W_E$'s squared norm. To watch this circle form over training, see <a href="#fig-14">Figure 14</a>. The math is Nanda et al.'s <d-cite key="nanda2023progress"></d-cite>.
</div>
</div>

Grokking is delayed generalization. Training accuracy reaches 1 early, and test accuracy jumps long afterward <d-cite key="power2022grokking"></d-cite>. Nanda et al. <d-cite key="nanda2023progress"></d-cite> split it into memorization, circuit formation and cleanup, the phase where weight decay removes the memorizing components, right when test accuracy finally jumps. Grokking seemed uninterpretable at first because of how sudden the jump was. The model went from being terrible at solving the problem, to being almost perfect at it, even on unseen examples. 

<div markdown="1" style="overflow:hidden">

*To see this yourself:* scrub or play the widget below (Figure <a href="#fig-7">7</a>). Each square is one problem. Watch the held-out squares stay <span style="color:#c0392b">red</span> through the <span style="color:#d6336c">plateau</span> and then turn <span style="color:#2e8b2a">green</span> together at the grok.

<div>
  <p style="margin-bottom:4px"><b>Figure 7.<span id="fig-7"></span> Which problems the model gets right vs training step</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/answertable.html' | relative_url }}" frameborder="0" scrolling="auto" height="810px" width="100%" style="max-width:600px;display:block;margin:0"></iframe>
</div>
<div class="caption">
  Each square is one problem a + b (mod 113): row a, column b. <span style="color:#2e8b2a">Green</span> = answered correctly, <span style="color:#c0392b">red</span> = wrong. Step through training and watch which problems it gets right, and when.
</div>

</div>

<div style="clear:both"></div>

### The Fourier circuit: the model solution

While humans do addition in many ways, sometimes automatically, sometimes mentally or by hand, the finished model solves $a + b \bmod p$ in three steps <d-cite key="nanda2023progress"></d-cite>. It turns each number into an angle, adds the two angles, and reads off which answer sits at that angle. For a key frequency $k$, number $a$ becomes the angle $wa$ with $w = 2\pi k / p$, and the trig identities do the adding:

$$
\cos\big(w(a+b)\big) = \cos(wa)\cos(wb) - \sin(wa)\sin(wb), \qquad w = \frac{2\pi k}{p}
$$

The logit for a candidate answer $c$ is a sum over the $K$ key frequencies,

$$
\operatorname{logit}(c) \approx \sum_{k \in \text{keys}} \alpha_k \cos\big(w_k (a + b - c)\big),
$$

which is largest exactly when $c \equiv a + b \pmod p$. Each term combines the cos and sin products above, since $\cos(w(a+b-c)) = \cos(w(a+b))\cos(wc) + \sin(w(a+b))\sin(wc)$, which is the form Nanda et al. write out <d-cite key="nanda2023progress"></d-cite>. Each run uses $K = 3$ or $4$ of the 56 possible frequencies, and which ones depends on the seed. Here $K$ is counted at the neuron level, following Nanda et al., so the key frequencies are the smallest set such that keeping only their modes in the MLP neurons' activations leaves clean test accuracy within 0.01 of the full model's. **The *key part* of $W_E$ is its component along the cos/sin directions of those key frequencies.**<d-footnote>An earlier count, read off the output matrix, gave 3 to 41 and was corrected. See <a href="#corrections">Appendix: Corrections</a>.</d-footnote> Step one is visible directly in a trained model's embedding (Figure <a href="#fig-6">6</a>). Projected onto the cos/sin directions of one key frequency, the numbers sit on a circle, number $a$ at angle $2\pi k a / p$.

<!-- DRAFT (Dec 15), Rhea to edit. -->
**What "problem structure" means here.** Addition mod $p$ is a cyclic group, and the cosines and sines at frequencies $k = 1, \dots, (p-1)/2$ are exactly that group's irreducible representations (its Fourier basis). So "knowing the problem's **structure" means knowing the task's symmetry**, which picks the basis.<d-footnote>A basis is a set of directions such that every vector is exactly one combination of them, like the x, y and z axes for 3-D space. Here the vectors are columns of $W_E$ over the 113 numbers, and the Fourier basis is the constant vector plus the cos and sin waves at each frequency. Written as the columns of a matrix $B$, keeping part of a basis is the projection $B B^\top$ used by the edit.</d-footnote> Networks trained on other groups use those groups' representations in the same way <d-cite key="chughtai2023toy"></d-cite>. For a non-commutative group such as $S_5$, the basis is the group's representations, not plain Fourier.

<details markdown="1">
<summary><b>What is a group, and what are $\mathbb{Z}_p$ and $S_5$?</b> (click to open)</summary>

A **group** is a set $G$ with an operation $\circ$ that combines two elements into a third, such that:

$$
\begin{aligned}
&\text{closure: } a \circ b \in G, \qquad \text{associativity: } (a \circ b) \circ c = a \circ (b \circ c),\\
&\text{identity: some } e \text{ has } e \circ a = a \circ e = a, \qquad \text{inverses: each } a \text{ has an } a^{-1} \text{ with } a \circ a^{-1} = e.
\end{aligned}
$$

**Addition mod $p$** is the group $\mathbb{Z}_p = \{0, 1, \dots, p-1\}$ with

$$
a \circ b = (a + b) \bmod p, \qquad e = 0, \qquad a^{-1} = (p - a) \bmod p.
$$

It is *cyclic*, meaning every element is $1 + 1 + \dots + 1$, so the whole group goes around one circle, like the hours on a clock face. It is also *commutative*, meaning $a + b = b + a$.

**$S_5$** is the group of all orderings (permutations) of 5 objects, with "do one reordering, then the other" as the operation. It has $5! = 120$ elements, and it is *not* commutative. Swapping objects 1 and 2 and then 2 and 3 gives a different order from doing the two swaps the other way round.

A **representation** turns each group element into a matrix so that combining elements becomes multiplying matrices: $\rho(a \circ b) = \rho(a)\,\rho(b)$. For $\mathbb{Z}_p$, frequency $k$ gives a rotation:

$$
\rho_k(a) = \begin{pmatrix} \cos(2\pi k a / p) & -\sin(2\pi k a / p) \\ \sin(2\pi k a / p) & \cos(2\pi k a / p) \end{pmatrix}, \qquad \rho_k(a + b) = \rho_k(a)\,\rho_k(b).
$$

Adding numbers becomes adding angles, which is the trig identity $\cos(x + y) = \cos x \cos y - \sin x \sin y$ the Fourier circuit computes. These rotations, one per frequency, are the irreducible representations of $\mathbb{Z}_p$, and the <span style="color:#e8711c">edit</span> keeps the constant plus $K$ of them. For $S_5$ the irreducible representations are matrices of sizes 1, 1, 4, 4, 5, 5 and 6, because the group is not commutative, so a network learning $S_5$ needs those instead of plain waves <d-cite key="chughtai2023toy"></d-cite>.

</details>

### Why might low rank matter for grokking?

<!-- DRAFT (Dec 14), Rhea to edit: framing for rank and LoRA. -->
A common guess in deep learning is that what matters in a weight matrix lives in a few directions. LoRA fine-tunes large models by training only a low-rank update <d-cite key="hu2022lora"></d-cite>,

$$
W = W_0 + BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k),
$$

and training objectives can be optimized inside <span style="color:#1f6fb2">random subspaces</span> far smaller than the number of parameters <d-cite key="li2018intrinsic"></d-cite>, including when fine-tuning language models <d-cite key="aghajanyan2021intrinsic"></d-cite>. LASER applies the same idea after training, keeping only the top-$k$ singular directions of one matrix <d-cite key="sharma2024truth"></d-cite>. Weight decay ties this to grokking. On a product of two matrices it acts like a nuclear-norm penalty <d-cite key="srebro2004maximum"></d-cite>,

$$
\|W\|_* = \min_{W = UV^\top} \tfrac{1}{2}\big(\|U\|_F^2 + \|V\|_F^2\big),
$$

so cleanup might be a slow reduction in rank. Rank cuts shorten the <span style="color:#d6336c">plateau</span> but do not do the cleanup ([Appendix: LASER rank cuts](#laser-rank-cuts)). Restricting to a small subspace is what helps, and for the embedding, *which* subspace matters. The <span style="color:#e8711c">edit</span> that ends the <span style="color:#d6336c">plateau</span> keeps a chosen set of directions, the embedding's own Fourier frequencies. How many directions to keep was not varied systematically. Unlike LoRA, which learns both its low-rank update and its directions, the <span style="color:#e8711c">edit</span> fixes the directions in advance and projects $W_E$ onto them, with no training.

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Setup

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_plain.png" class="img-fluid" %}
</div>
<div class="caption">This section of the experiment uses the 1-layer transformer. Colors match the matrix colors in the figures. The grids are drawn small for readability, so their cell counts do not match the real sizes. The labels give the real shapes.</div>

**Task and model.** Addition mod $p = 113$ (also 97), with 30% of the $p^2$ pairs used for training, following Nanda et al. <d-cite key="nanda2023progress"></d-cite>, using a 1-layer transformer with $d_{\text{model}} = 128$, 4 heads and 512 MLP neurons, trained full-batch with AdamW (learning rate $10^{-3}$, betas $(0.9, 0.98)$, weight decay 1; also 0.3 and 3) for 40,000 steps. Differences from Nanda's setup are initialization, trainable biases, float32. Nanda's exact setup gives the same pattern. Table <a href="#tab-2">2</a> compares the two setups.
<!-- DRAFT (Dec 15): Nanda et al.'s values from Section 3 of their paper; ours from src/model.py, src/train.py and README.md. -->
<p style="margin-bottom:4px"><b>Table 2.<span id="tab-2"></span> Setup: Nanda et al. vs this experiment</b></p>

| | Nanda et al. <d-cite key="nanda2023progress"></d-cite> | This experiment |
|---|---|---|
| Task, modulus | $a + b \bmod 113$ | ✓ same (also $p = 97$; composite $n = 111, 115$) |
| Training share of pairs | 30% | ✓ same (also 20% and 15% in transfer tests) |
| Model | 1 layer, $d_{\text{model}} = 128$, 4 heads, 512 ReLU MLP units, no LayerNorm, untied embed/unembed | ✓ same (also 2 layers; widths 256 and 512) |
| Optimizer | full-batch AdamW, lr $10^{-3}$, weight decay 1 | ✓ same (also weight decay 0.3 and 3); betas (0.9, 0.98) |
| Length | 40,000 epochs (full batch, so steps) | ✓ 40,000 steps |
| Initialization, biases, loss precision | their code's initialization, frozen zero biases, float64 loss | ✗ PyTorch default initialization, trainable MLP biases, float32 loss (a run with their settings was checked as robustness) |
| When it groks | no accuracy threshold; test loss and accuracy curves | ✗ first evaluation with clean test accuracy $\geq 0.95$ |
| Interventions | ablations of the trained model | ✗ new, mid-training <span style="color:#e8711c">edits</span> of $W_E$ with controls |

**Clean test pairs.** A held-out pair $(a, b)$ is **clean** if its swap $(b, a)$ is also held out of training. Clean pairs matter because $a + b = b + a$, so a model that memorized $(b, a)$ can answer $(a, b)$ through that commutative shortcut without generalizing. That shortcut alone puts all-pairs test accuracy near 0.27 during the <span style="color:#d6336c">plateau</span>, while clean accuracy stays near zero until the grok (<a href="#fig-8">Figure 8</a>, dashed vs green). Every result here therefore uses clean pairs.

**Time to grok.** For an <span style="color:#e8711c">edit</span> or cut at step $t_0$,

$$
T = \min\{\, t : \text{clean accuracy}(t_0 + t) \geq 0.95 \,\}.
$$
The 0.95 threshold is my choice (Nanda et al. do not define grokking by an accuracy threshold), and the exact value barely matters. In the 12 base runs, clean accuracy climbs from 0.5 to 0.99 within a median 4.7% (at most 6.8%) of the grok step, so a threshold of 0.9 or 0.99 moves the grok step by a few percent. The cut-then-train comparison in the appendix ([Does a rank cut speed up the training that follows?](#does-a-rank-cut-speed-up-the-training-that-follows)) points the same way (cut sooner than <span style="color:#6b6b6b">restart</span>, in 4-6 of 6 runs per condition) at every threshold from 0.5 to 0.99.

**Restart and time saved.** The baseline is the <b style="color:#6b6b6b">restart</b>: the same checkpoint, <span style="color:#6b6b6b">no edit</span>, training continued with a fresh optimizer (checkpoints store weights only, so every branch starts a fresh AdamW).<d-footnote>A fresh optimizer may itself change training speed. Every branch, the restart included, starts one, so the comparison is the same across conditions. The restart is not slowed by its fresh optimizer. Its $T$ is 0.77-1.02 times the base run's own remaining steps without any restart (median 0.86-0.95 at each edit time, 36 runs), so savings measured against an uninterrupted run would be, if anything, slightly larger.</d-footnote> <b>The share of the <span style="color:#6b6b6b">restart's</span> remaining time saved is</b>

$$
1 - \frac{T_{\text{edit}}}{T_{\text{restart}}}.
$$

Both times are counted from the edit, so this is a share of the training time that remained, not of the whole run from step 0.

**Interventions.** A *cut* replaces a matrix by its best rank-$k$ approximation. Two different letters are used. Lowercase $k$ is the rank a cut keeps (swept for the rank cuts in the appendix), and capital $K$ is the number of key frequencies the edit keeps. Each frequency is a cos and a sin direction, so a cut that keeps exactly the circuit has $k = 2K$. The *<span style="color:#e8711c">edit</span>* projects $W_E$ onto a few Fourier frequencies (defined in [the edit section](#the-edit-and-its-controls)). *Hold* and *zero* act on $W_E$'s key-frequency part after every training step: hold resets it to its value at the start, zero sets it to zero ([defined here](#is-the-embeddings-key-part-needed)). Each comes with controls of the same size (<span style="color:#1f6fb2">random subspaces</span>, <span style="color:#1fa89f">other frequencies</span>) and with a *<span style="color:#6b6b6b">restart</span>*: the same checkpoint trained on with no intervention and a fresh optimizer.

**Base runs and <span style="color:#e8711c">edit</span> times.** <span style="color:#e8711c">Edits</span> are made at 0.25, 0.5 and 0.8 of each base run's clean grok step, counted from the start of training (step 0), not from memorization. So "0.5" means halfway, in training steps, to the step at which that run grokked on its own. Every fraction like 0.25 or 0.8 in this experiment is read the same way. This is different from the stretched axis in some figures below, where memorization is 0 and the grok is 1 for every run, so that runs with plateaus of different lengths can be compared. Seeds 0-2 were used to find patterns and calibrate. Seeds 3-5 are fresh tests. Every test was written down, with its pass mark, before it ran, to prevent moving the goalposts <d-cite key="nosek2018preregistration"></d-cite> ([Appendix: Rules and decision log](#rules-and-decision-log)).

<p style="margin-bottom:4px"><b>Figure 8.<span id="fig-8"></span> Accuracy vs training step for the base runs</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/summary_fig1_training.png" class="img-fluid" %}
<div class="caption">
  Training curves of the base runs (seeds 0-2, $p = 113$, weight decay 1, log $x$-axis). <span style="color:#6b6b6b">Grey</span>: training accuracy, at 1 by about step 400-500. Black dashed: test accuracy on all held-out pairs, near 0.27 because of commutativity. <b style="color:#2e8b2a">Green</b>: clean test accuracy, near 0 until the grok at steps 17,897 / 14,637 / 20,602 (dashed).
</div>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #d6336c;padding-left:14px;margin-left:-17px">

## Where is the delay?

<div class="caption" style="border-left:3px solid #d6336c;padding:2px 10px;margin:6px 0 14px"><b>tldr:</b> of 53 measures, only the Fourier concentration of $W_E$ and $W_U$ and the effective rank of $W_L$ change fastest at the grok. That is a lead, not a cause, so the next section intervenes on $W_E$ directly.</div>


<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_open_search.png" class="img-fluid" %}
</div>
<div class="caption">Which part of the model this section measures (hatched = measured).</div>

To look for what the <span style="color:#d6336c">plateau</span> is spent on, I tracked 53 measures of the model's weights and neurons (sizes, ranks and Fourier concentration of each matrix, and neuron statistics) at every checkpoint of every run and marked where each one changes fastest. The test was written before it ran. A measure passes if its fastest change falls within 2 checkpoints of the grok in at least 4 of 6 held-out runs. Three passed, namely the Fourier concentration<d-footnote>Fourier concentration of a matrix is the share of its non-constant Fourier energy along the number axis held by its 5 strongest frequencies.</d-footnote> of the embedding $W_E$ (6 of 6), the Fourier concentration of the unembedding $W_U$ (6 of 6), and the effective rank <d-cite key="roy2007effective"></d-cite> of $W_L = W_U W_{\text{out}}$ (4 of 6). Weight size, the weight-decay term, the gradient norm and the biases did not (0 of 6) (Figures <a href="#fig-9">9</a> and <a href="#fig-10">10</a>).

*Related: $\operatorname{erank}(W_L)$ as an early signal, in [Appendix: Early signals that need no hindsight](#early-signals-that-need-no-hindsight).*

My reading at the time was that this was descriptive and did not give me a mechanistic understanding.

<!-- DRAFT (Dec 14): two new views of the same spikes; Rhea to choose which of the three figures to keep. -->
<p style="margin-bottom:4px"><b>Figure 9.<span id="fig-9"></span> Spike times of the main measures vs position in the m-g plateau, six runs lined up at the grok</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/open_search_gels_main_scaled.png" class="img-fluid" %}
<div class="caption">
  The same spikes with every run's <span style="color:#d6336c">m-g plateau</span> stretched to the same length: 0 = memorization (dotted), 1 = the grok (dashed), so the six runs' groks line up. One color per run. <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i> Weight decay 0.3 <span style="color:#d6336c">plateaus</span> are about 10 times longer in steps (grok at 62,455-71,192 vs 3,805-9,596), so the same distance on this axis is many more steps for them. Most spikes fall just after memorization or at the grok. The middle of the <span style="color:#d6336c">plateau</span> is quiet for most measures. Bold rows were named before the hold-out run. The rest are exploratory.
  Shown: the 12 measures named before the hold-out run, plus exploratory measures whose largest spike is at the grok in at least 3 of 6 runs (22 of 53). The other 31 are in the appendix ([Early signals](#early-signals-that-need-no-hindsight)).
</div>

<details>
<summary><b>Show the original per-run view</b></summary>
<p style="margin-bottom:4px"><b>Figure 10.<span id="fig-10"></span> When each of 53 measures changes fastest, per held-out run</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/open_search.png" class="img-fluid" %}
<div class="caption">
  This figures shows <b>when each of 53 measures changes fastest, on the 6 held-out runs</b>: one row per measure, one tick per spike in that measure's speed of change (tick size = spike height), colors = runs, $x$ = training step / clean grok step (dashed = grok). <b>Ticks before 1.5 times the memorization step are ignored. The rows that pile up at the grok are the Fourier concentration of $W_E$ and of $W_U$ and the effective rank of $W_L$.</b><br>Code names: `four` = Fourier concentration (share of energy in the top 5 frequencies; for neurons, the top 10 two-dimensional modes), `erank` = effective rank, `srank` = stable rank, `fro` = Frobenius norm, `s1` = top singular value, `hs/` = uses hindsight (the end-of-training key frequencies), `attn_ab` = attention from "=" to $a$ and $b$, `w_l` = $W_U W_{\text{out}}$.
  Each run is stretched to its own grok step (weight decay 3 runs grok at 3,805-9,596 steps, weight decay 0.3 runs at 62,455-71,192), so the same $x$ is not the same amount of training. Figure <a href="#fig-11">11</a>, in the pop-up just below, puts all runs on one axis of training steps.
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>
</details>

<details>
<summary><b>Show the same spikes on one axis of training steps</b> (not stretched)</summary>
<p style="margin-bottom:4px"><b>Figure 11.<span id="fig-11"></span> Spike times of the main measures vs training step (not stretched)</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/open_search_gels_main.png" class="img-fluid" %}
<div class="caption">
  The same spikes on one axis of training steps (log scale) for all six runs, split by kind of measure; one color per run (blues = weight decay 0.3, warm colors = weight decay 3; specific to this figure, not the color key), and each run's grok is a dashed line in its color. All six runs grok, weight decay 3 at 3,805-9,596 steps, weight decay 0.3 at 62,455-71,192. Bold rows were named before the hold-out run. The rest are exploratory.
  Shown: the 12 measures named before the hold-out run, plus exploratory measures whose largest spike is at the grok in at least 3 of 6 runs (22 of 53). The other 31 are in a second figure in the appendix ([Early signals](#early-signals-that-need-no-hindsight)).
</div>
</details>

Two patterns are visible here (descriptive, post hoc, 3 runs per weight decay). Most measures have their largest spike soon after memorization, not at the grok. And every measure whose largest spike landed at the grok in exactly 3 of 6 runs (8 measures, namely ranks and sizes of attention, the MLP and $W_U$, and the neurons' Fourier concentration) did so in the 3 runs with weight decay 3 and none with weight decay 0.3. Only the Fourier concentration of $W_E$ and $W_U$ spikes at the grok in every run at both settings. Notice that the measures that pick out the grok everywhere are both about Fourier structure at the two ends of the model, while everything else either fires right after memorization or depends on the weight decay.

<details>
<summary><b>Show the spikes animated</b> (interactive: Sweep plays training forward; Runs steps through the runs)</summary>

*To watch it happen:* press Play (Sweep) in the widget below (Figure <a href="#fig-12">12</a>) to run training forward. Spikes bunch up just after memorization and again at the grok, with a quieter middle. Runs mode steps through the six runs one at a time.

<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 12.<span id="fig-12"></span> Spike times vs training step, animated</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/spikeanim.html' | relative_url }}" frameborder="0" scrolling="auto" height="1250px" width="100%"></iframe>
</div>
<div class="caption">
  Animated version: Sweep plays training forward with fading (onion-skin) trails. Runs steps through the six runs with earlier ones as ghosts, so rows that stay sharp are consistent across runs.
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>
</details>


<!-- DRAFT (Dec 14), Rhea to edit: plateau story figures; the reading is Rhea's to make. -->
<p style="margin-bottom:4px"><b>Figure 13.<span id="fig-13"></span> Key measures vs training step, with every plateau stretched to the same length</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/plateau_story_scaled.png" class="img-fluid" %}
<div class="caption">
  Continuous curves for the six held-out runs, each stretched so memorization is at 0 and the grok at 1. Each run's x-axis is rescaled so that its memorization step is 0 and its grok is 1, so $x = 0.5$ means halfway through that run's own <span style="color:#d6336c">plateau</span>. The <span style="color:#d6336c">plateaus</span> differ a lot in length (3,455-9,296 steps at weight decay 3, 61,805-70,692 at 0.3), so the same $x$ is not the same number of steps across runs. Circuit and rest share use the key frequencies from the end of training (so this analysis needs hindsight). The same curves on one axis of training steps are in the appendix ([Early signals that need no hindsight](#early-signals-that-need-no-hindsight)).
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>

<details>
<summary><b>Show the continuous curves for every run</b> (the same data as <a href="#fig-41">Figure 41</a> in the appendix)</summary>
<p style="margin-bottom:4px"><b>Six measures vs training step, aligned to the grok (same as Figure 41)</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/aligned_average.png" class="img-fluid" %}
<div class="caption">
  All 12 base runs, each stretched to its own grok step (thin lines = runs, thick = median, band = middle half; dashed = grok). These curves show the slow build-up through the plateau that the spike times above cannot.
</div>
</details>

Descriptive and post hoc. While clean accuracy stays near 0, the Fourier concentration of $W_E$ and $W_U$ and the circuit's share of $W_L$ rise slowly through the whole <span style="color:#d6336c">plateau</span>, along nearly the same path in all six runs once each <span style="color:#d6336c">plateau</span> is scaled to the same width. $W_E$'s Fourier concentration crosses the method's threshold (0.192) between 0.26 and 0.52 of the way through the <span style="color:#d6336c">plateau</span> and is 0.61-0.72 at the grok in every run.

*To see what forms in the embedding:* open the widget below (Figure <a href="#fig-14">14</a>) and click the suggested views. In the top view the numbers close into a circle just before the grok. Switch the color to position on the circle to see that they sit in order of $29a \bmod 113$, like hours on a clock.

<details>
<summary><b>Show the embedding organizing over training</b> (interactive; drag to rotate, play or scrub through training)</summary>
<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 14.<span id="fig-14"></span> Token embeddings vs training step (3D, with suggested views)</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/embedcloud.html' | relative_url }}" loading="lazy" frameborder="0" scrolling="auto" height="1300px" width="100%"></iframe>
</div>
<div class="caption">
  Each dot is one number's embedding (a row of $W_E$) on the three directions along which the final embeddings vary most (they hold 42% of the final variance); color = the number, 0 (<span style="color:#1fa89f">teal</span>) to 112 (<span style="color:#e8711c">orange</span>). Each frame is rescaled to fill the box, because weight decay shrinks the embeddings. One run (weight decay 1, seed 3), post hoc, descriptive.
 What forms is a circle. By the end each number sits at the angle $2\pi \cdot 29a/113$ in the top view, the clock-like Fourier representation that Nanda et al. describe <d-cite key="nanda2023progress"></d-cite>. Welch Labs animates the same idea <d-cite key="welchlabs2025complex"></d-cite>. Order passes 0.9 at step 24,900 and the ring shape passes 0.8 at step 26,700, before the grok at 27,700. This is how the circle does modular addition. The angle of $a$ plus the angle of $b$ is the angle of $(a + b) \bmod 113$, because $2\pi \cdot 29(a+b)/113$ wraps around after a full turn, exactly as 113 wraps to 0. By the end the dots are all about the same distance from the center, so the number is carried by the angle, not the size. The zoom card shows how much weight decay shrinks the whole cloud.
</div>
</details>



Is the training signal already pointed at the circuit during the <span style="color:#d6336c">plateau</span>? The share of the gradient on $W_E$ that falls in the subspace the finished circuit uses rises only slowly, from near the level a <span style="color:#1f6fb2">random subspace</span> of that size would get (0.044-0.080) to 0.115-0.278 at 0.8 of the grok, and then jumps to 0.43-0.62 at the grok (6 fresh runs, descriptive; the subspace uses hindsight). Figure <a href="#fig-15">15</a> shows these shares over training.

<p style="margin-bottom:4px"><b>Figure 15.<span id="fig-15"></span> Share of W_E's gradient, update and weights in the circuit's subspace vs training step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/grad_share_we.png" class="img-fluid" %}
<div class="caption">
  Share of $W_E$'s gradient (left), its actual change between checkpoints (middle) and its weights (right) that lies in the final circuit's subspace, vs training step / grok step (log scale; dotted line = the grok). Dashed: the share a <span style="color:#1f6fb2">random subspace</span> of that size would hold, $(2K+1)/p$. Legend: tf = weight decay 1, wd3 = weight decay 3, s = seed.
</div>

<details markdown="1">
<summary><b>Tables: share of the gradient, the actual update and the weights in the circuit subspace, by fraction of the grok</b> (click to open)</summary>

Share at the checkpoint nearest each fraction of the grok (0.1 to 1.0 = 10% of the way to the grok to the grok itself). Random-subspace level = $(2K+1)/p$, what a random subspace of that size would hold. Tables <a href="#tab-3">3</a>-<a href="#tab-5">5</a> give the numbers.

<p style="margin-bottom:4px"><b>Table 3.<span id="tab-3"></span> Share of the gradient on W_E in the circuit subspace, by fraction of the grok</b></p>

| base run | key frequencies | random-subspace level | 0.1 | 0.25 | 0.5 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wd 1, seed 3 | [11, 29, 41] | 0.062 | 0.082 | 0.091 | 0.117 | 0.173 | 0.542 |
| wd 1, seed 4 | [8, 26, 54] | 0.062 | 0.102 | 0.118 | 0.150 | 0.278 | 0.482 |
| wd 1, seed 5 | [28, 41, 46, 47] | 0.080 | 0.105 | 0.118 | 0.147 | 0.252 | 0.617 |
| wd 3, seed 3 | [23, 29] | 0.044 | 0.057 | 0.065 | 0.087 | 0.141 | 0.428 |
| wd 3, seed 4 | [8, 26, 54] | 0.062 | 0.088 | 0.114 | 0.159 | 0.256 | 0.495 |
| wd 3, seed 5 | [41, 47] | 0.044 | 0.061 | 0.077 | 0.084 | 0.115 | 0.512 |

<p style="margin-bottom:4px"><b>Table 4.<span id="tab-4"></span> Share of the actual change of W_E between checkpoints in the circuit subspace</b></p>

| base run | key frequencies | random-subspace level | 0.1 | 0.25 | 0.5 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wd 1, seed 3 | [11, 29, 41] | 0.062 | 0.059 | 0.056 | 0.070 | 0.112 | 0.032 |
| wd 1, seed 4 | [8, 26, 54] | 0.062 | 0.066 | 0.058 | 0.083 | 0.073 | 0.157 |
| wd 1, seed 5 | [28, 41, 46, 47] | 0.080 | 0.074 | 0.071 | 0.092 | 0.152 | 0.109 |
| wd 3, seed 3 | [23, 29] | 0.044 | 0.045 | 0.051 | 0.064 | 0.084 | 0.011 |
| wd 3, seed 4 | [8, 26, 54] | 0.062 | 0.064 | 0.065 | 0.095 | 0.120 | 0.017 |
| wd 3, seed 5 | [41, 47] | 0.044 | 0.052 | 0.043 | 0.051 | 0.075 | 0.012 |

<p style="margin-bottom:4px"><b>Table 5.<span id="tab-5"></span> Share of W_E itself in the circuit subspace</b></p>

| base run | key frequencies | random-subspace level | 0.1 | 0.25 | 0.5 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wd 1, seed 3 | [11, 29, 41] | 0.062 | 0.076 | 0.090 | 0.111 | 0.169 | 0.477 |
| wd 1, seed 4 | [8, 26, 54] | 0.062 | 0.081 | 0.102 | 0.141 | 0.224 | 0.418 |
| wd 1, seed 5 | [28, 41, 46, 47] | 0.080 | 0.099 | 0.117 | 0.148 | 0.236 | 0.568 |
| wd 3, seed 3 | [23, 29] | 0.044 | 0.054 | 0.065 | 0.081 | 0.128 | 0.351 |
| wd 3, seed 4 | [8, 26, 54] | 0.062 | 0.081 | 0.107 | 0.144 | 0.216 | 0.456 |
| wd 3, seed 5 | [41, 47] | 0.044 | 0.059 | 0.067 | 0.079 | 0.110 | 0.429 |

</details>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #e8711c;padding-left:14px;margin-left:-17px">

## Hypothesis: Editing the embedding ends the plateau

<div class="caption" style="border-left:3px solid #e8711c;padding:2px 10px;margin:6px 0 14px"><b>tldr:</b> it is the Fourier structure, not just any change to $W_E$, and the basis does most of the work. Which frequencies matters much less.</div>

After the spike results, my question was whether these changes are tied to the grok or just correlate with it. The edit is how I tested that.



If the <span style="color:#d6336c">plateau</span> is the time $W_E$ takes to acquire Fourier structure, then handing it that structure should end the <span style="color:#d6336c">plateau</span>.

### The edit and its controls

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_edit.png" class="img-fluid" %}
</div>
<div class="caption">This section of the experiment changes $W_E$ only.</div>

<p style="margin-bottom:4px"><b>Figure 16.<span id="fig-16"></span> LASER rank cut vs W_E Fourier edit: where the kept subspace comes from</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/edit_vs_cut.png" class="img-fluid" %}
<div class="caption">
  Illustration on a toy 113 × 16 matrix, not run data. Top: a LASER cut keeps the top-$k$ singular directions, learned from the matrix itself. Bottom: the Fourier <span style="color:#e8711c">edit</span> keeps fixed cos/sin waves at the top-$K$ frequencies plus the constant. Both keep a small subspace.
</div>

**The <span style="color:#e8711c">edit</span>.** Each column of $W_E$ is a curve over the number line $a = 0, \dots, p-1$, and any such curve is a sum of waves: a constant plus $\cos(2\pi k a/p)$ and $\sin(2\pi k a/p)$ for $k = 1, \dots, (p-1)/2$. In a grokked model these curves are made almost entirely of the few key frequencies. During the <span style="color:#d6336c">plateau</span> they are not. The <span style="color:#e8711c">edit</span> keeps the constant and the cos/sin waves of $W_E$'s own $K$ strongest frequencies *at that checkpoint* ($K = 2$-$6$) and deletes everything else:

$$
W_E \;\to\; B B^\top W_E, \qquad B = \big[\, \mathbf{1},\ \cos(2\pi k a/p),\ \sin(2\pi k a/p) \text{ for the top } K \text{ frequencies} \,\big] \text{ (orthonormalized)}.
$$

Only the 113 number rows change<d-footnote>$W_E$ has 114 rows, the numbers 0 to 112 and the "=" token.</d-footnote> (the "=" row and every other weight are untouched), and training continues. In the Fourier basis this is dropping rows. Rewrite $W_E$ as frequency coefficients, zero all but the kept frequencies, and transform back. No neuron is selected or edited.

**Controls**, at the same checkpoints, are *<span style="color:#1fa89f">other frequencies</span>* (the same construction with other frequencies, 3 draws); a *<span style="color:#1f6fb2">random subspace</span>* of the same dimension, rescaled to the <span style="color:#e8711c">edit</span>'s norm (3 draws); a full-rank *shrink* to the same norm; and the <span style="color:#6b6b6b">restart</span>.

**Results** (Table <a href="#tab-6">6</a>; fresh seeds 3-5; median share of the <span style="color:#6b6b6b">restart's</span> remaining time saved):

<p style="margin-bottom:4px"><b>Table 6.<span id="tab-6"></span> Share of the restart's remaining time saved, by edit time and condition</b></p>

| <span style="color:#e8711c">Edit</span> at | Own frequencies | Other frequencies | Random subspace |
|---|---|---|---|
| 0.25 | 97% | 96% | 58% |
| 0.5 | 96% | 93% | 74% |
| 0.8 | 90% | 87% | 79% |

With its own frequencies the model groks in 130-610 steps, against 650-21,150 for the <span style="color:#6b6b6b">restart</span>. Other frequencies also work in all 54 runs (170-960 steps). Own frequencies are a median 1.55 times faster (a consistent direction in these runs, not a statistically tested difference).  The Fourier <span style="color:#e8711c">edit</span> beats a full-rank shrink to the same norm in 6 of 6 runs, and rescaling the edited $W_E$ back to its original norm keeps the speedup, so this is not about smaller weights. A partial projection, $W_E \to (1-\alpha) W_E + \alpha B B^\top W_E$, needs nearly the whole <span style="color:#e8711c">edit</span>. $\alpha = 0.25$ is 7.9-32 times slower than the full <span style="color:#e8711c">edit</span> ($\alpha = 1$), $\alpha = 0.5$ 5.6-28 times and $\alpha = 0.75$ 3.3-16 times. My reading is that removing the leftover non-Fourier part of $W_E$ matters about as much as adding the Fourier part, since keeping a quarter of it still slows the grok this much.

<p style="margin-bottom:4px"><b>Figure 17.<span id="fig-17"></span> Steps to grok vs how much of the edit is applied (alpha) and how many frequencies are kept (K)</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/strip_edit.png" class="img-fluid" %}
<div class="caption">
  Steps to grok after an <span style="color:#e8711c">edit</span> at 0.5 of the grok, keeping only part of it. Left: the partial projection $W_E \to (1-\alpha) W_E + \alpha B B^\top W_E$ for $\alpha = 0.25, 0.5, 0.75$ and the full edit ($\alpha = 1$, orange). Right: the full projection onto only $K = 1$ or $K = 2$ frequencies vs the method's $K$ (3-4). One <span style="color:#1fa89f">teal</span> line per base run (seeds 0-2, weight decay 1 and 3); grey dots = <span style="color:#6b6b6b">no edit</span> (scored every 100 steps, the rest every 10). Keeping fewer frequencies costs less than a partial projection. $K = 1$ is 1.2-6.1 times slower than the full edit, $\alpha = 0.75$ 3.3-16 times. Descriptive.
</div>

My reading comes from the controls in Table 6. A random subspace of the same size already saves 58-79% of the remaining time, other frequencies save nearly as much as the model's own (87-96% against 90-97%), and the shrink and rescale controls rule out smaller weights. So it is the Fourier structure, not just any change to $W_E$, and which frequencies matters much less.

*Related: for rank cuts, a <span style="color:#1f6fb2">random subspace</span> of the same rank speeds training as much as the cut ([Appendix: Does a rank cut speed up the training that follows?](#does-a-rank-cut-speed-up-the-training-that-follows)).*

*Wanna try the <span style="color:#e8711c">edit</span> yourself?* in the widget below (Figure <a href="#fig-18">18</a>), pick a base run and an <span style="color:#e8711c">edit</span> time, toggle what the <span style="color:#e8711c">edit</span> keeps, and compare the accuracy curves for the model's own frequencies, <span style="color:#1fa89f">other frequencies</span>, a <span style="color:#1f6fb2">random subspace</span> and <span style="color:#6b6b6b">no edit</span>.

<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 18.<span id="fig-18"></span> The W_E Fourier edit: what it keeps, and what happens next</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/wefourier.html' | relative_url }}" frameborder="0" scrolling="auto" height="1100px" width="100%"></iframe>
</div>
<div class="caption">
  The <span style="color:#e8711c">edit</span> projects the 113 number rows of $W_E$ onto the constant plus their own top-$K$ Fourier frequencies. All other weights are unchanged. Toggle to see what the <span style="color:#e8711c">edit</span> keeps. The spectrum is taken at the checkpoint where the <span style="color:#e8711c">edit</span> is made.
</div>

### Time to grok after the edit

Wherever in the <span style="color:#d6336c">plateau</span> I edit, the time after is short and roughly the same, with $T < 600$ at all three <span style="color:#e8711c">edit</span> times in 5 of 6 runs, while the <span style="color:#6b6b6b">restart's</span> $T$ is long and shrinks the later you start (6 of 6). And if I keep the trained, unedited $W_E$ at 0.5 of the grok and re-initialize everything else, the model groks 4.3-35 times sooner than training from scratch (steps after the re-initialization vs the from-scratch grok step, two different quantities).

So, the delay I characterize as the m-g plateau seems to be caused mainly by $W_E$ not having the right structure (basis) yet. That the <span style="color:#d6336c">plateau</span> *is* the time to get $W_E$ there is a reading, not something shown directly. Figure <a href="#fig-19">19</a> shows the time to grok by edit time, and Table <a href="#tab-7">7</a> how much faster than the restart each edit is.

<details>
<summary><b>Show steps to grok vs when the edit was made, seeds 0-2 and 3-5</b> (overlaps Figure <a href="#fig-2">2</a>)</summary>
<p style="margin-bottom:4px"><b>Figure 19.<span id="fig-19"></span> Steps to grok after the edit vs when it was made</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/two_timescale.png" class="img-fluid" %}
<div class="caption">
  Steps from the <span style="color:#e8711c">edit</span> to clean accuracy $\geq 0.95$ against when the <span style="color:#e8711c">edit</span> was made (fraction of the base run's grok step; log $y$-axis). <span style="color:#e8711c">Orange</span>: $W_E$ Fourier projection; <span style="color:#1f6fb2">blue</span>: <span style="color:#1f6fb2">random projection</span> of the same size and norm; <span style="color:#6b6b6b">grey</span>: <span style="color:#6b6b6b">no edit</span> (<span style="color:#6b6b6b">restart</span>). Left: seeds 0-2, where the pattern was noticed; right: seeds 3-5, the fresh test.
</div>
</details>

<details markdown="1">
<summary><b>Table 7.<span id="tab-7"></span> How much faster than the <span style="color:#6b6b6b">restart</span></b> (click to open)</summary>

| <span style="color:#e8711c">edit</span> at (fraction of grok) | own Fourier: % of <span style="color:#6b6b6b">restart's</span> remaining time saved | own Fourier: times faster | <span style="color:#1fa89f">other Fourier</span>: % saved | <span style="color:#1f6fb2">random subspace</span>: % saved |
| --- | --- | --- | --- | --- |
| 0.25 | 94 to 98 (median 97) | 17.1x to 56.7x (median 38.8x) | 92 to 98 (median 96) | 34 to 85 (median 58) |
| 0.5 | 93 to 97 (median 96) | 13.4x to 37.7x (median 26.2x) | 87 to 96 (median 93) | 29 to 87 (median 74) |
| 0.8 | 75 to 95 (median 90) | 4.1x to 22.2x (median 10.5x) | 70 to 93 (median 87) | 74 to 90 (median 79) |

Fresh seeds 3-5, weight decay 1 and 3 (6 base runs per row). Across all 18 cells the own-frequency <span style="color:#e8711c">edit</span> saves 75-98% (median 96%) of the <span style="color:#6b6b6b">restart's</span> time.

</details>

After the <span style="color:#e8711c">edit</span> the model first refits the training set and then generalizes a few hundred steps later (exploratory, post hoc). The <span style="color:#e8711c">edit</span> drops training accuracy to a median 0.07. Training accuracy is back above 0.95 after a median 80 steps (50-130), and clean accuracy reaches 0.95 after a median 230 (130-610), with training first in 18 of 18 runs (fresh seeds 3-5). It is a compressed re-run of the memorize-then-generalize sequence, with a <span style="color:#d6336c">plateau</span> of a few hundred steps instead of tens of thousands (Figure <a href="#fig-20">20</a>).

<p style="margin-bottom:4px"><b>Figure 20.<span id="fig-20"></span> Accuracy, W_U Fourier concentration and W_L rank vs steps after the edit</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/post_edit_first1000.png" class="img-fluid" %}
<div class="caption">
  Clean test accuracy, Fourier concentration of $W_U$ and effective rank of $W_L$ vs training steps after an <span style="color:#e8711c">edit</span> at 0.5 of the grok (seeds 0-2, weight decay 1 and 3; one line per base run; checkpoints every 100 steps). <span style="color:#e8711c">Orange</span>: $W_E$ Fourier <span style="color:#e8711c">edit</span>; <span style="color:#1f6fb2">blue</span>: <span style="color:#1f6fb2">random projection</span> of the same size and norm; <span style="color:#6b6b6b">grey</span>: <span style="color:#6b6b6b">no edit</span> (<span style="color:#6b6b6b">restart</span>). Medians after the <span style="color:#e8711c">edit</span>: clean accuracy 0.04, then 0.50 after 100 steps and 0.96 after 200; $W_U$'s Fourier concentration 0.20, 0.51 (300 steps), 0.79 (1,000); $W_L$'s effective rank 49, 34 (300), 14 (1,000). The readout reorganizes after the embedding and keeps cleaning after the grok. The <span style="color:#6b6b6b">restart</span> stays flat. Descriptive.
</div>

### Which frequencies the circuit ends with

The <span style="color:#e8711c">edit</span> sets the circuit's frequencies. After <span style="color:#e8711c">edits</span> at 0.25 and 0.5, all of the finished circuit's key frequencies are inside the kept set. After an <span style="color:#e8711c">edit</span> at 0.8, half are. Other-frequency runs edited at 0.25 grok on the frequencies they were given, with none of the original keys. Edited at 0.8, about half of their final keys are the model's original ones, so removed structure can come back, much as relearning can bring back knowledge a language model was made to unlearn <d-cite key="hu2025unlearning"></d-cite>. Two selectors that tried to find the basis from training data alone did not find it. Figure <a href="#fig-21">21</a> and Table <a href="#tab-8">8</a> show which frequencies each circuit ends with.


<p style="margin-bottom:4px"><b>Figure 21.<span id="fig-21"></span> Which frequencies the circuit ends with vs edit condition and time</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/freq_final_keys.png" class="img-fluid" %}
<div class="caption">
  Share of the finished circuit's key frequencies that are the model's own top frequencies at the <span style="color:#e8711c">edit</span> (<span style="color:#e8711c">orange</span>), the <span style="color:#1fa89f">other frequencies</span> the <span style="color:#e8711c">edit</span> kept (<span style="color:#1fa89f">teal</span>), or neither (<span style="color:#6b6b6b">grey</span>); mean over runs. Fresh seeds 3-5, weight decay 1 and 3. The later the <b style="color:#1fa89f">other-frequency</b> <span style="color:#e8711c">edit</span>, the more the circuit returns to its own frequencies.
</div>

<details markdown="1">
<summary><b>Table 8.<span id="tab-8"></span> Which frequencies the circuit ends with: medians (share of the final key frequencies in the kept set / in the original top K / in neither)</b> (click to open)</summary>

| <span style="color:#e8711c">edit</span> | <span style="color:#e8711c">edit</span> at 0.25 | <span style="color:#e8711c">edit</span> at 0.5 | <span style="color:#e8711c">edit</span> at 0.8 |
| --- | --- | --- | --- |
| own frequencies (n = 6 each) | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 |
| <span style="color:#1fa89f">other frequencies</span> (n = 18 each) | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.50 / 0.50 / 0.00 |

</details>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #e8711c;padding-left:14px;margin-left:-17px">

## Is the embedding's key part needed?

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_holdzero.png" class="img-fluid" %}
</div>
<div class="caption">This section of the experiment changes the key part of $W_E$, every step.</div>

Here the *key part* of $W_E$ is its component along the cos/sin of the frequencies the finished base run uses. That choice uses hindsight, so this section tests the mechanism, not the method. With $P$ the projector onto that part (or onto a random part of the same size),

$$
\text{hold: } W_E \leftarrow (I - P)\, W_E + P\, W_E^{(t_0)}, \qquad \text{zero: } W_E \leftarrow (I - P)\, W_E,
$$

applied after every training step (Figure <a href="#fig-22">22</a>).

<p style="margin-bottom:4px"><b>Figure 22.<span id="fig-22"></span> Holding vs zeroing the key part of W_E (schematic)</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/holdzero_schematic.png" class="img-fluid" %}
<div class="caption">
  Schematic. Hold fixes the key part of $W_E$ at its value when the intervention starts. Zero removes it after every step. In both, the rest of $W_E$ and every other weight keep training.
</div>

Figure <a href="#fig-23">23</a> below shows the result for every run.


### Holding or zeroing the embedding's key part during training
<p style="margin-bottom:4px"><b>Table 9.<span id="tab-9"></span> Holding or zeroing the key part: time to grok vs the restart</b></p>

| Condition | Time vs the <span style="color:#6b6b6b">restart</span> (median) |
|---|---|
| Key part held from 0.25 | 1-48% longer (+33%); 1 run never groks |
| Random part held from 0.25 | 1-5% longer (+3%) |
| Key part zeroed from 0.25 | 21% shorter to 35% longer (+4%), mixed |
| Random part zeroed from 0.25 | **7-41% shorter (-28%), faster in 6/6** (not registered in advance) |
| Key part zeroed from 0.8 | **59-221% longer (+111%), slower in 6/6** |

<div class="caption">
  Bold = the same direction in all 6 runs. With 6 runs, no single count here is statistically significant after correcting for the number of tests (see [Limitations and scope](#limitations-and-scope)).
</div>

Zeroing the key part late slows every run, but every run still groks, on other frequencies, and none of the zeroed keys are among their final keys. Before these runs I wrote down that if key-zeroed runs grok on other frequencies, then "these particular frequencies are not necessary; some Fourier circuit is." The first half is what the data show. They do not show that the model could not grok without any Fourier structure (Tables <a href="#tab-9">9</a> and <a href="#tab-10">10</a>).

<p style="margin-bottom:4px"><b>Figure 23.<span id="fig-23"></span> Steps to grok with the key part held or zeroed vs untouched</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/holdzero.png" class="img-fluid" %}
<div class="caption">
  Steps to clean accuracy $\geq 0.95$ for each base run (<span style="color:#6b6b6b">grey</span> lines; 6 fresh runs). Left: start at 0.25 of the grok; right: start at 0.8. Dots: <span style="color:#6b6b6b">grey</span> = <span style="color:#6b6b6b">no edit</span> (<span style="color:#6b6b6b">restart</span>), <span style="color:#e8711c">orange</span> = key part, <span style="color:#1f6fb2">blue</span> = random part (mean of 3 draws); blue triangles: individual random draws; red $\times$: never reached 0.95 within the budget.
</div>


<details markdown="1">
<summary><b>Table 10.<span id="tab-10"></span> How much longer than the <span style="color:#6b6b6b">restart</span></b> (click to open)</summary>

| condition | % longer than the <span style="color:#6b6b6b">restart</span> | never reached 0.95 |
| --- | --- | --- |
| key part held from 0.25 | 1 to 48 (median 33) | 1/6 |
| random part held from 0.25 (shared draw) | 1 to 5 (median 3) | 0/6 |
| key part zeroed from 0.25 | -21 to 35 (median 4) | 0/6 |
| random part zeroed from 0.25 (shared draw) | -41 to -7 (median -28) | 0/6 |
| key part zeroed from 0.8 | 59 to 221 (median 111) | 0/6 |
| random part zeroed from 0.8, draw r0 | -27 to 28 (median -8) | 0/6 |
| random part zeroed from 0.8, draw r1 | -27 to 21 (median -9) | 0/6 |
| random part zeroed from 0.8, draw r2 | -24 to 12 (median -9) | 0/6 |

Fresh seeds 3-5, weight decay 1 and 3 (6 base runs); negative = sooner than the <span style="color:#6b6b6b">restart</span>. "Shared draw" = one <span style="color:#1f6fb2">random subspace</span> used for all six runs.

</details>

### Removing it from the trained model

Without any training, removing the key part from a grokked model destroys it, but so does removing random directions of the same norm. Keeping the direction and only shrinking the norm mostly does not. <!-- DRAFT (Dec 15), Rhea's reading to confirm. --> In the trained model the key part holds 62-76% of $W_E$'s squared norm, so removing that much norm in any direction breaks it, while shrinking $W_E$ without changing its direction mostly does not. What the trained model needs is $W_E$'s direction (its Fourier shape), not its size. This fits the Fourier-structure reading, but this ablation alone cannot tell the key frequencies apart from other large directions.

<p style="margin-bottom:4px"><b>Figure 24.<span id="fig-24"></span> Clean accuracy vs change to W_E in the trained model</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/tbl_removal.png" class="img-fluid" %}
<div class="caption">
  The same numbers as Table <a href="#tab-11">11</a>, one dot per run (and per random draw). Zeroing the key part, random directions of the same norm, or the top SVD directions all break the model. Shrinking $W_E$ without changing its direction, or zeroing a random part of the same dimension, mostly does not.
</div>

<p style="margin-bottom:4px"><b>Table 11.<span id="tab-11"></span> Removing the key part from a trained model, no retraining</b></p>

| Change to W_E in the trained model | Clean accuracy across the 6 base runs |
|---|---|
| Key part zeroed (removes 62-76% of W_E's squared norm) | 0.03 to 0.08 |
| Random directions removing the same norm (3 draws) | 0.02 to 0.06 |
| Top-2K SVD directions | 0.02 to 0.08 |
| Shrunk to the same norm, direction kept | 0.98 to 1.00 in 4 runs; 0.51 and 0.19 in 2 |
| Random part of the same dimension (removes 2-7%) | 0.87 to 1.00 |

<div class="caption">
  Last checkpoint of each fresh base run, no training. The top-2K SVD row is a LASER-style cut of $W_E$ ([Appendix: LASER rank cuts](#laser-rank-cuts)).
</div>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #e8711c;padding-left:14px;margin-left:-17px">

## A method without hindsight, and where it transfers

<div class="caption" style="border-left:3px solid #e8711c;padding:2px 10px;margin:6px 0 14px"><b>tldr:</b> you do not need hindsight to decide when to edit or how many frequencies to keep, at least within modular arithmetic. You do need to know the basis.</div>


The <span style="color:#e8711c">edits</span> above pick when to edit and how many frequencies to keep by hand. The method determines both of these values from the model during training, not after. Calibrated once on seeds 0-2, it can <span style="color:#e8711c">edit</span> either at a fixed multiple of the memorization step, or at the first checkpoint after memorization where $W_E$'s Fourier concentration passes a threshold. It keeps the smallest $K$ whose top frequencies hold at least 15.2% of $W_E$'s non-constant Fourier power.

Pseudocode of the method (the code: the trigger and $K$ in `src/method_plan.py`, which also computes the four constants; the projection itself in `apply_cuts` in `src/train.py`):

```
Input: one training run, evaluated every 100 steps
1. t_mem <- first step with training accuracy >= 0.99
2. When to edit (either trigger):
     time trigger:    saved checkpoint nearest to step m * t_mem   (m = 17.9 at weight decay 1, 10.3 at weight decay 3)
     Fourier trigger: first checkpoint after t_mem where W_E's top-5 Fourier share >= 0.192
3. K <- smallest K whose top-K frequencies hold >= 15.2% of W_E's non-constant Fourier power
4. W_E <- B B^T W_E, with B = [constant, cos and sin of the top-K frequencies]  (the 113 number rows only)
5. Keep training
```
All four values (17.9, 10.3, 0.192, 15.2%) were fixed once on seeds 0-2 and never changed afterwards. Each is a median over those runs, taken at half the grok step. For $m$ it is half the grok step divided by $t_{mem}$ (per weight decay), for 0.192 it is $W_E$'s top-5 Fourier concentration there, and for 15.2% it is the share of $W_E$'s non-constant Fourier power held by its key frequencies there. So both triggers aim at the middle of the plateau by design. The trigger always uses the top-5 share, while $K$, the number of frequencies the edit keeps, is set separately (2-6 in these runs). The time trigger needs one constant per weight decay, and the Fourier trigger uses a single threshold for every setting. The Fourier trigger was the stronger of the two, sooner than the restart in 6 of 6 runs against 5 of 6 for the time trigger. Neither was tested at weight decay 0.3. Figure 25 shows where the method acts on a run.

<p style="margin-bottom:4px"><b>Figure 25.<span id="fig-25"></span> The method on a training run: accuracy vs steps (schematic)</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/method_timeline.png" class="img-fluid" %}
<div class="caption">
  Schematic, not run data: where the method acts on a training run. It waits for memorization ($t_{mem}$), edits $W_E$ at the trigger, and the edited run (<span style="color:#e8711c">orange</span> dotted) groks long before the unedited one (<b style="color:#6b6b6b">grey</b>).
</div>

Fixed on seeds 0-2 and applied unchanged, it passed on fresh seeds 3-5 (all four pre-registered comparisons), at $p = 97$ (3 of 3; 370-480 steps vs 10,510-15,170 with <span style="color:#6b6b6b">no edit</span>), with 2 layers (6 of 6), at widths 256 and 512 (8 of 8 cells), and for composite moduli $n = 111$ and $115$ (12 of 12 cells). The random control in these settings is one shared draw. Per-run draws were not run.


<details markdown="1">
<summary><b>Table 12.<span id="tab-12"></span> Key frequencies at composite moduli</b> (click to open)</summary>

*To explore it:* pick a run in the widget below (Figure <a href="#fig-26">26</a>), then click any frequency to see where it puts the numbers on a circle.

<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 26.<span id="fig-26"></span> Key frequencies vs frequency at composite moduli (explore)</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/composite.html' | relative_url }}" frameborder="0" scrolling="auto" height="560px" width="100%"></iframe>
</div>
<div class="caption">
  The same runs as Table <a href="#tab-12">12</a>. A frequency that shares a factor with $n$ puts several numbers on the same spot of the circle, so on its own it cannot tell them apart.
</div>


| n | run | clean accuracy | K | key frequencies (strongest first) | keys sharing a factor with n | share of all frequencies sharing a factor |
| --- | --- | --- | --- | --- | --- | --- |
| 111 | wd 1, seed 0, n = 111 | 0.999 | 3 | [24, 43, 27] | [24, 27] | 0.345 |
| 111 | wd 1, seed 1, n = 111 | 1.000 | 4 | [8, 6, 33, 26] | [6, 33] | 0.345 |
| 111 | wd 1, seed 2, n = 111 | 0.999 | 4 | [8, 17, 38, 28] | none | 0.345 |
| 115 | wd 1, seed 0, n = 115 | 1.000 | 3 | [30, 52, 13] | [30] | 0.228 |
| 115 | wd 1, seed 1, n = 115 | 1.000 | 3 | [8, 57, 39] | none | 0.228 |
| 115 | wd 1, seed 2, n = 115 | 1.000 | 3 | [39, 18, 51] | none | 0.228 |

Across the six runs, 5 of the 20 key frequencies share a factor with $n$; of all frequencies, 23-35% do.

</details>

<details markdown="1">
<summary><b>Table 13.<span id="tab-13"></span> Does the method still win if the grok must last?</b> (click to open)</summary>

<p style="margin-bottom:4px"><b>Figure 27.<span id="fig-27"></span> Share of runs where the method groks sooner vs setting and comparison</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/tbl_lasting.png" class="img-fluid" %}
<div class="caption">
  Table <a href="#tab-13">13</a> as a grid: every cell is the share of runs where the method grokked sooner. The counts are written in.
</div>


| setting | vs random subspace: groks first | vs random subspace: stays grokked | vs no edit (restart): groks first | vs no edit (restart): stays grokked |
| --- | --- | --- | --- | --- |
| fresh seeds 3-5 | 12/12 | 12/12 | 11/12 | 11/12 |
| p = 97 | 6/6 | 6/6 | 6/6 | 6/6 |
| 2 layers | 12/12 | 12/12 | 12/12 | 11/12 |
| width 256 | 6/6 | 6/6 | 6/6 | 6/6 |
| width 512 | 6/6 | 6/6 | 5/6 | 5/6 |
| n = 111 | 6/6 | 6/6 | 6/6 | 6/6 |
| n = 115 | 6/6 | 6/6 | 6/6 | 6/6 |

Each cell: runs where the method groks sooner / runs compared (base run × trigger). "Groks first" uses the first time clean accuracy reaches 0.95. "Stays grokked" counts the grok only once clean accuracy never drops below 0.95 again in the run. For the <span style="color:#e8711c">edits</span> with hindsight (fresh seeds 3-5), the own-frequency <span style="color:#e8711c">edit</span> takes 0.018-0.246 of the <span style="color:#6b6b6b">restart's</span> time, <span style="color:#1fa89f">other frequencies</span> 0.022-0.303 and a <span style="color:#1f6fb2">random subspace</span> 0.097-0.713.

</details>

It stops here. At 20% training data only the method groks within the budget (3 of 3), but this missed its pre-registered pass mark. At 15% nothing groks, method included. For multiplication, the number-order basis fails and a discrete-log basis passes its bar in 4 of 6 runs <d-cite key="nguyen2026discrete"></d-cite>, which is promising, not fully tested or explored.

My reading: you do not need hindsight to decide when to edit or how many frequencies to keep, at least within modular arithmetic. You do need to know the basis, here the Fourier basis that comes from the task's symmetry ([The Fourier circuit](#the-fourier-circuit-the-model-solution)).

<details>
<summary><b>Does it still work with more layers, a wider model, or a different prime or composite modulus?</b> (interactive) (the same data as Figure <a href="#fig-3">3</a>)</summary>

*To compare settings:* the widget below (Figure <a href="#fig-28">28</a>) has one row per run in a setting the method was not tuned on. Marks further left grok sooner.

<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 28.<span id="fig-28"></span> Steps to grok vs setting: method, random subspace, no edit</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/transfer.html' | relative_url }}" frameborder="0" scrolling="auto" height="560px" width="100%"></iframe>
</div>
<div class="caption">
  Each row is one run in a setting the method was not tuned on, with three marks, for the method ($W_E$ Fourier <span style="color:#e8711c">edit</span> at a pre-set trigger), a <span style="color:#1f6fb2">random subspace</span> of the same size and norm, and <span style="color:#6b6b6b">no edit</span>. Further left = groks sooner. The random control in these settings is one draw shared across runs.
</div>
</details>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #7d3c98;padding-left:14px;margin-left:-17px">

## Which parts of the transformer drive the delay

<!-- DRAFT (Dec 14), Rhea to edit. Non-exhaustive: only the components and measures tested here, in modular arithmetic. -->
<p style="margin-bottom:4px"><b>Table 14.<span id="tab-14"></span> Which parts of the transformer drive the delay, by kind of evidence</b></p>

| Part of the model | Evidence | What I found |
|---|---|---|
| Embedding $W_E$ | <span style="color:#2e8b2a">tested by intervening</span> | Editing it alone ends the <span style="color:#d6336c">plateau</span>. Freezing it from 0.5 of the grok blocks the grok (6 of 6). A fresh network given the trained, unedited $W_E$ groks 4.3-35 times sooner than training from scratch (6 of 6, exploratory). |
| Unembedding $W_U$ | <span style="color:#2e8b2a">tested by intervening</span> | Freezing it from 0.5 of the grok blocks the grok in 4 of 6 runs. |
| Output map $W_L = W_U W_{\text{out}}$ | <span style="color:#2e8b2a">tested by intervening</span> | Weight decay on only $W_U$ and $W_{\text{out}}$ leaves $W_L$ high-rank, and those runs never grok within 40,000 steps. |
| $W_E$, $W_U$, $W_L$ | <span style="color:#555">seen by observation</span> | The Fourier concentration of $W_E$ and of $W_U$ changes fastest right at the grok (6 of 6 each), and the effective rank of $W_L$ in 4 of 6 ([Where is the delay?](#where-is-the-delay)). |
| Attention, $W_{\text{in}}$ | <span style="color:#c0392b">no signal found</span> | Rank cuts never raise accuracy early. |
| Weight size, weight-decay term, gradient norm, biases | <span style="color:#c0392b">no signal found</span> | None lines up with the grok (0 of 6). |
| The rest of the network | <span style="color:#c9a000">open</span> | With the edited $W_E$ and everything else re-initialized, 3 of 6 runs grok about as fast as without re-initializing, and 3 are much slower or stall. |

<div class="caption">"No signal found" is absence of evidence, not proof. Only the parts and measures tested here, in modular arithmetic. These results say where the <em>delay</em> lives, not where the answer is computed. The MLP still does the computation <d-cite key="nanda2023progress"></d-cite>.</div>

*To see single neurons:* open the widget below (Figure <a href="#fig-29">29</a>) and press play to watch two MLP neurons' output over all $113 \times 113$ inputs change through training.

<details>
<summary><b>Show two MLP neurons becoming periodic</b> (interactive; drag to rotate, play or scrub through training)</summary>
<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 29.<span id="fig-29"></span> Two MLP neurons' output over every input vs training step</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/neurons3d.html' | relative_url }}" loading="lazy" frameborder="0" scrolling="auto" height="850px" width="100%"></iframe>
</div>
<div class="caption">
  Each surface is one MLP neuron's output for every problem $a + b$ ($a$ along one side, $b$ along the other), over training. Neurons chosen at the last checkpoint by rules fixed before computing, by largest outgoing-weight norm, and largest mean activation. Each frame is rescaled to its own maximum. One run (weight decay 1, seed 3), post hoc, descriptive.
</div>
</details>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #c0392b;padding-left:14px;margin-left:-17px">

## Important negative results: what the m-g plateau is not

- **Sharpness.** The top Hessian eigenvalue, a common measure of how sharp the loss surface is, does not explain the <span style="color:#e8711c">edit</span> (0 of 6). It tracks the loss level. Sharpness is also a fragile proxy for generalization, since it changes under reparameterizations that leave the function unchanged <d-cite key="dinh2017sharp"></d-cite>. Across each run's checkpoints, the top eigenvalue and the training loss rise and fall together. The Spearman rank correlation is +0.852 to +0.960 in the 6 base runs and +0.964 to +1.000 in the 18 edited, random and <span style="color:#6b6b6b">restart</span> runs (+1 = same order).
- **A struggle between separate basins.** Between a base run's end and its edited run's end, the straight-line loss barrier follows how many key frequencies the two share (15 of 18 lines, a narrow pass) <d-cite key="frankle2020linear"></d-cite>. But a fitted quadratic Bezier curve <d-cite key="garipov2018loss,draxler2018essentially"></d-cite> connects every pair with a barrier of at most 0.002, and clean accuracy stays at or above 0.993 along all 36 curves. Solutions built on different frequencies sit in one connected, generalizing region.
- **Just needing $W_E$ or $W_U$ to move.** Freezing $W_E$ from 0.5 blocks the grok in 6 of 6 runs. Freezing $W_U$ blocks it in 4 of 6. Raising $W_E$'s learning rate tenfold helps little.
- **The rest of the network holding a hidden circuit.** Re-initializing everything except the edited $W_E$ was more than twice as slow in only 3 of 6 runs (the pre-registered test failed), so, by the reading written before the run, a clean embedding alone makes the task fast to learn.

<p style="margin-bottom:4px"><b>Figure 30.<span id="fig-30"></span> Training loss along the path from a base run to its edited continuation</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/bezier51.png" class="img-fluid" %}
<div class="caption">
  Training loss along the straight line (<span style="color:#6b6b6b">grey</span>) and a fitted quadratic Bezier curve (<span style="color:#e8711c">orange</span>) between a base run's end (0) and its edited continuation's end (1). Left: pairs sharing at most 2/3 of their key frequencies; right: more. The two panels have different y-axis scales (symlog).
</div>

<details markdown="1">
<summary><b>Barrier vs shared key frequencies: the pre-registered test</b> (click to open)</summary>

The prediction was that the straight-line loss barrier between a base run and its edited continuation is low when they share key frequencies and high when they do not. It held for 15 of 18 edited lines (pass). Across the edited lines the barrier tracks key-frequency overlap (Spearman $\rho = -0.56$), not the ratio of weight norms ($+0.15$). <span style="color:#6b6b6b">Restart</span> lines, which never leave one trajectory, have barriers of at most 0.126.

</details>



### Predictions that failed, and what they showed

<!-- DRAFT (Dec 14), Rhea to edit. Pre-registered tests whose prediction failed (verdicts from notes/project_status.md). -->
Every test below had its prediction and pass mark written down before it ran, and each one failed. Each still told me something. Table <a href="#tab-15">15</a> lists them.

<p style="margin-bottom:4px"><b>Table 15.<span id="tab-15"></span> Predictions that failed, and what came out</b></p>

| Prediction | What came out |
|---|---|
| The best rank for a cut is $2K$ | <span style="color:#c0392b">✗ Higher than $2K$ in 12 of 12 runs; the extra directions are mostly diffuse</span> |
| A rank cut does what cleanup does | <span style="color:#c0392b">✗ 0 of 12, cutting does not move the non-circuit share halfway to its end value</span> |
| Attention cuts unlock generalization early | <span style="color:#c0392b">✗ No unlock in 12 of 12 runs, for each of $W_Q$, $W_K$, $W_V$, $W_O$</span> |
| An SVD cut of $W_E$ beats a random or a Fourier projection | <span style="color:#c0392b">✗ 0 of 6 against each. During the <span style="color:#d6336c">plateau</span>, the top singular directions are not the circuit</span> |
| Neuron redundancy falls at the grok | <span style="color:#c0392b">✗ **It rises, in 12 of 12 runs** (Figure <a href="#fig-34">34</a> below)</span> |
| The Fourier basis can be found from training data | <span style="color:#c0392b">✗ Neither selector found it, so the basis has to be supplied</span> |
| A circuit is waiting downstream of the embedding | <span style="color:#c9a000">~ 3 of 6, unresolved; but a fresh network given the trained $W_E$ groks 4.3-35 times sooner than from scratch (6 of 6, exploratory)</span> |
| Freezing blocks grokking only for $W_E$ | <span style="color:#c0392b">✗ Freezing $W_U$ blocks it too (only 2 of 6 still grok)</span> |
| Repeating the $W_E$ <span style="color:#e8711c">edit</span> helps further | <span style="color:#c0392b">✗ 2 of 6; repeating the $W_U$ cut helps in 6 of 6</span> |
| Flatness explains the <span style="color:#e8711c">edit</span> | <span style="color:#c0392b">✗ 0 of 6, the top Hessian eigenvalue tracks the loss level</span> |
| The method works at 20% and 15% training data | <span style="color:#c9a000">~ Missed its pass mark at 20%, though only the method grokked (3 of 3); nothing grokked at 15%</span> |

<div class="caption">Red ✗: the prediction failed; yellow ~: mixed or unresolved.</div>


**Figures for the failed predictions** (Figures <a href="#fig-31">31</a>-<a href="#fig-33">33</a>; click to open):

<details>
<summary><b>Best rank vs $2K$, and what the extra directions hold</b></summary>
<p style="margin-bottom:4px"><b>Figure 31.<span id="fig-31"></span> Best cut rank vs 2K, and what the extra directions hold</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/summary_fig5_q2_rank.png" class="img-fluid" %}
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/svdirs54.png" class="img-fluid" %}
<div class="caption">
  Top: the rank picked on validation data against $2K$, per run (above $2K$ in 12 of 12). Bottom: Fourier content of each singular direction of $W_U$ and $W_L$. Directions beyond $2K$ hold little key-frequency energy.
</div>
</details>

<details>
<summary><b>A rank cut vs cleanup</b></summary>
<p>This is the same figure as <a href="#fig-38">Figure 38</a> in the appendix.</p>
</details>

<details>
<summary><b>Top singular directions vs the circuit, over training</b></summary>
<p style="margin-bottom:4px"><b>Figure 32.<span id="fig-32"></span> Overlap of the top singular directions with the circuit vs training step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/laser_timing.png" class="img-fluid" %}
<div class="caption">
  Overlap of the top singular subspace of $W_E$ and $W_U$ with the circuit's subspace vs training time. During the <span style="color:#d6336c">plateau</span> the top singular directions are not the circuit.
</div>
</details>

<details>
<summary><b>Sharpness vs the <span style="color:#e8711c">edit</span></b></summary>
<p style="margin-bottom:4px"><b>Figure 33.<span id="fig-33"></span> Sharpness (top Hessian eigenvalue) vs training step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/sharpness.png" class="img-fluid" %}
<div class="caption">
  Top Hessian eigenvalue after the <span style="color:#e8711c">edit</span> and along training. It tracks the loss level, not the speedup.
</div>
</details>

Neuron redundancy is in <a href="#fig-34">Figure 34</a> below. It is one of the 3 counts that survive the Holm correction. The other failed predictions (attention cuts, finding the basis from data, a circuit waiting downstream, freezing, repeated <span style="color:#e8711c">edits</span>, 20% and 15% data) have tables in the notes but no figure.

<p style="margin-bottom:4px"><b>Figure 34.<span id="fig-34"></span> Neuron redundancy vs training step, relative to the grok</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/barlow_r.png" class="img-fluid" %}
<div class="caption">
  Neuron redundancy R (mean squared correlation between MLP neurons over all inputs) vs training step / clean grok step, for the 6 explore and 6 held-out base runs. It jumps up at the grok in all 12. Neurons doing more of the same thing is consistent with, but not a test of, a small subnetwork carrying the solution, as in lottery tickets <d-cite key="frankle2019lottery"></d-cite> and the grokking tickets of Minegishi et al. <d-cite key="minegishi2023bridging"></d-cite>. Testing it would mean pruning neurons at the grok and checking accuracy.
</div>

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Discussion

<!-- DRAFT (Dec 15): Rhea's notes and questions from the edit pass, with the literature each touches. The readings are Rhea's to make. -->
- **Timing an intervention to test a stage.** Developmental interpretability mostly detects training stages by observing them <d-cite key="hoogland2024stagewise"></d-cite>. Here the <span style="color:#e8711c">edit</span> was made at three points in the <span style="color:#d6336c">plateau</span>, and the time after it stayed at 130-610 steps wherever it was made, while the restart's time shrank (<a href="#fig-19">Figure 19</a>). My reading is that, for this mechanism, the <span style="color:#d6336c">plateau</span> is not a series of stages the model must pass through in order.
- **Search, or slow growth?** One reading is that the <span style="color:#d6336c">m-g plateau</span> is a search over structures until the model lands on Fourier <d-cite key="jeong2026subspace"></d-cite>. The plateau-story curves show $W_E$'s Fourier concentration rising slowly and steadily rather than jumping between structures, so "slow growth toward Fourier" fits the curves at least as well. Telling the two apart needs an experiment.
- **Progress measures beyond accuracy.** Clean accuracy stays near 0 for most of the <span style="color:#d6336c">plateau</span> while $W_E$'s Fourier concentration and the circuit share climb. Nanda et al.'s restricted and excluded losses "improve continuously prior to when grokking occurs" <d-cite key="nanda2023progress"></d-cite>, and Barak et al. find SGD making "continual progress that is invisible to loss and error metrics" <d-cite key="barak2022hidden"></d-cite>. A rule-specific accuracy, one that scores how well the model follows the rule rather than whether it gets each answer right, could be such a measure.
- **What knowing the structure means.** Here it means knowing the task's symmetry group, which fixes the basis. Whether models in general converge on shared representations of a task is the Platonic representation hypothesis <d-cite key="huh2024platonic"></d-cite>; the transfer of factual recall between language models by a single rotation is one piece of evidence for it <d-cite key="cheng2026platoskey"></d-cite>.
- **Several generalizing solutions.** Other frequencies work almost as well as the model's own, and runs whose key frequencies were zeroed grok on others, so the task has many generalizing solutions, connected by low-loss paths (here a curved path stays low-loss between every base run and edited run tested, <a href="#fig-30">Figure 30</a>), as found for other networks <d-cite key="garipov2018loss,draxler2018essentially"></d-cite>.

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Related work

<!-- DRAFT (Dec 14), from notes/novelty_check_dec14.md; spot-check the quote against the PDF. -->Liu et al. <d-cite key="liu2022towards"></d-cite> argue that "generalization originates from structured representations" of the input embeddings, which form only in a "Goldilocks zone" of hyperparameters. The <span style="color:#e8711c">edit</span> here acts on that embedding directly. Omnigrok <d-cite key="liu2023omnigrok"></d-cite> ties grokking to weight norm. My norm controls (shrink, rescale) separate the <span style="color:#e8711c">edit</span>'s effect from norm. Hampton et al. <d-cite key="hampton2026dissecting"></d-cite> put Fourier structure in at initialization. Here the <span style="color:#e8711c">edit</span> is made mid-training, and total time from step 0 was not compared. Jeong, Kim and Hwang <d-cite key="jeong2026subspace"></d-cite> compute the target subspace before training from the group's multiplication table, a known answer. Training inside it cuts the median grok time on $S_5$ (all 120 orderings of 5 objects; [see the box above](#the-fourier-circuit-the-model-solution)) from 64,050 to 150 steps, a <span style="color:#1f6fb2">random subspace</span> of the same size never fits the training set, and rotating toward the target partway through still helps (2.2 times faster at step 5,000, 1.4 times at step 30,000). The <span style="color:#e8711c">edit</span> here needs no known answer. It uses the model's own top frequencies, mid-plateau. Howe <d-cite key="howe2026structure"></d-cite> finds that wrong structure gives no speedup in their setting. Here other *frequencies* do. Mehendale and Chopra <d-cite key="mehendale2026subspace"></d-cite> find that starting at low rank does not speed grokking and that capping the embedding's rank stops 15 of 20 runs. They call rank compression "a signature of grokking rather than its cause." Minegishi et al. <d-cite key="minegishi2023bridging"></d-cite> find that grokked tickets reduce delayed generalization "not due solely to reduced weight norms". My shrink control never beats the <span style="color:#6b6b6b">restart</span> (0 of 6). Millière and Buckner <d-cite key="milliere2026interventionist"></d-cite> argue that probing alone cannot show causal use and that interventions are needed to reveal causal structure. The <span style="color:#e8711c">edit</span>, hold/zero and the trained-model ablations are interventions, while the open search and the path views are correlational.

<!-- DRAFT (Dec 14), Rhea to edit: the parallel is a reading, not a result. -->
Cheng et al. <d-cite key="cheng2026platoskey"></d-cite> move factual-recall hidden states from one LLM to another with a single rotation fit in closed form, and keeping only the top 256 principal components per model retains a median 74% of the accuracy. In a much smaller setting, the <span style="color:#e8711c">edit</span> here points the same way. What it needs is the right kind of subspace (a few Fourier frequencies of $W_E$), not the model's exact directions, since <span style="color:#1fa89f">other frequencies</span> work almost as well as its own.

<!-- DRAFT (Dec 14), Rhea to edit: novelty framing from notes/novelty_check_dec14.md. "To our knowledge" because the newest arXiv listings (Nov 27-Dec 14) could not be searched day by day. -->
**What is new here, to my knowledge.** Earlier Fourier-subspace interventions fix an oracle subspace or randomize frequencies at initialization <d-cite key="jeong2026subspace,hampton2026dissecting"></d-cite>, or impose structure through an auxiliary loss <d-cite key="howe2026structure"></d-cite>. Here the embedding is projected mid-plateau onto the model's own frequencies, with <span style="color:#1fa89f">other-frequency</span> and random-subspace controls. Earlier SVD truncations of grokking models cut trained weights for evaluation only <d-cite key="xu2026holographic,mehendale2026subspace"></d-cite>. Here the cut is made during the <span style="color:#d6336c">plateau</span> and training continues, and the top singular directions do worse than a norm-matched random projection. Earlier work removes weight decay everywhere <d-cite key="nanda2023progress"></d-cite> or applies a spectral penalty inside transformer blocks only <d-cite key="li2026lowrank"></d-cite>. Here decay on only the output side, or on everything but the output side, prevents grokking.

**What others have seen in aggregate.** Weight decay is known to set distinct grokking regimes and timescales <d-cite key="verma2026regimes,xu2026multitask"></d-cite>. The per-matrix contrast here (a transition confined to Fourier structure at weight decay 0.3, network-wide at 3) adds where the change happens. Downstream weights leading and the embedding refining later has been reported for MLPs with a different measure <d-cite key="alquboj2025mechanistic"></d-cite>. Similarity between attention heads has been tracked as a grokking diagnostic <d-cite key="verma2026regimes"></d-cite>. I found no paper that measures correlation between MLP neurons over training, which rises at the grok here.

<!-- SOURCE CHECK, Dec 14 (pages fetched; details in notes/novelty_check_dec14.md, "Source check" section):
  CONFIRMED
  - Liu et al.: both quotes are verbatim in the abstract ("We find that generalization originates from structured representations ..."; "representation learning to occur only in a "Goldilocks zone""). Fig. 1 caption: "generalization coincides with the emergence of structure in the embeddings."
  - Verma 2605.20441: title and sole author confirmed (submitted May 19 2026). Attention-head diagnostics only; no per-matrix analysis by weight decay. NOTE its weight decays are 0.003-0.07 (plus 0.1-2.0 and 10), a different range from 0.3 and 3 here. The "heads get more similar at the grok" direction was only seen on a secondary page, so the sentence above just says it tracks head similarity.
  - Xu 2602.18523: title and sole author confirmed (PDF dated Feb 19 2026). Says weight decay reveals "distinct dynamical regimes"; lambda >= 0.5 fast, <= 0.3 slow. No per-matrix breakdown by weight decay. SVD truncation is of the final weight CHANGE only; no truncate-then-train.
  - Li 2606.04405: title and sole author confirmed; page says "Preliminary Draft". Regularizer "applied only to attention and MLP weight matrices within transformer blocks"; no layer-subset ablation.
  - Verma and Xu were read verbatim for about the first 40k characters; later sections came from a tool summary.
  CHANGED
  - Sivasankar 2606.12966: the current version is v3, with the title already in the .bib. v3 "withdraws the causal and predictive claims of v1" and says synchronisation is only weakly related to grokking time. The "neurons converge on a shared frequency 1,722 steps before the grok" result is from v2. So it was REMOVED from the sentence above. Do not cite v2's numbers.
  STILL OPEN
  - Nanda et al. App. D.1 is internally inconsistent: the text says "larger amounts of weight decay lead to faster grokking", but its numbers read 3k epochs at 0.3, 5-10k at 1.0, 20k at 3.0. Our runs agree with the TEXT (weight decay 3 groks at 3,805-9,596 steps, 0.3 at 62,455-71,192), as does Xu. Do not quote Nanda's per-weight-decay numbers; look at their Figure 27 if needed.
  - Neuron correlation rising at the grok (12 of 12): consider a shuffled-neuron baseline before leaning on it.
  - "Re-fits, then generalizes": no direct precedent, modest; give the lag next to the <span style="color:#d6336c">plateau</span> length.
-->

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Limitations and scope

- One task family (modular arithmetic), 1-2 layers, widths 128-512, weight decay 1 and 3 for the <span style="color:#e8711c">edits</span>. A test on Pythia-160m hit a floor and says nothing yet about language models (Table <a href="#tab-16">16</a>, Figure <a href="#fig-35">35</a>).
  <details markdown="1">
  <summary><b>Table 16.<span id="tab-16"></span> The <span style="color:#e8711c">edit</span> in Pythia-160m</b> (click to open)</summary>

  <p style="margin-bottom:4px"><b>Figure 35.<span id="fig-35"></span> Accuracy and periodic structure vs Pythia-160m training step, with and without the edit</b></p>
  {% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/pythia_edit.png" class="img-fluid" %}
  <div class="caption">
    Left: accuracy on two-shot $a + b$ prompts vs Pythia-160m training step, with no edit (<span style="color:#333333">black</span>), the Fourier edit (<span style="color:#e8711c">orange</span>), a random subspace (<span style="color:#1f6fb2">blue</span>, mean of 3 draws) and an SVD cut (grey dashed) of the number-token embeddings. Right: the share of the number embeddings' energy at periods 2, 5 and 10 vs training step (dotted: a random subspace). Accuracy stays below 4% throughout.
  </div>

  
  | Pythia checkpoint (step) | periodic share of number embeddings (random level) | accuracy: <span style="color:#6b6b6b">no edit</span> | Fourier <span style="color:#e8711c">edit</span> | random | SVD | top token over whole vocabulary: <span style="color:#6b6b6b">no edit</span> | Fourier <span style="color:#e8711c">edit</span> |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1000 | 0.061 (0.051) | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
  | 4000 | 0.115 (0.051) | 0.010 | 0.015 | 0.005 | 0.008 | 0.001 | 0.000 |
  | 8000 | 0.131 (0.051) | 0.021 | 0.010 | 0.005 | 0.010 | 0.021 | 0.001 |
  | 16000 | 0.132 (0.051) | 0.031 | 0.012 | 0.006 | 0.014 | 0.018 | 0.000 |
  | 33000 | 0.128 (0.051) | 0.030 | 0.018 | 0.006 | 0.011 | 0.018 | 0.018 |
  | 66000 | 0.124 (0.051) | 0.026 | 0.012 | 0.005 | 0.013 | 0.022 | 0.012 |
  | 100000 | 0.121 (0.051) | 0.027 | 0.013 | 0.005 | 0.015 | 0.011 | 0.013 |
  | 143000 | 0.121 (0.051) | 0.028 | 0.011 | 0.008 | 0.012 | 0.015 | 0.011 |
  
  Accuracy on all 2,500 two-shot prompts $a + b$ with $a, b \in \{0, \dots, 49\}$, scored over the 99 answer tokens (or, last two columns, the whole vocabulary); random = mean of 3 draws. Descriptive, no prediction made. Below 4% everywhere, so it cannot show an effect.
  
  </details>

- The basis has to be supplied. Selectors that tried to find it from data failed.
- The embedding here is untied from the unembedding and learned from scratch on atomic number tokens. With tied embeddings ($W_E = W_U^\top$) or pretrained ones, where the delay sits could differ. That was not tested.
- Many tests reuse the same 6 base runs, and "at least 4 of 6" passes 34% of the time by chance under a coin-flip null, so general claims rest on the fresh-seed tests. 3 of 41 cited counts survive a Holm-corrected sign test.<d-footnote>Holm's method sorts the 41 p-values and compares the $i$-th smallest with $0.05 / (41 - i + 1)$, stopping at the first that fails. It keeps the chance of even one false positive across all 41 tests below 0.05.</d-footnote> (Table <a href="#tab-17">17</a>, Figure <a href="#fig-36">36</a>)
  <details markdown="1">
  <summary><b>Table 17.<span id="tab-17"></span> Sign tests for every count cited</b> (click to open)</summary>

  <p style="margin-bottom:4px"><b>Figure 36.<span id="fig-36"></span> Sign-test p-value vs claim, before and after Holm correction</b></p>
  {% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/tbl_signtests.png" class="img-fluid" %}
  <div class="caption">
    Each row is one count cited in the post. <span style="color:#6b6b6b">Grey</span>: the sign test's $p$ alone; colored: after Holm correction across all 41 (<span style="color:#2e8b2a">green</span> = survives, <span style="color:#c0392b">red</span> = does not). Dashed line: 0.05.
  </div>

  
  One-sided sign test, $p = P(X \geq k)$ with $X \sim \text{Binomial}(n, 1/2)$, Holm-adjusted across all 41. The smallest possible $p$ is 1/8 for 3 runs and 1/64 for 6, so no single 6-run test can survive the correction. Bold rows survive it.
  
  | claim | runs | p | Holm-adjusted p |
  | --- | --- | --- | --- |
  | cut-then-train sooner than <span style="color:#6b6b6b">restart</span>  | 5/6 | 0.1094 | 1.0000 |
  | W_E Fourier sooner than norm-matched random at 0.5 | 6/6 | 0.0156 | 0.5781 |
  | SVD cut of W_E slower than random | 6/6 | 0.0156 | 0.5781 |
  | SVD cut of W_E slower than Fourier | 6/6 | 0.0156 | 0.5781 |
  | the method sooner than <span style="color:#6b6b6b">restart</span>, time trigger | 5/6 | 0.1094 | 1.0000 |
  | the method sooner than random, time trigger | 6/6 | 0.0156 | 0.5781 |
  | the method sooner than <span style="color:#6b6b6b">restart</span>, Fourier trigger | 6/6 | 0.0156 | 0.5781 |
  | the method sooner than random, Fourier trigger | 6/6 | 0.0156 | 0.5781 |
  | p = 97: the method sooner than <span style="color:#6b6b6b">restart</span>, time trigger | 3/3 | 0.1250 | 1.0000 |
  | p = 97: the method sooner than random, time trigger | 3/3 | 0.1250 | 1.0000 |
  | p = 97: the method sooner than <span style="color:#6b6b6b">restart</span>, Fourier trigger | 3/3 | 0.1250 | 1.0000 |
  | p = 97: the method sooner than random, Fourier trigger | 3/3 | 0.1250 | 1.0000 |
  | repeated W_U cut sooner than single cut | 6/6 | 0.0156 | 0.5781 |
  | repeated W_E <span style="color:#e8711c">edit</span> sooner than single <span style="color:#e8711c">edit</span> | 2/6 | 0.8906 | 1.0000 |
  | **neuron redundancy rises (not falls) at the grok** | **12/12** | **0.0002** | **0.0100** |
  | 2 layers: the method sooner than <span style="color:#6b6b6b">restart</span>, time trigger | 6/6 | 0.0156 | 0.5781 |
  | 2 layers: the method sooner than random, time trigger | 6/6 | 0.0156 | 0.5781 |
  | 2 layers: the method sooner than <span style="color:#6b6b6b">restart</span>, Fourier trigger | 6/6 | 0.0156 | 0.5781 |
  | 2 layers: the method sooner than random, Fourier trigger | 6/6 | 0.0156 | 0.5781 |
  | multiplication, index basis: the method sooner than <span style="color:#6b6b6b">restart</span> | 6/6 | 0.0156 | 0.5781 |
  | multiplication, index basis: the method sooner than random | 2/6 | 0.8906 | 1.0000 |
  | multiplication: log-Fourier sooner than its random control | 4/6 | 0.3438 | 1.0000 |
  | multiplication: log-Fourier sooner than index-Fourier | 4/6 | 0.3438 | 1.0000 |
  | W_E learning rate x10 sooner than <span style="color:#6b6b6b">restart</span> | 4/6 | 0.3438 | 1.0000 |
  | W_E frozen later than <span style="color:#6b6b6b">restart</span> | 6/6 | 0.0156 | 0.5781 |
  | Fourier sooner than full-rank shrink to the same norm | 6/6 | 0.0156 | 0.5781 |
  | straight-line barrier follows key overlap (edited lines) | 15/18 | 0.0038 | 0.1432 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier slower than own, start 0.25 | 6/6 | 0.0156 | 0.5781 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier slower than own, start 0.5 | 6/6 | 0.0156 | 0.5781 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier slower than own, start 0.8 | 5/6 | 0.1094 | 1.0000 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier sooner than <span style="color:#6b6b6b">restart</span>, start 0.25 | 6/6 | 0.0156 | 0.5781 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier sooner than <span style="color:#6b6b6b">restart</span>, start 0.5 | 6/6 | 0.0156 | 0.5781 |
  | <span style="color:#1fa89f">other-frequency</span> Fourier sooner than <span style="color:#6b6b6b">restart</span>, start 0.8 | 6/6 | 0.0156 | 0.5781 |
  | per-base random slower than <span style="color:#1fa89f">other-frequency</span> Fourier, start 0.25 | 6/6 | 0.0156 | 0.5781 |
  | per-base random slower than <span style="color:#1fa89f">other-frequency</span> Fourier, start 0.5 | 6/6 | 0.0156 | 0.5781 |
  | per-base random slower than <span style="color:#1fa89f">other-frequency</span> Fourier, start 0.8 | 4/6 | 0.3438 | 1.0000 |
  | per-base random sooner than <span style="color:#6b6b6b">restart</span>, start 0.25 | 6/6 | 0.0156 | 0.5781 |
  | per-base random sooner than <span style="color:#6b6b6b">restart</span>, start 0.5 | 6/6 | 0.0156 | 0.5781 |
  | per-base random sooner than <span style="color:#6b6b6b">restart</span>, start 0.8 | 6/6 | 0.0156 | 0.5781 |
  | **composite moduli: the method sooner than random** | **12/12** | **0.0002** | **0.0100** |
  | **composite moduli: the method sooner than <span style="color:#6b6b6b">restart</span>** | **12/12** | **0.0002** | **0.0100** |
  
  </details>

- Runs are not bit-reproducible. Replays moved $T$ by 0, 50, 20 and 210 steps, and from-scratch grok steps move by up to about 27% between batches, so every comparison is within a batch.<d-footnote>GPU training is not bit-for-bit deterministic by default, because the order of floating-point additions can change between runs, so a replayed run can drift.</d-footnote>
- The random control in the transfer settings is one shared draw. I flagged single random draws as a limit early in the project, since one draw may not be enough, but per-run draws were not run here. The path views are one run and post hoc. "Key frequencies" use hindsight wherever they appear ([Appendix: Early signals that need no hindsight](#early-signals-that-need-no-hindsight)).

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Future work and open questions

- Which other tasks does a Fourier-like structure speed up? Subtraction; division (discrete-log basis, as for multiplication); $a^2 + b^2$ and $a^2 + ab + b^2 \bmod p$, where it is not obvious which basis wins; non-commutative groups ($S_5$, where the right basis is group representations); sparse parity, whose basis is Walsh-Hadamard (Fourier over bits). Each is a test of a guess about a problem's structure.
- Does a mid-training <span style="color:#e8711c">edit</span> save total time compared with Fourier structure at initialization <d-cite key="hampton2026dissecting"></d-cite>?
- Is the rest of the network already half-built at memorization, or does a clean embedding just give it a better training signal? Re-initializing everything except the edited $W_E$ stayed fast in only 3 of 6 runs, so this is open. Pairing the downstream layers saved at memorization with a clean $W_E$ and measuring Nanda et al.'s restricted loss <d-cite key="nanda2023progress"></d-cite> would separate the two.
- Can structure stand in for data? At 20% data only the edited runs grokked.
- A basis-free selector, and a language model that can do the task.
- Could the <span style="color:#e8711c">edit</span> be turned into discovery, finding an unknown task's structure or algorithm, not supplying a known one? And why train a model on a rule we already know? (from the talk)
- How many frequencies to keep? Sweep $K$ for the addition <span style="color:#e8711c">edit</span> at a fixed <span style="color:#e8711c">edit</span> time. For addition, $K$ came from the method's rule (2-6) except for one check at 0.5 of the grok, where keeping only $K = 1$ or $K = 2$ frequencies still ended the plateau but more slowly ([Figure <a href="#fig-17">17</a>](#the-edit-and-its-controls)). A full sweep was not run. One exploratory check on multiplication found forcing a different $K$ can change $T$ a lot (8,710 to 380 steps in one run, 430 to 1,160 in another).
- Could the <span style="color:#e8711c">edit</span> validate a training-time signal? In a separate project I measure, during training, how far the network is from computing the group rule exactly. In transformers on addition mod 59 that measure moved before test accuracy did in 4 of 5 runs, but not in MLPs (0 of 5; exploratory). An <span style="color:#e8711c">edit</span> that ends the <span style="color:#d6336c">plateau</span> should move a signal like that right away if it tracks the mechanism, and not if it only tracks time.


### Why it might matter: compute, data, and what we give models

<!-- DRAFT (Dec 14), Rhea to edit. Ideas, not results; everything here is shown only in modular arithmetic. -->
In this toy setting, knowing the shape of the solution removes most of the wait between memorizing and generalizing. Whether known structure can cut training cost in larger models is open. It needs the structure to be known, and a test on Pythia-160m was inconclusive. Ideas to test:

- **Start from the structure.** Initialize or edit embeddings with structure we already know (periodic numbers, group representations, Walsh-Hadamard for parity) instead of having the model discover it, and compare total compute from step 0 with Fourier initialization <d-cite key="hampton2026dissecting"></d-cite>.
- **<span style="color:#e8711c">Edit</span> on a schedule.** Use a cheap signal, such as $W_E$'s Fourier concentration, to decide when to edit during training, as the method does here.
- **Structure in place of data.** At 20% training data only the edited runs grokked (3 of 3, short of the pre-registered pass mark), and at 15% none did. How much data can known structure replace?
- **Reuse embeddings.** Carry a structured $W_E$ from one model or task to another. Re-initializing everything except the edited $W_E$ is a first, seed-dependent test.
- **Find the structure instead of supplying it.** Basis-free selectors failed here. Another route is to read structure out of pretrained models' number embeddings.
- **Watch a few matrices.** The search for where the delay lives pointed at $W_E$ and $W_U$. If that holds more widely, monitoring a few matrices may be enough to know when a model is close to generalizing.
- **Measure it.** Report compute to generalize (steps and FLOPs from step 0) for <span style="color:#e8711c">edit</span>, initialization and <span style="color:#6b6b6b">no edit</span>, and test in a language model that does the task above the floor.


<!-- FUTURE WORK NOTES (Dec 7; Rhea's list, pasted as she gave it; working notes, not post text).
Before publishing: the review version is anonymous, so the Honors ML project can be mentioned only without
identifying it, or left out until camera-ready; any mention needs the disclosure line used in both READMEs.
Candidate citations (verified Dec 7): hoogland2024stagewise (developmental interpretability, LLC stages),
hu2025unlearning (relearning brings back unlearned knowledge).

* Timing an intervention to test a stage. Dev interp mostly detects stages by observation. Your SDL edits at 0.25, 0.5 and 0.8 of the <span style="color:#d6336c">plateau</span> ask whether the time of an intervention changes its effect. Your data: T after the edit stays at 130–610 steps whenever you edit, while the restart's T shrinks steadily (rule 32's secondary result, 6 of 6). Whether that means the <span style="color:#d6336c">plateau</span> isn't a series of required stages for this mechanism is your interpretation.
* Validating a signal by intervening. Honors has a signal (the defect leads in transformers). SDL has interventions. The dev-interp move is: does an intervention that ends the <span style="color:#d6336c">plateau</span> also move the signal right away? That would test whether the signal tracks the mechanism or just correlates with time. It's a future-work idea, not something to run now.
* Structure coming back. SDL rule 47b (about half the frequencies return after the 0.8 edit) and the Honors un-grokking runs both show that removed structure can return. That's a dev-interp point about how stable stages are, and it links to the unlearning literature from before.
* Signals that need no hindsight. SDL has a section on early signals that don't need hindsight, and the Honors defect is computed online from outputs only. Detecting a stage without hindsight is an open problem dev interp cares about.
-->

</div>

<div markdown="1" class="secbar" style="border-left:4px solid #9e9e9e;padding-left:14px;margin-left:-17px">

## Conclusion
I have learned something about what the <span style="color:#d6336c">m-g plateau</span> is and how to shorten it, and what it is not. It is not something a rank cut can do. The rank of $W_L$ does fall at the grok, but cutting rank does not do the cleanup, and the embedding's structure is the better handle. 

Rank cuts do not do grokking's cleanup ([Appendix](#laser-rank-cuts)), and the speedup they give training is generic. A <span style="color:#1f6fb2">random subspace</span> of the same rank gives it too. My reading is that the embedding is the main bottleneck and the easiest handle on it, but not the only part involved. Freezing $W_U$ also blocks the grok in 4 of 6 runs (Table <a href="#tab-14">14</a>). The embedding's Fourier structure changes fastest right at the grok, and cutting $W_E$ down to its own strongest Fourier frequencies mid-plateau saves most of the remaining training time, with other frequencies nearly as good and a random subspace well behind (Table 6). Zeroing the key frequencies late slows grokking, but the network builds others. 

So if you want to cut something to get to generalization sooner, do not cut the output matrices' rank. Cut the embedding down to its strongest few frequencies. That method needs no hindsight and transfers to new seeds, a different prime, two layers and wider models. The catch is that you need to know the right basis, and this is shown only in small modular-arithmetic transformers. You need to know what shape the answer takes, not where in the network it is computed.

<!-- DRAFT (Dec 15), Rhea to edit. --> For other models, the same method would need a measure of the task's structure that can be tracked during training, and a projection onto it. That is untested beyond modular arithmetic. For interpretability, the lesson is that a known circuit can be used as a handle to intervene on training, not only to explain a finished model.

</div>

## AI-use statement

I made every experimental decision, rule, prediction and pass mark, and wrote the prose, findings, and analysis. An AI assistant (Claude) wrote and ran code, set up runs, checked numbers against saved outputs, drafted rules and code that I then approved, and aided me with figure layouts. I also used AI to explore and test many different visualization techniques. A draft write-up of this experiment was reviewed by Google's Gemini, which wrote a peer-review-style report. I checked its points against the results and kept only the ones that held up. I also prompted Claude for literature reviews and deep research searches. I reviewed and approved each step. No number or figure appears without a saved script that produced it, which is included in the GitHub repository (<a href="https://github.com/rheasrepos/project-grokking-scaling">github.com/rheasrepos/project-grokking-scaling</a>). The work was also checked by an independent review pass (a separate Claude agent with no chat history and a read-only copy of the notes and code, Nov 27; every correction it found was re-checked and logged).

## Acknowledgments

Thank you to Dr. Pratyusha Sharma and Jiahan Li.
Visualization ideas were inspired by Welch Labs, whose video explains the circuit found by Nanda et al. <d-cite key="welchlabs2025complex"></d-cite>, and by 3Blue1Brown, and the figure layouts (a numbered stepper, one dot per run with medians and control baselines) by the Hazy Research post "Plato's Key" <d-cite key="cheng2026platoskey"></d-cite>.


<div markdown="1" class="secbar" style="border-left:4px solid #cfcfcf;padding-left:14px;margin-left:-17px">

## Appendix

### LASER rank cuts

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_cut.png" class="img-fluid" %}
</div>
<div class="caption">This section of the experiment changes $W_U$, $W_{\text{out}}$ or $W_L$, cut to rank $k$.</div>

*Related in the main text: [Why might low rank matter for grokking?](#why-might-low-rank-matter-for-grokking), [The edit and its controls](#the-edit-and-its-controls), [Removing it from the trained model](#removing-it-from-the-trained-model).*

This is where the project started. LASER <d-cite key="sharma2024truth"></d-cite> replaces one weight matrix with its top-$k$ singular directions after training, with no retraining:

$$
W^{(k)} = \sum_{i=1}^{k} s_i \, u_i v_i^\top .
$$

Weight decay on the two factors of $W_L = W_U W_{\text{out}}$ acts like a nuclear-norm penalty on their product <d-cite key="srebro2004maximum"></d-cite>, so cleanup might be a gradual rank reduction, and a LASER cut the one-shot version. The circuit predicts rank $2K$ (a cos and a sin direction per key frequency, $2K = 6$-$8$). I cut $W_U$, $W_{\text{out}}$ and $W_L$ at every checkpoint of 12 base runs.

#### Does a rank cut unlock generalization early?

No. Through the <span style="color:#d6336c">plateau</span>, cut and uncut models are both near zero on clean pairs. Validation-selected cuts of $W_U$ and $W_{\text{out}}$ add at least 5 points of clean accuracy before the grok in 12 of 12 runs, but only late (0.04-0.42 of the grok step before it), and no cut reaches 0.95 more than one checkpoint early. Attention cuts never do. Cuts of the embedding $W_E$ reach the mark in only 4 of 12 runs, and cuts of $W_{\text{in}}$ in none. Across weight decay, the $W_U$ cut first helps at a similar fraction of each run's grok (0.09-0.16 of the grok step before it at weight decay 0.3, 0.10-0.25 at 1, 0.08-0.42 at 3), so its timing moves with the grok, which comes tens of thousands of steps later at weight decay 0.3. The rank picked on validation data is never below $2K$ and is above it in 12 of 12 runs. Directions beyond $2K$ carry almost no key-frequency energy and are mostly diffuse.

*To try cuts yourself:* move the two sliders in the widget below (Figure <a href="#fig-37">37</a>) to pick a checkpoint and a rank $k$, and see the accuracy when one matrix is cut to rank $k$ without retraining.

<div class="l-page">
  <p style="margin-bottom:4px"><b>Figure 37.<span id="fig-37"></span> Accuracy after a rank-k cut vs training step</b></p>
  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/rankcut.html' | relative_url }}" frameborder="0" scrolling="auto" height="620px" width="100%"></iframe>
</div>
<div class="caption">
  Each cell replaces one weight matrix by its best rank-$k$ approximation (SVD) at that checkpoint, with no retraining, and scores the model. Left slider: checkpoint; right slider: $k$; $k^*$ marks $2K$.
</div>

#### What does a rank cut remove?

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_cut_measure.png" class="img-fluid" %}
</div>
<div class="caption">Which part of the model this section changes and measures.</div>

The MLP's logits split exactly into a circuit part and the rest, $L = L_{\text{key}} + L_{\text{rest}}$, and the rest share is

$$
s = \frac{\lVert L_{\text{rest}} \rVert^2}{\lVert L_{\text{key}} \rVert^2 + \lVert L_{\text{rest}} \rVert^2}.
$$

Cutting to rank $2K$ at 0.8 of the grok moves $s$ halfway to its end-of-training value in 0 of 12 runs, and in some runs raises it. On its own, the cut does not do the cleanup. At 0.5 of the grok the rank-$2K$ cut also drops *training* accuracy from 1.000 to a median 0.12 ($W_U$), 0.25 ($W_{\text{out}}$) and 0.30 ($W_L$) (Figure <a href="#fig-38">38</a>).

<p style="margin-bottom:4px"><b>Figure 38.<span id="fig-38"></span> Non-circuit share: before a rank-2K cut, right after it, and at the end of training</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/checkin_rule15.png" class="img-fluid" %}
<div class="caption">
  Rest share per base run at 0.8 of the grok step: uncut (black circle), right after the rank-$2K$ cut (green square), end of training (black triangle); grey dash = halfway mark. The cut reaches the halfway mark in 0 of 12 runs.
</div>

#### Does a rank cut speed up the training that follows?

<div style="max-width:620px;margin:0 auto">
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/key_cut_train.png" class="img-fluid" %}
</div>
<div class="caption">Which part of the model this section changes before training continues.</div>

Yes, but not because of LASER's directions. Training from a cut checkpoint groks sooner than the <span style="color:#6b6b6b">restart</span> in 33 of 36 runs, saving a median 18-53% of the <span style="color:#6b6b6b">restart's</span> time. A <span style="color:#1f6fb2">random subspace</span> of the same rank does as well. Shrinking the weights to the same norm never beats the <span style="color:#6b6b6b">restart</span> (0 of 6), and a cut rescaled back to the original norm keeps its speedup. The speedup comes from restricting the matrix to a small subspace, not from which subspace. Rescaling the rank-$2K$ $W_U$ cut back to its original norm keeps the speedup (0.35-0.92 of the <span style="color:#6b6b6b">restart's</span> time rescaled vs 0.42-0.92 unrescaled at 0.5 of the grok, and 0.27-0.60 vs 0.23-0.58 at 0.8; seeds 0-2, weight decay 1 and 3), so the speedup does not come from the smaller norm <d-cite key="liu2023omnigrok"></d-cite> (Figures <a href="#fig-39">39</a> and <a href="#fig-40">40</a>, Table <a href="#tab-18">18</a>).

<p style="margin-bottom:4px"><b>Figure 39.<span id="fig-39"></span> Share of runs not yet grokked vs steps since the cut</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/cut_train_km.png" class="img-fluid" %}
<div class="caption">
  Share of base runs not yet grokked vs time since the cut, for cut-then-train runs and the uncut <span style="color:#6b6b6b">restart</span>. A curve further left groks sooner. Grokked = first evaluation with clean test accuracy $\geq 0.95$.
</div>

<p style="margin-bottom:4px"><b>Figure 40.<span id="fig-40"></span> Steps saved by a cut before training, by start point and matrix</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/checkin_rule16.png" class="img-fluid" %}
<div class="caption">
  Steps saved by a rank cut before continued training, by start point and what was cut (below 0 = sooner than the <span style="color:#6b6b6b">restart</span>; <span style="color:#137a73">dark teal</span> = weight decay 1, <span style="color:#7fd3cc">light teal</span> = weight decay 3; bar = median; counts on top = runs below 0). Not shown is that a <span style="color:#1f6fb2">random subspace</span> of the same rank gives the same speedup.
</div>

Two more findings that do not fit the cleanup-as-pruning picture. Neuron activations get *more* correlated at the grok, not less (12 of 12, against my prediction), and putting weight decay only on $W_U$ and $W_{\text{out}}$ shrinks $W_L$ but leaves it high-rank, and those runs never grok within 40,000 steps.


<details markdown="1">
<summary><b>Table 18.<span id="tab-18"></span> How much a cut saves before training continues</b> (click to open)</summary>

| start (fraction of grok) | what was cut | runs | % of the <span style="color:#6b6b6b">restart's</span> remaining time saved | slower than <span style="color:#6b6b6b">restart</span> in |
| --- | --- | --- | --- | --- |
| 0.5 | $W_U$, rank picked on validation | 6 | 0 to 58 (median 18) | 0/6 |
| 0.5 | $W_{out}$, rank picked on validation | 6 | -3 to 58 (median 22) | 2/6 |
| 0.5 | $W_U$, rank $2K$ | 6 | 7 to 58 (median 24) | 0/6 |
| 0.8 | $W_U$, rank picked on validation | 6 | 17 to 57 (median 42) | 0/6 |
| 0.8 | $W_{out}$, rank picked on validation | 6 | 10 to 57 (median 32) | 0/6 |
| 0.8 | $W_U$, rank $2K$ | 6 | 41 to 75 (median 53) | 0/6 |

</details>

### Early signals that need no hindsight

*Related in the main text: [Where is the delay?](#where-is-the-delay), [A method without hindsight, and where it transfers](#a-method-without-hindsight-and-where-it-transfers).*

Two signals that need no labels or hindsight move before the grok. The effective rank of $W_L$ <d-cite key="roy2007effective"></d-cite> falls through the <span style="color:#d6336c">plateau</span> and drops at the grok (Figure <a href="#fig-41">41</a> below). The circuit part of $W_L$ overtaking the rest ($\lVert C \rVert_F > \lVert M \rVert_F$) leads the grok by 141-1,645 steps in 9 of 10 runs, but never in one weight-decay-3 run. This is weaker than an earlier version of this analysis reported. A simple no-hindsight onset rule (a 10% change from the memorization value) fired at 0.02-0.15 of the grok for almost every measure, too early to be useful.

$$
\operatorname{erank}(W) = \exp\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \frac{s_i}{\sum_j s_j}
$$

<p style="margin-bottom:4px"><b>Figure 41.<span id="fig-41"></span> Six measures vs training step, aligned to the grok</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/aligned_average.png" class="img-fluid" %}
<div class="caption">
  Six measures for all 12 base runs aligned to the grok step (thin lines = runs, thick = median, band = middle half; dashed = grok). Each run is stretched to its own grok step, and the runs grok at steps that differ by more than ten times across weight decay, so the same $x$ is not the same amount of training.
</div>

<p style="margin-bottom:4px"><b>Figure 42.<span id="fig-42"></span> Spike times of the other 31 measures vs position in the m-g plateau</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/open_search_gels_rest_scaled.png" class="img-fluid" %}
<div class="caption">
  The other 31 open-search measures on the held-out runs (all exploratory), with the same stretched plateau axis and colors as the main-text figure. Each has its largest spike away from the grok in at least 4 of 6 runs. Most spike soon after memorization.
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>

<details>
<summary><b>Show the plateau-story curves on one axis of training steps</b></summary>
<p style="margin-bottom:4px"><b>Figure 43.<span id="fig-43"></span> Key measures vs training step (log scale), not stretched</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/plateau_story_steps.png" class="img-fluid" %}
<div class="caption">
  The plateau-story curves on one axis of training steps (log scale) for all six runs; dashed = each run's grok, in its color.
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>
</details>

<details>
<summary><b>Wanna check that stretching the plateau does not create the pattern?</b> (the same curves with groks lined up, not stretched)</summary>
<p style="margin-bottom:4px"><b>Figure 44.<span id="fig-44"></span> Key measures vs training step divided by grok step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/plateau_story_aligned.png" class="img-fluid" %}
<div class="caption">
  The same curves with every grok lined up at 1: x = training step / that run's grok step, on a log axis, which shifts each curve without stretching it. Dotted lines mark each run's memorization (0.007-0.092 of its grok).
 <i>These colors mark runs (<span style="color:#1f6fb2">blues</span> = weight decay 0.3, <span style="color:#d9822b">warm colors</span> = weight decay 3) and are specific to this figure, not the color key.</i>
</div>
</details>


<details markdown="1">
<summary><b>Table 19.<span id="tab-19"></span> When each measure moves, relative to the grok</b> (click to open)</summary>

<p style="margin-bottom:4px"><b>Figure 45.<span id="fig-45"></span> When each measure moves vs training step / grok step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/tbl_transition.png" class="img-fluid" %}
<div class="caption">
  Table <a href="#tab-19">19</a> as bars: each bar runs from 10% to 90% of the way to the measure's final value, the dot is 50%. The dashed line is the grok. Every measure starts moving well before clean test accuracy (<span style="color:#333333">black</span>) does.
</div>


Step / grok step after which each measure's progress stays at least 10%, 50% or 90% of the way to its final value; median (range) over 12 base runs.

| measure | starts (10%) | halfway (50%) | finishes (90%) | starts before accuracy does |
| --- | --- | --- | --- | --- |
| overlap of top-2K directions with circuit | 0.39 (0.28-0.63) | 0.78 (0.58-0.90) | 0.96 (0.78-2.19) | 12/12 |
| rest share (non-circuit signal) | 0.58 (0.37-0.90) | 0.88 (0.66-0.98) | 1.00 (0.97-2.33) | 12/12 |
| circuit share of W_L norm | 0.44 (0.33-0.57) | 0.91 (0.81-0.98) | 1.04 (0.96-2.92) | 12/12 |
| clean test accuracy | 0.91 (0.85-0.94) | 0.97 (0.95-0.98) | 0.98 (0.98-1.00) | 0/12 |
| effective rank of W_L | 0.33 (0.28-0.54) | 0.98 (0.95-1.00) | 1.06 (1.03-1.15) | 12/12 |

</details>

### Corrections

**How $K$ was counted.** Early in the project, $K$ was read off the output axis of $W_L$. That gave 3 to 41 key frequencies (10 to 41 in five runs), because it also counted the readout's non-sinusoidal shape across the $p$ answers, a counting artifact, not a different circuit. The neuron-level count used everywhere in this experiment gives 3 to 4 in every finished run, the same at the reference and final checkpoints except in one run (4, then 3). The prediction "best cut rank $= 2K$" was re-checked with the corrected $K$ (rank above $2K$ in 12 of 12 runs; [Predictions that failed](#predictions-that-failed-and-what-they-showed)).

### Other observations

**Weight movement from initialization.** Registered after all results were seen, so it supports no claim. By a quarter of the way to the grok, $W_E$ has shrunk to a median 0.18 of its initial norm, and its distance from initialization (0.87 of the initial norm) is mostly that shrinkage. $W_U$ grows to a median 3.3 times its initial norm by then and is back to 1.0 by the end (Figure <a href="#fig-46">46</a>).

<p style="margin-bottom:4px"><b>Figure 46.<span id="fig-46"></span> Distance of each weight matrix from its initialization vs training step / grok step</b></p>
{% include figure.liquid path="assets/img/2026-12-15-rm7722-whats-the-delay/weight_movement.png" class="img-fluid" %}
<div class="caption">
  Relative distance of each weight matrix from its initialization, $\lVert W_t - W_0 \rVert_F / \lVert W_0 \rVert_F$, vs training step / grok step, 12 base runs (grey = one run, black = median, dashed = the grok). Weight decay alone pushes this toward 1 as a matrix shrinks to 0, so read it with the norm ratio in the text.
</div>

**Same seed, same frequencies.** Runs with the same seed share key frequencies across weight decay. Seed 1 uses {11, 20, 35} at weight decay 1 and 3, and seed 0 uses {1, 5, 31} at weight decay 0.3 and 3. A side observation, not tested.

### Rules and decision log

*Related in the main text: [Setup](#setup), [Limitations](#limitations-and-scope).*

Every test, its prediction and its pass mark were written in a dated log before each run, and every verdict was recorded against them (Table <a href="#tab-20">20</a>).

<details markdown="1">
<summary><b>Table 20.<span id="tab-20"></span> Every test and its verdict</b> (click to open)</summary>

CONF = pre-registered pass; NULL = pre-registered fail; DESC = descriptive; EXPL = exploratory or post hoc; FRESH = on seeds or models not used to design it.

| test | question | verdict | type |
| --- | --- | --- | --- |
| 1-2 | Does a cut unlock generalization early? | Rule 2's +5-point mark is met by W_out 12/12, W_U 12/12, W_L 11/12, W_E 4/12 runs, late (lead 0.02-0.42 of t_gen); never by W_in, attention, random, bottom-k. No cut reaches 0.95 more than one checkpoint before the uncut model (2/12 one checkpoint early) | mixed (see note) |
| 3, 7 | Effective-rank onset before the grok (uses t_gen / online) | descriptive | DESC |
| 10 | Attention cuts (W_Q, W_K, W_V, W_O) under rules 1-2 | no unlock in 12/12 for each | NULL |
| 12 | Greedy composed cuts (LASER's procedure) | descriptive | DESC |
| 14 | Is the best rank 2K? | No, higher in 12/12 (was 11/11 before the wd0.3_s2 rerun; corrected Dec 3) | NULL |
| 15 | Does the cut do what cleanup does? | No, 0/12 | NULL |
| 16 | Does a cut speed up later training? | 5 of 6 cells | CONF |
| 17 | Width sweep on HPC (Part 1 questions) | not run (closed Dec 3; rule 44 tests the method at widths, not these questions) | not run |
| 18 | Is that just norm? | Beyond norm; random subspace does as well | mixed |
| 19 | W_E Fourier projection vs norm-matched random (one fixed draw) at 0.5 | 6/6 sooner | CONF |
| 20 (+addendum) | SVD cut of W_E vs random / vs Fourier | 0/6, 0/6 | NULL |
| 21 | W_E x W_U redundancy | 3/6, split by weight decay (fragile near the floor) | NULL |
| 22 | No-hindsight method on seeds 3-5 | 4/4 primaries | CONF, FRESH |
| 22 at p = 97 | same method | 3/3 per primary (pass mark 2 of 3) | CONF |
| 23 | Can the basis be found from training data? | No (both selectors) | NULL |
| 24 | Circuit waiting downstream? | 3/6, unresolved | NULL |
| 25 | Repeated cuts | W_U repeat helps 6/6; W_E repeat 2/6 | CONF / NULL |
| 26 | Neuron redundancy falls at the grok | No, it rises 12/12 | NULL |
| 27 | Method in 2 layers | 6/6 per primary | CONF |
| 28, 35 | Multiplication: index basis / discrete-log basis | index fails as predicted; log basis 4/6, 4/6 | CONF (35 weak) |
| 29 | W_E lr x10 sooner; frozen W_E later | 4/6 (weak); 6/6 | CONF |
| 30 | Fourier vs full-rank shrink to the same norm | 6/6 | CONF |
| 31 | First 1000 steps after the cut | descriptive | DESC |
| 32 | Constant time after the edit | 5/6 | CONF, FRESH (partly seen in rule 22) |
| 33a, 33c | W_E statistic vs T; when SVD aligns with the circuit | exploratory; 33c fails | EXPL / NULL |
| 34 | Frozen W_U still groks | 2/6: freezing is not W_E-specific | NULL |
| 36-37 | Strip the network / the edit | descriptive | DESC |
| 38 | Method at 20% and 15% data | fails the pass mark | NULL |
| 39-41 | Swap, remove, locate | descriptive | DESC |
| 42 | Flatness explains the edit | 0/6 | NULL |
| 43 | Straight-line barrier follows key overlap | 15/18 (narrow) | CONF, FRESH |
| 44 | Method at widths 256, 512 | 8/8 cells | CONF, FRESH |
| 45 | Edit in Pythia-160m | floor effect, uninformative | DESC (null) |
| 46 | Other Fourier frequencies | still fast, 54/54 | DESC, FRESH |
| 47a | Random subspace, a different one per base | slower than other-frequency Fourier in 6/6, 6/6, 4/6 by start | DESC, FRESH |
| 47b | Which frequencies the circuit uses | kept ones early; half original at 0.8 | DESC |
| 48 | J-lens lead (2 layers) | exploratory lead, confounded | EXPL |
| 49 | Composite moduli 111, 115 | method sooner in 12/12 cells | DESC, FRESH |
| 50 | Per-matrix weight decay | only decay-everywhere groks | DESC |
| 51 | Curved mode connectivity | every pair connected | DESC |
| 52 | SVD cut vs key restriction agreement | they disagree | DESC |
| 53 | Cuts rescaled to the original norm | speedup kept | DESC |
| 54 | Directions beyond 2K | mostly diffuse | DESC |
| 55 | Post hoc robustness (time shares, stays grokked, composite keys) | see files | EXPL |
| 56 | LASER in Pythia-160m across training (bios gender task) | floor: uncut report accuracy 0.487, inside the pre-set 0.45-0.55 band, so the grid was not run; uninformative | DESC (null) |
| 57A-D | Loss-surface descriptions (Fourier labels along the rule-51 curves, idealized models, gradient share, one 2-D plane) | descriptive; 36 of 36 curves re-fit with the same barriers | DESC |
| 57E | W_E's key part held from 0.25 | T longer than the restart's by 1,280 to 10,160 steps in 4 of 6, by 30 steps in 1, never reached in 1; random part held: longer by 90 to 1,140 steps in 6 of 6 | DESC |
| 57F | W_E's key part zeroed and kept at 0 from 0.25 | T longer than the restart's in 3, shorter in 3; random part zeroed (shared draw): shorter in 6 of 6 | DESC |
| 57F at 0.8 | Same, from 0.8 | T longer than the restart's in 6 of 6 (1.6x to 3.2x); random part zeroed: all draws longer in 2 bases, shorter in 3, within 50 steps in 1; ending keys share 0 of K with the zeroed keys in 6 of 6 | EXPL (post hoc, Dec 7) |
| 57G | Key part zeroed in the trained model, no training | clean accuracy 0.03-0.08 (removes 62-76% of W_E's squared norm); random part of the same dimension 0.87-1.00 (removes 2-7%) | DESC |
| 57G controls | Same norm removed another way | random directions 0.02-0.06; top-2K SVD directions 0.02-0.08; shrink to the same norm 0.98-1.00 in 4 bases, 0.51 and 0.19 in 2 | EXPL (post hoc, Dec 7) |
| sign tests | Exact one-sided sign test, Holm across the 41 cited counts | 3 of 41 adjusted p < 0.05 (all n = 12) | EXPL |
| path views | One base run with no circuit assumed (path plane, per-pair losses, answer table, two neurons) | descriptive; plane holds 91% of the path's variance | EXPL (post hoc, Dec 8) |

</details>

</div>

