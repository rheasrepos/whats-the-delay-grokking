"""Rule 45 (Nov 26, DESCRIPTIVE first try; no prediction): the W_E Fourier edit in a real language model.
Pythia-160m at 8 training checkpoints, NO training: replace the input embeddings of the number tokens ' 0' ... ' 98' with
their projection onto a small periodic basis, and measure few-shot addition accuracy. LLM analogue of rules 20 / 22.
Needs torch + transformers and internet on the Mac (downloads ~0.3 GB per checkpoint into the Hugging Face cache).

    python src/pythia_edit.py --smoke      # one checkpoint, 200 prompts: checks downloads, tokens and code
    python src/pythia_edit.py              # -> runs_pythia/pythia_edit.csv, notes/pythia_edit.md, figures/pythia_edit.png

Task: a + b with a, b in 0..49, answer in 0..98; every pair once (2,500 prompts). Prompt (token ids built directly, so
every number is the single space-prefixed token ' n'):
    ' 3 + 5 = 8\\n 21 + 14 = 35\\n a + b ='   -> next token ' (a+b)'
  acc_num   right answer has the top logit among the 99 answer tokens ' 0' ... ' 98'
  acc_full  right answer is the top token over the whole vocabulary
Number-token rows E (99 x 768) of embed_in (Pythia's input embedding; it is NOT tied to the output embedding). Edits:
  none     unedited
  fourier  E -> F F^T E,  F = orthonormal basis over n = 0..98 of: constant; cos(pi n) (period 2); cos/sin(2 pi n / 5);
           cos/sin(2 pi n / 10). m = 6 directions. (Periods 2, 5, 10: Zhou et al. 2024; Convergent Evolution 2026.)
           NOTE: this keeps only the periodic part of each number; magnitude (e.g. a linear or period-100 component)
           is removed, so a large drop does not mean the periodic part is useless.
  rand     E -> Q Q^T E with Q a random orthonormal m-dim subspace over the 99 token positions, rescaled to the
           Frobenius norm of the fourier-edited E (norm-matched control, as rand0 in rule 22); 3 draws, mean reported
  svd      best rank-m approximation of E (LASER on the number-token rows, as rule 20)
Also reported per checkpoint (measurement): share of the centred E's energy inside the periodic subspace F (minus
the constant), against the share a random m-1-dim subspace holds (~ (m-1)/98).
Only the 99 number rows change; every other token, layer and the output embedding are untouched.
Independent of the Honors ML project's Pythia measurements (src/archive/llm_defect.py there, which measured arithmetic
behaviour, not embeddings or edits): no code or results shared; overlap disclosed in both reports.
"""

import argparse, csv, os, sys
import numpy as np
import torch

STEPS = [1000, 4000, 8000, 16000, 33000, 66000, 100000, 143000]
MODEL = "EleutherAI/pythia-160m"
N_ANS, N_OP = 99, 50
FEWSHOT = [(3, 5), (21, 14)]


def periodic_basis(n):
    x = np.arange(n, dtype=float)
    cols = [np.ones(n), np.cos(np.pi * x)]
    for T in (5, 10):
        cols += [np.cos(2 * np.pi * x / T), np.sin(2 * np.pi * x / T)]
    Q, _ = np.linalg.qr(np.stack(cols, 1))
    return Q  # n x 6, orthonormal


def number_ids(tok, n):
    ids = []
    for v in range(n):
        e = tok.encode(f" {v}", add_special_tokens=False)
        if len(e) != 1:
            sys.exit(f"' {v}' is not a single token for this tokenizer ({e}); stop.")
        ids.append(e[0])
    one = lambda s: (lambda e: e[0] if len(e) == 1 else sys.exit(f"{s!r} is not one token: {e}"))(
        tok.encode(s, add_special_tokens=False)
    )
    return ids, one(" +"), one(" ="), one("\n")


def prompts(num, plus, eq, nl, limit=None):
    pre = []
    for a, b in FEWSHOT:
        pre += [num[a], plus, num[b], eq, num[a + b], nl]
    pairs = [(a, b) for a in range(N_OP) for b in range(N_OP)]
    if limit:
        pairs = pairs[:: max(1, len(pairs) // limit)][:limit]
    X = torch.tensor([pre + [num[a], plus, num[b], eq] for a, b in pairs])
    y = torch.tensor([a + b for a, b in pairs])
    return X, y


@torch.no_grad()
def accuracy(model, X, y, num, bs=250):
    numt = torch.tensor(num)
    hit_n = hit_f = 0
    for i in range(0, len(X), bs):
        L = model(input_ids=X[i : i + bs]).logits[:, -1].float()
        hit_n += int((L[:, numt].argmax(1) == y[i : i + bs]).sum())
        hit_f += int((L.argmax(1) == numt[y[i : i + bs]]).sum())
    return hit_n / len(X), hit_f / len(X)


def _mm(*Ms):
    """Matrix product in torch float64 (numpy's macOS Accelerate build prints spurious overflow warnings)."""
    out = torch.as_tensor(Ms[0], dtype=torch.float64)
    for M in Ms[1:]:
        out = out @ torch.as_tensor(M, dtype=torch.float64)
    return out.numpy()


def edits(E, F, rng):
    m = F.shape[1]
    Ef = _mm(F, _mm(F.T, E))
    out = {"none": E, "fourier": Ef}
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    out["svd"] = _mm(U[:, :m] * S[:m], Vt[:m])
    for r in range(3):
        Q, _ = np.linalg.qr(rng.standard_normal((E.shape[0], m)))
        Er = _mm(Q, _mm(Q.T, E))
        out[f"rand{r}"] = Er * (np.linalg.norm(Ef) / max(np.linalg.norm(Er), 1e-12))
    return out


def periodic_share(E, F):
    Ec = E - E.mean(0, keepdims=True)
    P = F[:, 1:]  # drop the constant column
    return float(np.sum(_mm(P.T, Ec) ** 2) / max(np.sum(Ec**2), 1e-30)), (F.shape[1] - 1) / (E.shape[0] - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    tok = AutoTokenizer.from_pretrained(MODEL)
    num, plus, eq, nl = number_ids(tok, N_ANS)
    X, y = prompts(num, plus, eq, nl, 200 if a.smoke else None)
    F = periodic_basis(N_ANS)
    rng = np.random.default_rng(0)
    rows = []
    for s in STEPS[:1] if a.smoke else STEPS:
        model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{s}", torch_dtype=torch.float32).eval()
        W = model.gpt_neox.embed_in.weight
        E0 = W.data[num].double().numpy().copy()
        sh, ch = periodic_share(E0, F)
        for name, E in edits(E0, F, rng).items():
            W.data[num] = torch.tensor(E, dtype=W.dtype)
            an, af = accuracy(model, X, y, num)
            rows.append(
                dict(step=s, edit=name, acc_num=an, acc_full=af, periodic_share=sh, chance_share=ch, n_prompts=len(X))
            )
            print(
                f"step {s:6d}  {name:8s}  acc_num {an:.3f}  acc_full {af:.3f}  periodic share {sh:.3f} (random {ch:.3f})",
                flush=True,
            )
        W.data[num] = torch.tensor(E0, dtype=W.dtype)
        del model
    os.makedirs("runs_pythia", exist_ok=True)
    out = "runs_pythia/pythia_edit_smoke.csv" if a.smoke else "runs_pythia/pythia_edit.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.smoke:
        print("wrote", out)
        return
    agg = {}
    for r in rows:
        k = (r["step"], "rand" if r["edit"].startswith("rand") else r["edit"])
        agg.setdefault(k, []).append(r)
    md = [
        "# Rule 45: the W_E Fourier edit in Pythia-160m (DESCRIPTIVE first try; src/pythia_edit.py)",
        "",
        "No prediction was made (Rhea's choice). Accuracy on 2,500 two-shot prompts a + b, a, b in 0..49. rand = mean of 3 draws.",
        "",
        "| step | periodic share of number embeddings (random) | acc none | acc fourier | acc rand | acc svd | full-vocab none | full-vocab fourier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in STEPS:
        g = lambda e, k="acc_num": float(np.mean([r[k] for r in agg[(s, e)]]))
        r0 = agg[(s, "none")][0]
        md.append(
            f"| {s} | {r0['periodic_share']:.3f} ({r0['chance_share']:.3f}) | {g('none'):.3f} | {g('fourier'):.3f} | {g('rand'):.3f} | {g('svd'):.3f} | "
            f"{g('none', 'acc_full'):.3f} | {g('fourier', 'acc_full'):.3f} |"
        )
    os.makedirs("notes", exist_ok=True)
    open("notes/pythia_edit.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as PALM  # Dec 13 raddotcom colors

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for e, c in (("none", "#333333"), ("fourier", "#ff8c42"), ("rand", "#3498db"), ("svd", "#45b7d1")):
        axs[0].plot(STEPS, [np.mean([r["acc_num"] for r in agg[(s, e)]]) for s in STEPS], "o-", color=c, label=e)
    axs[0].set(
        xscale="log",
        xlabel="Pythia-160m training step",
        ylabel="addition accuracy (among answers 0-98)",
        title="edit of number-token embeddings",
    )
    axs[0].legend(fontsize=8)
    axs[1].plot(
        STEPS, [agg[(s, "none")][0]["periodic_share"] for s in STEPS], "o-", color="#ff8c42", label="periods 2, 5, 10"
    )
    axs[1].axhline(agg[(STEPS[0], "none")][0]["chance_share"], color="gray", ls=":", label="random subspace")
    axs[1].set(
        xscale="log",
        xlabel="training step",
        ylabel="share of number-embedding energy",
        title="periodic structure of the number embeddings",
    )
    axs[1].legend(fontsize=8)
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/pythia_edit.png", dpi=160, bbox_inches="tight")
    print("wrote figure")


if __name__ == "__main__":
    main()
