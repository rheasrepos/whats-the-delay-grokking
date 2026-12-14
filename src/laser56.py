"""Rule 56 (Dec 3; DESCRIPTIVE, no prediction): LASER in Pythia-160m across its training checkpoints. No training.
Needs torch, transformers, datasets and internet on the Mac (Pythia checkpoints ~0.3 GB each, bias_in_bios test split).

    python src/laser56.py --smoke     # one checkpoint, 50 bios, layers 0 and 11: checks downloads, labels, code
    python src/laser56.py             # -> runs_pythia/laser56.csv, notes/laser56.md, figures/laser56.png (resumable)

Definitions are fixed in notes/pipeline.md (Dec 3, rule 56):
  model      EleutherAI/pythia-160m at steps 1k, 4k, 8k, 16k, 33k, 66k, 100k, 143k (the 8 checkpoints of rule 45)
  task       Bios Gender (a LASER benchmark): 1,000 bios from the bias_in_bios test split (seed 0), first 256 tokens,
             prompt "<bio>\\nIs this person male or female? Answer:"; correct when the right one of " male" / " female"
             has the larger next-token logit. Chance 0.5.
  cut        MLP input matrix (gpt_neox.layers[l].mlp.dense_h_to_4h.weight) of ONE layer, rank-k SVD truncation,
             k = round(rho x 768), rho in {0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01}, every layer l = 0..11
  selection  per checkpoint the (layer, rho) with the best accuracy on a fixed 20% (200 bios), "no cut" a candidate
             (ties -> no cut, then larger rho); accuracy reported on the other 80% (800 bios)
  floor      a checkpoint whose uncut report accuracy is within 0.05 of chance is reported as a floor
Labels: the dataset's 0/1 gender codes are mapped to male/female by pronoun counts in the bios (printed and checked),
not assumed.
"""
import argparse, csv, os, re
import numpy as np
import torch

STEPS = [1000, 4000, 8000, 16000, 33000, 66000, 100000, 143000]
MODEL = "EleutherAI/pythia-160m"
RHOS = [0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01]
N_BIOS, N_SEL, MAX_BIO_TOK, BATCH = 1000, 200, 256, 32
PROMPT = "\nIs this person male or female? Answer:"
CSV = "runs_pythia/laser56.csv"
FIELDS = ["step", "layer", "rho", "k", "acc_sel", "acc_rep"]


def load_bios(n, seed=0):
    from datasets import load_dataset

    ds = load_dataset("LabHC/bias_in_bios", split="test")
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    texts = [ds[int(i)]["hard_text"] for i in idx]
    codes = np.array([int(ds[int(i)]["gender"]) for i in idx])
    return texts, codes


def label_map(texts, codes):
    """Which code means female: the one whose bios use she/her more often than he/his. Printed, and checked."""
    she = lambda t: len(re.findall(r"\b(she|her|hers)\b", t.lower()))
    he = lambda t: len(re.findall(r"\b(he|him|his)\b", t.lower()))
    rate = {c: np.mean([she(t) > he(t) for t, cc in zip(texts, codes) if cc == c]) for c in (0, 1)}
    fem = max(rate, key=rate.get)
    print(f"share of bios with more she/her than he/his: code 0 {rate[0]:.3f}, code 1 {rate[1]:.3f} -> female = code {fem}")
    assert rate[fem] > 0.8 and rate[1 - fem] < 0.2, "gender codes do not separate by pronouns; stop and check the data"
    return (codes == fem).astype(int)  # 1 = female


def encode(tok, texts):
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][:MAX_BIO_TOK]
        out.append(ids + tok(PROMPT, add_special_tokens=False)["input_ids"])
    return out


@torch.no_grad()
def accuracy(model, seqs, y, ans_ids, dev):
    """Share of sequences where the right answer token (index y into ans_ids) has the larger last-position logit."""
    ok = []
    for i in range(0, len(seqs), BATCH):
        b = seqs[i : i + BATCH]
        L = max(map(len, b))
        x = torch.zeros(len(b), L, dtype=torch.long)
        m = torch.zeros(len(b), L, dtype=torch.long)
        for j, s in enumerate(b):
            x[j, : len(s)] = torch.tensor(s)
            m[j, : len(s)] = 1
        logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits  # right padding: read at each length - 1
        last = logits[torch.arange(len(b)), torch.tensor([len(s) - 1 for s in b])]
        pick = last[:, ans_ids].argmax(1).cpu().numpy()
        ok.append(pick == np.asarray(y[i : i + BATCH]))
    return float(np.concatenate(ok).mean())


def done_steps():
    if not os.path.exists(CSV):
        return set()
    with open(CSV) as f:
        return {int(r["step"]) for r in csv.DictReader(f) if r["layer"] == "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="uncut accuracy only, all 1,000 bios, last checkpoint")
    a = ap.parse_args()
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    ans = [tok(" male", add_special_tokens=False)["input_ids"], tok(" female", add_special_tokens=False)["input_ids"]]
    assert all(len(t) == 1 for t in ans), f"answer words are not single tokens: {ans}"
    ans_ids = [ans[0][0], ans[1][0]]  # index 0 = male, 1 = female
    n = 50 if a.smoke else N_BIOS
    texts, codes = load_bios(n)
    y = label_map(texts, codes)
    seqs = encode(tok, texts)
    nsel = n // 5 if a.smoke else N_SEL
    sel, rep = (seqs[:nsel], y[:nsel]), (seqs[nsel:], y[nsel:])
    steps, layers = (STEPS[-1:], [0, 11]) if a.smoke else (STEPS, list(range(12)))
    if a.baseline:  # viability check (rule 56, Dec 3): is the uncut final model above the floor on this task?
        model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{STEPS[-1]}", torch_dtype=torch.float32).to(dev).eval()
        print(f"baseline step {STEPS[-1]}: uncut acc sel {accuracy(model, *sel, ans_ids, dev):.3f} rep {accuracy(model, *rep, ans_ids, dev):.3f}")
        return
    out_csv = CSV.replace(".csv", "_smoke.csv") if a.smoke else CSV
    os.makedirs("runs_pythia", exist_ok=True)
    skip = set() if a.smoke else done_steps()
    new = not os.path.exists(out_csv) or a.smoke
    f = open(out_csv, "w" if new else "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for s in steps:
        if s in skip:
            print(f"step {s}: already in {out_csv}, skipped")
            continue
        model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{s}", torch_dtype=torch.float32).to(dev).eval()
        base = (accuracy(model, *sel, ans_ids, dev), accuracy(model, *rep, ans_ids, dev))
        w.writerow(dict(step=s, layer="none", rho="", k="", acc_sel=base[0], acc_rep=base[1]))
        print(f"step {s}: uncut acc sel {base[0]:.3f} rep {base[1]:.3f}", flush=True)
        for l in layers:
            W = model.gpt_neox.layers[l].mlp.dense_h_to_4h.weight
            W0 = W.data.clone()
            U, S, Vh = torch.linalg.svd(W0.cpu().double(), full_matrices=False)  # to CPU first: MPS has no float64
            for rho in RHOS:
                k = max(1, round(rho * min(W0.shape)))
                W.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k]).float().to(dev))
                r = (accuracy(model, *sel, ans_ids, dev), accuracy(model, *rep, ans_ids, dev))
                w.writerow(dict(step=s, layer=l, rho=rho, k=k, acc_sel=r[0], acc_rep=r[1]))
            W.data.copy_(W0)
            f.flush()
            print(f"  layer {l} done", flush=True)
        del model
    f.close()
    if not a.smoke:
        summarize()
    else:
        print(f"smoke test done -> {out_csv}")


def summarize():
    rows = list(csv.DictReader(open(CSV)))
    out = ["# Rule 56: LASER (MLP input, one layer) in Pythia-160m across training (DESCRIPTIVE; src/laser56.py)", "",
           "Bios Gender, 1,000 bios: (layer, rho) chosen on 200, accuracy on the other 800. Chance 0.5; 'floor' = uncut",
           "report accuracy within 0.05 of chance. Full grid in runs_pythia/laser56.csv.", "",
           "| step | uncut acc | selected cut (layer, rho, k) | cut acc | gain (points) | note |", "|---|---|---|---|---|---|"]
    xs, gains = [], []
    for s in sorted({int(r["step"]) for r in rows}):
        R = [r for r in rows if int(r["step"]) == s]
        b = [r for r in R if r["layer"] == "none"][0]
        cand = [(float(b["acc_sel"]), 1, 2.0, b)] + [(float(r["acc_sel"]), 0, float(r["rho"]), r) for r in R if r["layer"] != "none"]
        best = max(cand, key=lambda c: (c[0], c[1], c[2]))[3]  # ties -> no cut, then larger rho
        ub, ub_sel = float(b["acc_rep"]), best["layer"] == "none"
        cut = float(best["acc_rep"])
        note = "floor" if abs(ub - 0.5) <= 0.05 else ""
        lab = "no cut" if ub_sel else f"{best['layer']}, {best['rho']}, {best['k']}"
        out.append(f"| {s} | {ub:.3f} | {lab} | {cut:.3f} | {100 * (cut - ub):+.1f} | {note} |")
        xs.append(s)
        gains.append(100 * (cut - ub))
    out += ["", "## Report-split gain by layer (best rho per layer chosen on the 200, read on the 800), points", "",
            "| step | " + " | ".join(f"L{l}" for l in range(12)) + " |", "|---|" + "---|" * 12]
    for s in xs:
        R = [r for r in rows if int(r["step"]) == s]
        ub = float([r for r in R if r["layer"] == "none"][0]["acc_rep"])
        cells = []
        for l in range(12):
            Rl = [r for r in R if r["layer"] == str(l)]
            if not Rl:
                cells.append("-")
                continue
            bl = max(Rl, key=lambda r: (float(r["acc_sel"]), float(r["rho"])))
            cells.append(f"{100 * (float(bl['acc_rep']) - ub):+.1f}")
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    os.makedirs("notes", exist_ok=True)
    open("notes/laser56.md", "w").write("\n".join(out) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as PALM  # Dec 13 raddotcom colors

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ub = [float([r for r in rows if int(r["step"]) == s and r["layer"] == "none"][0]["acc_rep"]) for s in xs]
    ax[0].plot(xs, ub, "o-", label="uncut")
    ax[0].plot(xs, [u + g / 100 for u, g in zip(ub, gains)], "s-", label="selected cut")
    ax[0].axhline(0.5, color="gray", ls=":", lw=1)
    ax[0].set(xscale="log", xlabel="Pythia training step", ylabel="report-split accuracy", title="Bios Gender, Pythia-160m")
    ax[0].legend(fontsize=8)
    ax[1].bar(range(len(xs)), gains, color="#3498db")
    ax[1].set_xticks(range(len(xs)))
    ax[1].set_xticklabels([f"{s // 1000}k" for s in xs])
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set(xlabel="Pythia training step", ylabel="gain of selected cut (points)", title="LASER gain over training")
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/laser56.png", dpi=160, bbox_inches="tight")
    print("\n".join(out[:16]))
    print("wrote notes/laser56.md, figures/laser56.png")


if __name__ == "__main__":
    main()
