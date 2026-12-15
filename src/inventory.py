"""What has been tracked, and what has ever been read? numpy only; reads nothing heavier than .npz headers.

    python src/inventory.py           # -> notes/inventory.md

For every file NAME pattern found inside runs/*/ (ckpt_<step>.pt and *_v<k>.npz are grouped), reports how many runs have
it, total size, the array keys and shapes of one example (.npz), and which files in src/ and scripts/ mention the name
(a plain text search, so "read by" is a hint, not proof). Patterns no script mentions are flagged UNREAD. Deletes nothing.
"""

import glob, os, re, zipfile
from collections import defaultdict
import numpy as np

runs = sorted(d for d in glob.glob("runs/*") if os.path.isdir(d))
pat = lambda f: re.sub(r"_v\d+\.npz$", "_v<k>.npz", re.sub(r"^ckpt_\d+\.pt$", "ckpt_<step>.pt", f))
G = defaultdict(lambda: dict(n=0, size=0, ex=None, prefixes=defaultdict(int)))
for d in runs:
    pre = os.path.basename(d).split("_")[0]
    seen = set()
    for f in os.listdir(d):
        q = os.path.join(d, f)
        if not os.path.isfile(q):
            continue
        k = pat(f)
        g = G[k]
        g["size"] += os.path.getsize(q)
        g["ex"] = g["ex"] or q
        if k not in seen:
            seen.add(k)
            g["n"] += 1
            g["prefixes"][pre] += 1

code = {}
for f in glob.glob("src/*.py") + glob.glob("scripts/**/*.py", recursive=True) + glob.glob("*.sh"):
    try:
        code[f] = open(f, errors="ignore").read()
    except OSError:
        pass


def readers(name):
    stem = name.replace("<step>", "").replace("_v<k>", "").replace(".npz", "").replace(".pt", "").strip("_")
    keys = {name, stem + ".npz", stem}
    return sorted(f for f, t in code.items() if any(s and s in t for s in keys) and not f.endswith("inventory.py"))


def npz_keys(q):
    try:
        with np.load(q, allow_pickle=False) as Z:
            return ", ".join(f"{k} {Z[k].shape}" for k in Z.files[:40]) + (" ..." if len(Z.files) > 40 else "")
    except Exception as e:  # object arrays etc.
        try:
            return ", ".join(n[:-4] for n in zipfile.ZipFile(q).namelist()[:40]) + " (object arrays)"
        except Exception:
            return f"(unreadable: {type(e).__name__})"


out = [
    "# Inventory of per-run files (src/inventory.py; nothing deleted)",
    "",
    f"{len(runs)} run folders. 'read by' = scripts whose text mentions the file name (a hint, not proof).",
    "",
    "| file pattern | runs | total MB | run prefixes (count) | read by | contents (one example) |",
    "|---|---|---|---|---|---|",
]
unread = []
for k in sorted(G, key=lambda k: -G[k]["n"]):
    g = G[k]
    r = readers(k)
    ex = g["ex"]
    cont = npz_keys(ex) if ex.endswith(".npz") else ("model state_dict" if ex.endswith(".pt") else "")
    pref = ", ".join(f"{p} {c}" for p, c in sorted(g["prefixes"].items(), key=lambda t: -t[1])[:6])
    out.append(
        f"| {k} | {g['n']} | {g['size'] / 1e6:.1f} | {pref} | {', '.join(os.path.basename(x) for x in r[:6]) or '**UNREAD**'} | {cont} |"
    )
    if not r:
        unread.append(k)
out += ["", "## Patterns no script mentions (candidates for the visualizer or the write-up, NOT for deletion)", ""]
out += [f"- {k}" for k in unread] or ["- none"]
logs = glob.glob("logs/*.log")
figs = glob.glob("figures/*")
out += [
    "",
    f"Also: {len(logs)} logs in logs/, {len(figs)} files in figures/, {len(glob.glob('explore/*'))} in explore/.",
]
os.makedirs("notes", exist_ok=True)
open("notes/inventory.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
