"""Extra blog figures (Dec 15): which frequencies the circuit ends with (from notes/freq47.md),
a hold/zero schematic, and a timeline of the no-hindsight method. Schematics hold no run data.
Usage: python3 src/blog_extra_figs.py <notes_dir> <out_dir>"""
import sys, re, statistics as st, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

notes, out = sys.argv[1], sys.argv[2]
ORANGE, TEAL, GREY, DARK, PURPLE = '#e8711c', '#1fa89f', '#9a9a9a', '#333333', '#7d3c98'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})

# ---------- 1. which frequencies the circuit ends with
agg = collections.defaultdict(list); seen = set()
for l in open(f'{notes}/freq47.md'):
    if not l.startswith('| ct'): continue
    c = [x.strip() for x in l.strip('|\n').split('|')]
    if c[0] in seen: continue
    seen.add(c[0])
    start = re.search(r'_f(0\.\d+)_', c[0]).group(1)
    cond = 'own' if c[0].endswith('we_four') else 'wrong'
    agg[(cond, start)].append([float(x) for x in c[6:9]])
fig, ax = plt.subplots(figsize=(11, 4.6))
labels, xs = [], []
for i, (cond, start) in enumerate([(c, s) for c in ['own', 'wrong'] for s in ['0.25', '0.5', '0.8']]):
    v = np.array(agg[(cond, start)]); m = v.mean(0); x = i + (0.4 if cond == 'wrong' else 0)
    if cond == 'own':
        ax.bar(x, m[0], color=ORANGE, width=0.7)
        ax.bar(x, m[2], bottom=m[0], color=GREY, width=0.7)
    else:
        ax.bar(x, m[0], color=TEAL, width=0.7, label=None)
        ax.bar(x, m[1], bottom=m[0], color=ORANGE, width=0.7)
        ax.bar(x, m[2], bottom=m[0] + m[1], color=GREY, width=0.7)
    labels.append(f"edit at {start}\n(n = {len(v)})"); xs.append(x)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
ax.text(1, -0.27, 'edit keeps the own frequencies', ha='center', transform=ax.get_xaxis_transform(), fontsize=10, weight='bold')
ax.text(4.4, -0.27, 'edit keeps other frequencies', ha='center', transform=ax.get_xaxis_transform(), fontsize=10, weight='bold')
ax.set_ylabel("share of the circuit's final\nkey frequencies (mean)"); ax.set_ylim(0, 1.05)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="the model's own top frequencies at the edit"),
                   Patch(color=TEAL, label='the other frequencies the edit kept'),
                   Patch(color=GREY, label='neither')], loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
fig.suptitle("Which frequencies the circuit ends with vs edit condition and edit time", x=0.01, ha='left', fontsize=13)
fig.text(0.01, 0.89, "Fresh seeds 3-5, weight decay 1 and 3. For the own-frequency edit the kept and the original frequencies are the same set.",
         fontsize=9, color='#555')
for s in ['top', 'right']: ax.spines[s].set_visible(False)
fig.tight_layout(rect=(0, 0.02, 1, 0.88)); fig.savefig(f'{out}/freq_final_keys.png', dpi=200); plt.close(fig)

# ---------- 2. hold vs zero schematic
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
def box(x, y, w, h, fc, txt, tc='white', ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02', fc=fc, ec=DARK, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', color=tc, fontsize=10.5)
ax.text(0.05, 3.55, r'$W_E \;=\; P\,W_E \;+\; (I-P)\,W_E$', fontsize=14)
ax.text(4.2, 3.6, r'$P$ = projection onto the cos/sin of the key frequencies', fontsize=10, color='#555')
for row, (name, keytxt, fc, tc, ls, rule) in enumerate([
        ('hold', 'key part\nfixed at its value at $t_0$', ORANGE, 'white', '-', r'$W_E \leftarrow (I-P)W_E + P\,W_E^{(t_0)}$'),
        ('zero', 'key part\nset to 0', 'white', DARK, '--', r'$W_E \leftarrow (I-P)W_E$')]):
    y = 2.0 - row * 1.55
    ax.text(0.05, y + 0.45, name, fontsize=13, weight='bold')
    box(1.0, y, 2.6, 0.95, fc, keytxt, tc, ls)
    ax.text(3.8, y + 0.42, '+', fontsize=16)
    box(4.2, y, 2.6, 0.95, TEAL, 'rest\nkeeps training')
    ax.text(7.05, y + 0.42, rule + '\nafter every step', fontsize=10.5, va='center')
fig.suptitle('Holding vs zeroing the key part of $W_E$ during training (schematic)', x=0.01, ha='left', fontsize=13)
fig.tight_layout(); fig.savefig(f'{out}/holdzero_schematic.png', dpi=200); plt.close(fig)

# ---------- 3. method timeline (schematic accuracy curves, no run data)
fig, ax = plt.subplots(figsize=(10, 3.8))
t = np.linspace(0, 1, 600)
train = 1 / (1 + np.exp(-(t - 0.04) * 150)); test = 0.02 + 0.97 / (1 + np.exp(-(t - 0.5) * 120))
ax.plot(t, train, color=GREY, lw=2, ls='--', label='training accuracy')
ax.plot(t, test, color='#6b6b6b', lw=2, label='clean test accuracy, no edit')
for x, lab, col in [(0.04, '$t_{mem}$\ntrain acc $\\geq$ 0.99', DARK), (0.33, 'trigger\n$m \\cdot t_{mem}$ or\nFourier share $\\geq \\tau$', ORANGE),
                    (0.5, 'grok without the edit\nclean acc $\\geq$ 0.95', '#6b6b6b')]:
    ax.axvline(x, color=col, ls='--', lw=1.3); ax.text(x - 0.008 if col == ORANGE else x + 0.008, 0.36 if x < 0.1 else 0.52, lab, color=col, fontsize=9.5, va='center', ha='right' if col == ORANGE else 'left')
ax.annotate('edit $W_E$: keep the smallest $K$ frequencies\nholding $\\geq$ 15.2% of its non-constant Fourier power',
            xy=(0.33, 0.06), xytext=(0.62, 0.22), fontsize=9.5, color=ORANGE, arrowprops=dict(arrowstyle='->', color=ORANGE))
ax.plot(t[t > 0.33], 0.02 + 0.97 / (1 + np.exp(-(t[t > 0.33] - 0.355) * 300)), color=ORANGE, lw=2, ls=':', label='clean test accuracy after the edit')
ax.set_xticks([]); ax.set_xlabel('training steps (schematic)'); ax.set_ylabel('accuracy'); ax.set_ylim(-0.03, 1.05)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.legend(loc='center right', bbox_to_anchor=(1, 0.66), fontsize=9, framealpha=.95)
fig.suptitle('The method without hindsight: accuracy vs training steps (schematic)', x=0.01, ha='left', fontsize=13)
fig.text(0.01, 0.875, 'Constants fixed on seeds 0-2: m = 17.9 (weight decay 1) or 10.3 (weight decay 3), τ = 0.192, power share 15.2%.', fontsize=9, color='#555')
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(f'{out}/method_timeline.png', dpi=200); plt.close(fig)
print('ok', {k: len(v) for k, v in agg.items()})
