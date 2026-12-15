"""Shared figure palette (Dec 13, Rhea): raddotcom colors (raddotcom src/lib/theme.js, as in the Honors ML project's
src/common.py) with one color per weight matrix and per role. Style only; importing it never changes plotted data.

    from palette import MAT, ROLE, PAL, apply
"""
import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

PAL = dict(primary="#ff8c42", secondary="#333333", accent="#4ecdc4", research="#3498db", programming="#45b7d1",
           music="#4caf3f", comedy="#feca57", art="#9b59b6", success="#2ecc71", error="#e74c3c", warning="#f39c12",
           coral="#ff6b6b", muted="#666666")
# one color per weight matrix (Rhea, Dec 13)
MAT = {"w_e": "#ff8c42", "w_u": "#4ecdc4", "w_out": "#3498db", "w_l": "#4caf3f", "w_in": "#feca57",
       "attn": "#666666", "neurons": "#9b59b6"}
# roles
ACC = "#39ff14"        # accuracy (neon green, Rhea); draw a bit thicker
LOSS = "#e74c3c"
TRAIN = "#999999"      # training-split curves
INK, INK2, GRID, LIGHT = "#333333", "#666666", "#e6e6e6", "#bbbbbb"
EDIT, WRONG, RANDOM, RESTART = "#ff8c42", "#4ecdc4", "#3498db", "#333333"   # as in the blog widgets
REST_SHARE = "#9b59b6"  # neuron measure
OVERLAP, CIRCUIT = "#45b7d1", "#f39c12"
WD = {"0.3": "#45b7d1", "1": "#9b59b6", "3": "#ff6b6b"}   # weight-decay settings; p = 97 uses P97
P97 = "#f39c12"
EXPLORE, HOLDOUT = "#45b7d1", "#ff6b6b"
CYCLE = ["#45b7d1", "#ff8c42", "#4caf3f", "#3498db", "#9b59b6", "#feca57", "#ff6b6b", "#666666", "#f39c12", "#4ecdc4"]
SEQ = LinearSegmentedColormap.from_list("rad_seq", ["#ffffff", "#ffb380", "#ff8c42", "#333333"])
DIV = LinearSegmentedColormap.from_list("rad_div", ["#4ecdc4", "#d9f4f2", "#ffffff", "#ffd2b3", "#ff8c42"])
CAT = ListedColormap(CYCLE, name="rad_cat")
ROLE = dict(acc=ACC, loss=LOSS, train=TRAIN, ink=INK, edit=EDIT, wrong=WRONG, random=RANDOM, restart=RESTART)


def apply():
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=CYCLE), "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "grid.color": GRID,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


apply()
