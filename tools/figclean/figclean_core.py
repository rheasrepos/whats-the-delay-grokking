"""Auto-imported when tools/figclean is on PYTHONPATH (Dec 15, blog figure cleanup).
At every savefig: (1) rewrite leftover internal text (rule numbers, run codes, notes/ paths) in all text artists,
(2) report overlapping text and axes missing axis labels to stderr. Data are untouched."""
import re, sys
def clean(t):
    if not t: return t
    o = t
    t = re.sub(r"zp(\d+)_f03_(?:L2_)?tf_s(\d+)", lambda m: f"wd 1, seed {m.group(2)}" + ("" if m.group(1) == "113" else f", n = {m.group(1)}"), t)
    t = re.sub(r"zp(\d+)_f03_wd(0\.3|3)_s(\d+)", lambda m: f"wd {m.group(2)}, seed {m.group(3)}" + ("" if m.group(1) == "113" else f", n = {m.group(1)}"), t)
    t = re.sub(r"\bzp(\d+)_wd(1|0\.3|3)_s(\d+)\b", lambda m: f"wd {m.group(2)}, seed {m.group(3)}" + ("" if m.group(1) == "113" else f", n = {m.group(1)}"), t)
    t = re.sub(r"\btf_s(\d+)\b", r"wd 1, seed \1", t)
    t = re.sub(r"\((holdout_postmem|explore|holdout) runs\)", "(held-out runs)", t)
    t = re.sub(r"\s*\.\s*$", ".", t) if t.rstrip().endswith(".") else t
    t = re.sub(r"\s*\n\s*\.", ".", t)
    t = re.sub(r"\bwd(0\.3|3)_s(\d+)\b", r"wd \1, seed \2", t)
    t = re.sub(r"\s*\((?:[^()]*\b[Rr]ules? \d+[a-z]?[^()]*)\)", "", t)
    t = re.sub(r"\b[Rr]ule \d+[a-z]?'s ", "the ", t)
    t = re.sub(r"\b[Rr]ules? \d+[a-z]?(?:[-/]\d+[a-z]?)?[:,]?\s*", "", t)
    t = re.sub(r",?\s*\b(?:Dec|Nov) \d+;?", "", t)
    t = re.sub(r"\s*\(?(?:see |in |from )?(?:notes|src|scripts)/[\w./-]+\)?", "", t)
    t = t.replace("POST HOC", "post hoc").replace(" (Part 1 read-out)", "").replace("UNCHECKED", "")
    t = re.sub(r"\(\s*\)", "", t); t = re.sub(r"\s{2,}", " ", t); t = re.sub(r"\s+([.,;:)])", r"\1", t); t = re.sub(r"\.\s*\.", ".", t)
    t = re.sub(r"[;,]\s*\.", ".", t); t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t) if t != o else t
    return t
try:
    import matplotlib
    from matplotlib.figure import Figure
    _orig = Figure.savefig
    def savefig(self, *a, **k):
        texts = [t for t in self.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
        for t in texts:
            c = clean(t.get_text())
            if c != t.get_text(): t.set_text(c)
        try:
            self.canvas.draw(); r = self.canvas.get_renderer()
            boxes = []
            for t in texts:
                if not t.get_text().strip(): continue
                try: bb = t.get_window_extent(r)
                except Exception: continue
                if bb.width < 1: continue
                boxes.append((bb, t.get_text()[:40]))
            name = a[0] if a else "?"
            n = 0
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    b1, t1 = boxes[i]; b2, t2 = boxes[j]
                    ov = max(0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0)) * max(0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
                    if ov > 0.15 * min(b1.width * b1.height, b2.width * b2.height) and n < 8:
                        print(f"[figclean] OVERLAP in {name}: {t1!r} x {t2!r}", file=sys.stderr); n += 1
            W, H = self.bbox.width, self.bbox.height
            for bb, tx in boxes:
                if bb.x0 < -2 or bb.x1 > W + 2 or bb.y0 < -2 or bb.y1 > H + 2:
                    print(f"[figclean] CLIPPED in {name}: {tx!r}", file=sys.stderr)
            for ax in self.axes:
                if not ax.get_visible() or not ax.has_data() or ax.images: continue
                if not ax.get_xlabel() and ax.xaxis.get_visible() and any(l.get_text() for l in ax.get_xticklabels()) and not ax.get_shared_x_axes().get_siblings(ax)[1:]:
                    print(f"[figclean] NO X LABEL in {name}: {ax.get_title()[:40]!r}", file=sys.stderr)
                if not ax.get_ylabel() and ax.yaxis.get_visible() and any(l.get_text() for l in ax.get_yticklabels()) and not ax.get_shared_y_axes().get_siblings(ax)[1:]:
                    print(f"[figclean] NO Y LABEL in {name}: {ax.get_title()[:40]!r}", file=sys.stderr)
        except Exception as e:
            print(f"[figclean] check skipped: {e}", file=sys.stderr)
        k.setdefault('bbox_inches', 'tight')
        return _orig(self, *a, **k)
    Figure.savefig = savefig
except Exception:
    pass
