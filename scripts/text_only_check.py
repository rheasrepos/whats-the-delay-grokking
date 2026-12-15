"""Static check that a figure script differs from git HEAD only in text (Dec 6). Complements scripts/fig_data_check.py, which
runs the script; this one needs no torch and takes a second, but it is weaker: use it for scripts too slow to re-run, and
run fig_data_check.py when you can.

    python3 scripts/text_only_check.py src/bezier51.py [src/... ...]

Both versions are parsed; then every string constant becomes "", every `label=` / `title=` / `xlabel=` / `ylabel=` keyword is
dropped, calls to set_title / suptitle / set_xlabel / set_ylabel / legend / text / header / tight_layout / subplots_adjust /
py:`fig.text` are dropped, `from figstyle import header`, `from matplotlib.lines import Line2D`, `import os, sys` and the
sys.path.insert line are dropped, and the two syntax trees are compared. TEXT-ONLY if equal, else DIFFERS (with the first
differing top-level statement).
"""
import ast, subprocess, sys

TEXT_CALLS = {"set_title", "suptitle", "set_xlabel", "set_ylabel", "legend", "text", "header", "tight_layout", "subplots_adjust", "figtext"}
TEXT_KW = {"label", "title", "xlabel", "ylabel", "fontsize", "labelpad", "loc", "ncol", "frameon", "framealpha", "title_fontsize"}


class Strip(ast.NodeTransformer):
    def visit_Constant(self, n):
        return ast.copy_location(ast.Constant(""), n) if isinstance(n.value, str) else n

    def visit_JoinedStr(self, n):
        return ast.copy_location(ast.Constant(""), n)

    def visit_Call(self, n):
        self.generic_visit(n)
        n.keywords = [k for k in n.keywords if k.arg not in TEXT_KW]
        return n

    def visit_Expr(self, n):
        v = n.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr in TEXT_CALLS:
            return None
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in TEXT_CALLS:
            return None
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "insert" and ast.unparse(v).startswith("sys.path.insert"):
            return None
        self.generic_visit(n)
        return n

    def visit_ImportFrom(self, n):
        return None if n.module in ("figstyle", "matplotlib.lines") else n

    def visit_Import(self, n):
        return None if {a.name for a in n.names} <= {"os", "sys", "textwrap"} else n

    def visit_Assign(self, n):  # NICE / label dicts that only hold strings
        self.generic_visit(n)
        if isinstance(n.value, ast.Dict) and n.value.values and all(isinstance(v, ast.Constant) and v.value == "" for v in n.value.values):
            return None
        if isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "get_legend_handles_labels":
            return None
        return n


def norm(src):
    t = Strip().visit(ast.parse(src))
    ast.fix_missing_locations(t)
    return [ast.dump(s) for s in t.body]


bad = 0
for f in sys.argv[1:]:
    head = subprocess.run(["git", "show", f"HEAD:{f}"], capture_output=True, text=True).stdout
    a, b = norm(head), norm(open(f).read())
    if a == b:
        print(f"TEXT-ONLY {f}")
        continue
    bad += 1
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"DIFFERS   {f}: statement {diff} (HEAD has {len(a)} top-level statements, current {len(b)})")
sys.exit(bool(bad))
