"""Check that edits to Python files changed only comments and docstrings (Dec 3, due diligence).

    python scripts/ast_same.py src/laser.py src/model.py ...     # compares each file with its version at git HEAD

Parses both versions, removes every docstring, and compares the syntax trees. Comments are not in the tree, so
"SAME" means the code that runs is unchanged.
"""
import ast, subprocess, sys


def strip(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(t)


bad = 0
for f in sys.argv[1:]:
    old = subprocess.run(["git", "show", f"HEAD:{f}"], capture_output=True, text=True).stdout
    same = strip(old) == strip(open(f).read())
    bad += not same
    print(("SAME     " if same else "CHANGED  ") + f)
sys.exit(1 if bad else 0)
