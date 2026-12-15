"""Walkthrough helper (Dec 6): for every src/*.py, compare the output files its module docstring names (notes/..., figures/...)
with the output paths that appear in its code. Prints mismatches for a human to read; changes nothing.

    python3 scripts/doc_audit.py
"""
import ast, glob, re

PAT = re.compile(r"(?:notes|figures)/[A-Za-z0-9_.{}<>*\-]+\.(?:md|png|pdf|txt)")
for f in sorted(glob.glob("src/*.py")):
    src = open(f).read()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print(f"{f}: SYNTAX ERROR {e}")
        continue
    doc = ast.get_docstring(tree) or ""
    body = src.replace(doc, "") if doc else src
    in_doc = set(PAT.findall(doc))
    in_code = set(PAT.findall(body))
    lit = lambda s: not any(c in s for c in "{}<>*")
    miss_code = sorted(p for p in in_doc if lit(p) and p not in in_code)  # named in the docstring, never in the code
    miss_doc = sorted(p for p in in_code if lit(p) and p not in in_doc)  # written by code, not named in the docstring
    if not doc:
        print(f"{f}: NO MODULE DOCSTRING")
    if miss_code or miss_doc:
        print(f"{f}: docstring-only {miss_code} | code-only {miss_doc}")
