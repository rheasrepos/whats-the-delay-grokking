"""Copy the blog post into a clone of the SDL26Fall class repo under the class slug (Dec 12).

    python scripts/make_submission.py <path to SDL26Fall-FinalProject clone>

Reads blog/ (the source of truth; never written). Writes only the slug's files in the clone:
_posts/<SLUG>.md, assets/bibliography/<SLUG>.bib, assets/img/<SLUG>/, assets/html/<SLUG>/.
Only figures and widgets the post actually references are copied. Re-run after every edit to the post.
"""
import re, shutil, sys
from pathlib import Path

OLD = "2026-04-27-rank-cuts-grokking"
SLUG = "2026-12-15-rm7722-rank-cuts-grokking"
src = Path("blog")
dst = Path(sys.argv[1])

post = (src / "_posts" / f"{OLD}.md").read_text()
head, sep, body = post.partition("\n---\n")
head = head.replace("date: 2026-04-27", "date: 2026-12-15")
head = re.sub(r"# Anonymize for review.*?\nauthors:\n  - name: Anonymous\n",
              "authors:\n  - name: Rhea Madhogarhia\n    affiliations:\n      name: NYU CSCI-GA.3033-134 (rm7722)\n",
              head, flags=re.S)
assert "Anonymous" not in head, "authors block not replaced"
if "categories:" not in head:
    head = head.replace("htmlwidgets: true", "htmlwidgets: true\ntags: grokking interpretability low-rank\ncategories: final-project")
post = head + sep + body
post = post.replace(OLD, SLUG)
post = post.replace("{{ 'assets/", "{{ '/assets/")  # class README: leading slash with relative_url

for kind in ("img", "html"):
    names = sorted(set(re.findall(rf"assets/{kind}/{SLUG}/([A-Za-z0-9_.\-]+\.(?:png|html))", post)))
    names = [n for n in names if n != "NAME.png"]  # placeholder in the template comment
    out = dst / "assets" / kind / SLUG
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy2(src / "assets" / kind / OLD / n, out / n)
    print(kind, len(names), names)

(dst / "_posts" / f"{SLUG}.md").write_text(post)
(dst / "assets" / "bibliography").mkdir(parents=True, exist_ok=True)
shutil.copy2(src / "assets" / "bibliography" / f"{OLD}.bib", dst / "assets" / "bibliography" / f"{SLUG}.bib")
print("wrote", SLUG)
