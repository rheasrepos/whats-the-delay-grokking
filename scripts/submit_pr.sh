#!/bin/bash
# Opens the course PR branch from the submission zip. Usage: bash scripts/submit_pr.sh GITHUB_USERNAME
set -e
U="${1:-rheasrepos}"; S=2026-12-15-rm7722-whats-the-delay
Z="$(cd "$(dirname "$0")/.." && pwd)/submission/$S-source.zip"
cd ~/Projects
[ -d SDL26Fall-FinalProject ] || git clone "https://github.com/$U/SDL26Fall-FinalProject.git"
cd SDL26Fall-FinalProject
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/Ced3-han/SDL26Fall-FinalProject.git
git fetch upstream && git checkout -B "$S" upstream/main 2>/dev/null || git checkout -B "$S" upstream/master
unzip -o -q "$Z"
git add _posts/$S.md assets/bibliography/$S.bib assets/img/$S assets/html/$S
git status --short | head -20
git commit -m "$S"
git push -u origin "$S" --force-with-lease
echo "Now open: https://github.com/Ced3-han/SDL26Fall-FinalProject/compare/main...$U:$S?expand=1"
