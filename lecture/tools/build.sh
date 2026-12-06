#!/usr/bin/env bash
# 編譯講義 PDF，並產生 lab / solution notebook。
# 用法：bash lecture/tools/build.sh [課程資料夾...]   （不給參數＝全部）
# 需要：xelatex + xeCJK、Noto CJK TC 字型、pygments；執行 notebook 需要 torch、transformers
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIRS=("$@")
if [ ${#DIRS[@]} -eq 0 ]; then
  mapfile -t DIRS < <(find "$ROOT" -name lecture.tex -printf '%h\n' | sort)
fi
for d in "${DIRS[@]}"; do
  d="$(cd "$d" && pwd)"
  echo "== $d"
  if [ -f "$d/figures.py" ]; then (cd "$d" && python3 figures.py); fi
  (cd "$d" && rm -rf lecture.pyg lecture.out.pyg _minted* && for i in 1 2; do xelatex -shell-escape -interaction=nonstopmode -halt-on-error lecture.tex > /dev/null || { tail -40 lecture.log; exit 1; }; done)
  (cd "$d" && rm -rf lecture.aux lecture.log lecture.out _minted* lecture.toc lecture.pyg lecture.out.pyg)
  if [ -f "$d/notebook_src.py" ]; then
    python3 "$ROOT/tools/build_nb.py" "$d/notebook_src.py" "$d" --execute
  fi
done
