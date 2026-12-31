#!/bin/zsh
set -eu
cd "$(dirname "$0")"
for candidate in .venv/bin/python "$HOME/document-help-center/.venv/bin/python" python3; do
  if command -v "$candidate" >/dev/null; then
    result=0
    "$candidate" -B rule_pipeline.py || result=$?
    if [[ -f cache/rule-mining/review.html && $result -le 1 ]]; then
      open cache/rule-mining/review.html
    fi
    exit "$result"
  fi
done
echo "找不到 Python 3 环境。"
exit 1
