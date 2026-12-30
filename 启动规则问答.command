#!/bin/zsh
set -eu
cd "$(dirname "$0")"
for candidate in .venv/bin/python "$HOME/document-help-center/.venv/bin/python" python3; do
  if command -v "$candidate" >/dev/null; then
    exec "$candidate" -B rules_cli.py --evidence "$@"
  fi
done
echo "找不到 Python 3 环境。"
exit 1
