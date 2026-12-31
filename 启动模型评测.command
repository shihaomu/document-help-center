#!/bin/zsh
set -eu
cd "$(dirname "$0")"
for candidate in .venv/bin/python "$HOME/document-help-center/.venv/bin/python" python3; do
  if command -v "$candidate" >/dev/null; then
    config=()
    if [[ ! -f .env && -f "$HOME/document-help-center/.env" ]]; then
      config=(--env-file "$HOME/document-help-center/.env")
    fi
    echo "将用项目配置的模型评测 28 段公开帮助文档。复用成功缓存，新请求可能产生费用。"
    exec "$candidate" -B semantic_benchmark.py --api "$config[@]"
  fi
done
echo "找不到 Python 3 环境。"
exit 1
