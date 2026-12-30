#!/bin/zsh
set -eu
cd "$(dirname "$0")"
python_path=".venv/bin/python"
model_path="./models"
if [[ ! -x "$python_path" ]]; then python_path="$HOME/document-help-center/.venv/bin/python"; fi
if [[ ! -d "$model_path/fastembed" ]]; then model_path="$HOME/document-help-center/models"; fi
if [[ ! -x "$python_path" || ! -d "$model_path/fastembed" ]]; then
  echo "尚未准备好检索模型或 Python 环境，先进入离线规则问答。"
  exec ./启动规则问答.command "$@"
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
args=()
if (( $# > 0 )); then args=(--q "$*"); fi
exec "$python_path" -B ask.py --backend evidence --no-cache --model-dir "$model_path" --threads 4 "${args[@]}"
