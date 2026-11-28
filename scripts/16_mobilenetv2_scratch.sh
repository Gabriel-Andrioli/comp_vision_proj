#!/usr/bin/env bash
set -euo pipefail

# Exp 16: MobileNetV2 treinada do zero (controle sem pesos pré-treinados)
# Uso: bash scripts/16_mobilenetv2_scratch.sh [flags]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
EXP_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"

# URL opcional do checkpoint
MODEL_URL=""

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Erro: Python não encontrado no PATH." >&2
  exit 1
fi

URL_ARGS=()
if [[ -n "$MODEL_URL" ]]; then
  URL_ARGS=(--model-url "$MODEL_URL")
fi

cd "$PROJECT_DIR"
"$PYTHON_BIN" main.py \
  --exp-name "$EXP_NAME" \
  --modelo mobilenet_v2 \
  --estrategia scratch \
  --tamanho-imagem 224 \
  --normalizacao imagenet \
  --otimizador adamw \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --scheduler cosine \
  --batch-size 64 \
  --epocas 15 \
  --num-workers 4 \
  --amp \
  "${URL_ARGS[@]}" \
  "$@"
