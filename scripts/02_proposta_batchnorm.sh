#!/usr/bin/env bash
set -euo pipefail

# Exp 02: Baseline + BatchNorm
# Uso: bash scripts/02_proposta_batchnorm.sh [flags]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
EXP_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"

# URL opcional do checkpoint
MODEL_URL=""

if command -v python >/dev/null 2>&1; then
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
  --modelo baseline \
  --canais 32 64 128 \
  --kernel-size 3 \
  --ativacao relu \
  --batch-norm \
  --dropout-fc 0.0 \
  --fc-hidden 256 \
  --otimizador adam \
  --lr 1e-3 \
  --scheduler cosine \
  --epocas 30 \
  "${URL_ARGS[@]}" \
  "$@"
