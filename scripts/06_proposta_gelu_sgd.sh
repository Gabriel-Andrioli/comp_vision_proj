#!/usr/bin/env bash
set -euo pipefail

# Exp 06: Proposta com GELU + SGD
# Uso: bash scripts/06_proposta_gelu_sgd.sh [flags]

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
  --modelo proposta \
  --canais 64 128 256 \
  --convs-por-bloco 2 \
  --kernel-size 3 \
  --ativacao gelu \
  --batch-norm \
  --residual \
  --gap \
  --dropout-conv 0.1 \
  --dropout-fc 0.3 \
  --fc-dims 128 \
  --otimizador sgd \
  --lr 0.05 \
  --weight-decay 5e-4 \
  --scheduler cosine \
  --epocas 30 \
  "${URL_ARGS[@]}" \
  "$@"
