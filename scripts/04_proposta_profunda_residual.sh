#!/usr/bin/env bash
set -euo pipefail

# Proposta 04: Experimento controlado 3 — CNN Proposta completa (profundidade + filtros + BN + Residual + GAP)
# Uso: bash scripts/04_proposta_profunda_residual.sh [--epocas 10] [--avaliar-teste] [--forcar-treino] [--model-url URL]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
EXP_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"

# Opcional: URL direta para baixar best_model.pt caso já tenha sido hospedado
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
  --ativacao relu \
  --batch-norm \
  --residual \
  --gap \
  --dropout-conv 0.1 \
  --dropout-fc 0.3 \
  --fc-dims 128 \
  --otimizador adam \
  --lr 1e-3 \
  --scheduler cosine \
  --epocas 30 \
  "${URL_ARGS[@]}" \
  "$@"
