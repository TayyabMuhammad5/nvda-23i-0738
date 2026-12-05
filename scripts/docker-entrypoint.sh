#!/bin/sh
set -eu

EVIDENCE_DIR="${EVIDENCE_PATH:-/evidence}"
MODELS_DIR="${MODEL_DIR:-${EVIDENCE_DIR}/models}"

mkdir -p "${EVIDENCE_DIR}" "${MODELS_DIR}"
if [ ! -f "${MODELS_DIR}/model_manifest.json" ] && [ -d /app/bootstrap_models ]; then
    cp -n /app/bootstrap_models/* "${MODELS_DIR}/" || true
fi

if [ "${DATA_MODE:-offline}" = "offline" ] && [ ! -s "${EVIDENCE_DIR}/predictions.jsonl" ]; then
    python /app/scripts/seed_offline_prediction.py || true
fi

exec "$@"
