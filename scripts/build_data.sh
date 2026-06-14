#!/usr/bin/env bash
# build the SFT dataset first; later pipeline stages call their own data prep.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SFT_OUT="${SFT_OUT:-${REPO_ROOT}/data/sft_dataset}"
HOLDOUT_OUT="${HOLDOUT_OUT:-${REPO_ROOT}/data/eval_holdout}"
N_TARGET="${N_TARGET:-50000}"
HOLDOUT_N="${HOLDOUT_N:-500}"

mkdir -p "${SFT_OUT}" "${HOLDOUT_OUT}"

python -m data_preparation.sft_data_pipeline \
  --output_dir "${SFT_OUT}" \
  --holdout_dir "${HOLDOUT_OUT}" \
  --target_size "${N_TARGET}" \
  --holdout_size "${HOLDOUT_N}"
