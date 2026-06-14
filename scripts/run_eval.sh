#!/usr/bin/env bash
# run the eval harness against a checkpoint and dump tables to results/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CKPT="${CKPT:-${REPO_ROOT}/checkpoints/sft}"
HOLDOUT="${HOLDOUT:-${REPO_ROOT}/data/eval_holdout}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
TAG="${TAG:-$(basename "${CKPT}")}"

mkdir -p "${RESULTS_DIR}"

python -m evaluation.eval_harness \
  --checkpoint "${CKPT}" \
  --holdout "${HOLDOUT}" \
  --results_dir "${RESULTS_DIR}" \
  --tag "${TAG}" \
  "$@"
