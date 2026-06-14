#!/usr/bin/env bash
# launch SFT on Qwen2.5-3B-Instruct with LoRA, packing, completion-only masking.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

DISTRIBUTED="${DISTRIBUTED:-zero2}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-3B-Instruct}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/sft_dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/sft}"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/sft_config.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

case "${DISTRIBUTED}" in
  fsdp)
    LAUNCH_CFG="${REPO_ROOT}/configs/fsdp_config.yaml"
    LAUNCH_ARGS=(--config_file "${LAUNCH_CFG}")
    ;;
  zero2)
    LAUNCH_ARGS=(--deepspeed_config_file "${REPO_ROOT}/configs/deepspeed_zero2.json" \
                 --use_deepspeed --num_processes "${NUM_PROCESSES}")
    ;;
  *)
    echo "unknown DISTRIBUTED=${DISTRIBUTED} (use fsdp|zero2)" >&2
    exit 1
    ;;
esac

mkdir -p "${OUTPUT_DIR}"

accelerate launch "${LAUNCH_ARGS[@]}" \
  -m training.sft_trainer \
    --model_name_or_path "${MODEL_NAME}" \
    --dataset_path "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --config "${CONFIG_FILE}" \
    "$@"
