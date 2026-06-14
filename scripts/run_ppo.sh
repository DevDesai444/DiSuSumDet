#!/usr/bin/env bash
# PPO actor training under FSDP + LoRA, with the trained RM as the scorer.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

NPROC="${NPROC:-4}"
ACTOR_INIT="${ACTOR_INIT:-${REPO_ROOT}/checkpoints/sft}"
REWARD_MODEL="${REWARD_MODEL:-${REPO_ROOT}/checkpoints/reward_model}"
PROMPT_DIR="${PROMPT_DIR:-${REPO_ROOT}/data/ppo_prompts}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/ppo}"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/ppo_config.yaml}"
FSDP_CONFIG="${FSDP_CONFIG:-${REPO_ROOT}/configs/fsdp_config.yaml}"

mkdir -p "${OUTPUT_DIR}"

# accelerate config is read by the training entrypoint; torchrun gives us the
# rendezvous and rank wiring across GPUs.
ACCELERATE_CONFIG_FILE="${FSDP_CONFIG}" \
torchrun --nproc_per_node="${NPROC}" --standalone \
  -m training.ppo_trainer \
    --actor_init "${ACTOR_INIT}" \
    --reward_model "${REWARD_MODEL}" \
    --prompt_dataset "${PROMPT_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --config "${CONFIG_FILE}" \
    "$@"
