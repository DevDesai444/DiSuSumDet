#!/usr/bin/env bash
# end-to-end: build SFT data, SFT, eval, pref pairs, rejection sample, RM,
# RM validation, PPO prompt pool, PPO, final eval, regression report.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SCRIPTS="${REPO_ROOT}/scripts"
DATA="${REPO_ROOT}/data"
CKPT="${REPO_ROOT}/checkpoints"
RESULTS="${REPO_ROOT}/results"

mkdir -p "${DATA}" "${CKPT}" "${RESULTS}"

echo "[1/10] build SFT dataset + holdout"
bash "${SCRIPTS}/build_data.sh"

echo "[2/10] SFT training"
OUTPUT_DIR="${CKPT}/sft" \
DATA_DIR="${DATA}/sft_dataset" \
  bash "${SCRIPTS}/run_sft.sh"

echo "[3/10] eval after SFT"
CKPT="${CKPT}/sft" TAG="sft" \
  bash "${SCRIPTS}/run_eval.sh"

echo "[4/10] preference pair generation (8 completions per prompt, 4:1 rejection)"
python -m data_preparation.preference_pair_generation \
  --policy "${CKPT}/sft" \
  --prompt_source "${DATA}/sft_dataset" \
  --output_dir "${DATA}/preference_pairs" \
  --completions_per_prompt 8 \
  --rejection_ratio 4

echo "[5/10] rejection-sampled SFT bonus set"
python -m data_preparation.rejection_sampling \
  --candidates "${DATA}/preference_pairs" \
  --output_dir "${DATA}/rejection_sampled_sft"

echo "[6/10] reward model training"
PREF_DIR="${DATA}/preference_pairs" \
OUTPUT_DIR="${CKPT}/reward_model" \
  bash "${SCRIPTS}/run_reward_model.sh"

echo "[7/10] reward model validation"
python -m evaluation.reward_model_validation \
  --reward_model "${CKPT}/reward_model" \
  --preference_dataset "${DATA}/preference_pairs" \
  --results_dir "${RESULTS}"

echo "[8/10] PPO prompt pool (10K held out)"
python -m data_preparation.sft_data_pipeline \
  --emit_ppo_prompts \
  --output_dir "${DATA}/ppo_prompts" \
  --target_size 10000

echo "[9/10] PPO training"
ACTOR_INIT="${CKPT}/sft" \
REWARD_MODEL="${CKPT}/reward_model" \
PROMPT_DIR="${DATA}/ppo_prompts" \
OUTPUT_DIR="${CKPT}/ppo" \
  bash "${SCRIPTS}/run_ppo.sh"

echo "[10/10] eval after PPO + regression report"
CKPT="${CKPT}/ppo" TAG="ppo" \
  bash "${SCRIPTS}/run_eval.sh"

python -m evaluation.regression_tests \
  --results_dir "${RESULTS}" \
  --baseline_tag sft \
  --candidate_tag ppo

python -c "from evaluation.report_generator import write_regression_table; \
write_regression_table('${RESULTS}')"

echo "pipeline done."
