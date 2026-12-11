#!/usr/bin/env bash
# Fine-tune NVIDIA GR00T N1.7 (nvidia/GR00T-N1.7-3B) on JarvisLabs.ai
# Works with either a locally uploaded LeRobot dataset (DATASET_ROOT) or a Hugging Face Hub dataset.
set -euo pipefail

# ---- Configure these ----
LEROBOT_DIR="${LEROBOT_DIR:-/home/lerobot}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_bimanual_ep006}"
# Set DATASET_ROOT to your uploaded folder on JarvisLabs, OR set DATASET_ROOT="" to pull DATASET_REPO_ID from HF Hub:
DATASET_ROOT="${DATASET_ROOT:-/home/datasets/piper_bimanual_ep006}"

OUTPUT_DIR="${OUTPUT_DIR:-/home/outputs/groot_n17_piper_ep006}"
JOB_NAME="${JOB_NAME:-groot_n17_piper_ep006}"

# GPU batch size guidance (BF16, 3 cameras):
#   H100 / A100 80GB: BATCH_SIZE=32 or 64
#   L40S / A6000 48GB: BATCH_SIZE=16
#   RTX 4090 / A5000 24GB: BATCH_SIZE=4 or 8
BATCH_SIZE="${BATCH_SIZE:-16}"

# For a single-episode smoke test / overfit check, 2000-5000 steps is plenty.
# For multi-episode datasets (20-100+ episodes), use 20000-30000 steps.
STEPS="${STEPS:-3000}"
SAVE_FREQ="${SAVE_FREQ:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"

PUSH_TO_HUB="${PUSH_TO_HUB:-false}"
POLICY_REPO_ID="${POLICY_REPO_ID:-}"   # e.g. your-hf-user/piper_bimanual_groot_n17
WANDB_ENABLE="${WANDB_ENABLE:-false}"
# -------------------------

if [ -f "${LEROBOT_DIR}/.venv/bin/activate" ]; then
  source "${LEROBOT_DIR}/.venv/bin/activate"
fi

# Ensure HF cache lives on persistent /home storage on JarvisLabs
export HF_HOME="${HF_HOME:-/home/.cache/huggingface}"
mkdir -p "${HF_HOME}" "$(dirname "${OUTPUT_DIR}")"

DATASET_ARGS=(
  --dataset.repo_id="${DATASET_REPO_ID}"
  --dataset.video_backend=pyav
  --dataset.image_transforms.enable=true
)
if [ -n "${DATASET_ROOT}" ]; then
  if [ ! -d "${DATASET_ROOT}" ]; then
    echo "ERROR: DATASET_ROOT does not exist: ${DATASET_ROOT}" >&2
    exit 1
  fi
  DATASET_ARGS+=(--dataset.root="${DATASET_ROOT}")
fi

HUB_ARGS=(--policy.push_to_hub="${PUSH_TO_HUB}")
if [ "${PUSH_TO_HUB}" = "true" ]; then
  if [ -z "${POLICY_REPO_ID}" ]; then
    echo "ERROR: Set POLICY_REPO_ID=<your-hf-user>/<model-name> when PUSH_TO_HUB=true" >&2
    exit 1
  fi
  HUB_ARGS+=(--policy.repo_id="${POLICY_REPO_ID}")
fi

echo "=== Starting GR00T N1.7 fine-tuning ==="
echo "  Dataset repo_id : ${DATASET_REPO_ID}"
echo "  Dataset root    : ${DATASET_ROOT:-<HF Hub>}"
echo "  Batch size      : ${BATCH_SIZE}"
echo "  Steps           : ${STEPS}"
echo "  Output dir      : ${OUTPUT_DIR}"

lerobot-train \
  "${DATASET_ARGS[@]}" \
  --policy.type=groot \
  --policy.device=cuda \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.embodiment_tag=new_embodiment \
  --policy.chunk_size=16 \
  --policy.n_action_steps=16 \
  --policy.use_relative_actions=true \
  --policy.relative_exclude_joints='["gripper"]' \
  --policy.use_bf16=true \
  --policy.dtype=bfloat16 \
  "${HUB_ARGS[@]}" \
  --seed=42 \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_checkpoint=true \
  --save_freq="${SAVE_FREQ}" \
  --use_policy_training_preset=true \
  --env_eval_freq=0 \
  --eval_steps=0 \
  --log_freq=10 \
  --num_workers="${NUM_WORKERS}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --trackio.enable="${WANDB_ENABLE}" \
  --trackio.disable_artifact=true
