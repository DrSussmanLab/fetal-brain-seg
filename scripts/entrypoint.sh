#!/bin/bash
set -euo pipefail

# Load user .env if mounted (optional; docker-compose can pass env vars directly)
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

export nnUNet_raw="${NNUNET_RAW:-/data/nnUNet_raw}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED:-/data/nnUNet_preprocessed}"
export nnUNet_results="${NNUNET_RESULTS:-/data/nnUNet_results}"

cd "${PROJECT_ROOT}"

validate_model_folder() {
  local label="$1"
  local path="$2"
  local checkpoint="${CHECKPOINT_NAME:-checkpoint_final.pth}"

  if [[ ! -d "${path}" ]]; then
    echo "ERROR: ${label} model folder not found: ${path}" >&2
    echo "Expected pre-trained weights baked into the image at /models/head and /models/brain." >&2
    return 1
  fi
  if [[ ! -f "${path}/dataset.json" || ! -f "${path}/plans.json" ]]; then
    echo "ERROR: ${label} model folder is missing dataset.json or plans.json: ${path}" >&2
    echo "Expected an nnU-Net training output folder (see README Model Weights section)." >&2
    return 1
  fi
  local fold_dir
  fold_dir="$(find "${path}" -maxdepth 1 -type d -name 'fold_*' | head -n 1 || true)"
  if [[ -z "${fold_dir}" ]]; then
    echo "ERROR: ${label} model folder has no fold_* subdirectories: ${path}" >&2
    return 1
  fi
  if [[ ! -f "${fold_dir}/${checkpoint}" ]]; then
    echo "ERROR: ${label} model is missing checkpoint ${fold_dir}/${checkpoint}" >&2
    echo "Mount fold_*/checkpoint_final.pth (or pass --head-checkpoint / --brain-checkpoint)." >&2
    return 1
  fi
}

case "${1:-pipeline}" in
  pipeline)
    shift

    head_model="${HEAD_MODEL_PATH:-/models/head}"
    brain_model="${BRAIN_MODEL_PATH:-/models/brain}"
    input_dir="${INFERENCE_INPUT_DIR:-/data/input}"
    output_dir="${OUTPUT_DIR:-/data/outputs}"

    # Apply container defaults when no CLI args are provided
    if [[ $# -eq 0 ]]; then
      set -- \
        --input "${input_dir}" \
        --output "${output_dir}" \
        --head-model "${head_model}" \
        --brain-model "${brain_model}"
    fi

    # Only validate when default model paths are used and not overridden on CLI
    if [[ "$*" != *"--head-model"* ]]; then
      validate_model_folder "Head" "${head_model}"
    fi
    if [[ "$*" != *"--brain-model"* ]]; then
      validate_model_folder "Brain" "${brain_model}"
    fi

    exec python3 head_seg/entire_pipeline.py "$@"
    ;;
  shell)
    exec /bin/bash
    ;;
  *)
    exec "$@"
    ;;
esac
