#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU LIBERO-10 evaluation for OpenVLA-OFT.
# Default behavior:
#   1) Evaluate the downloaded full OpenVLA-OFT checkpoint directly.
#   2) Shard the 10 x 50 LIBERO-10 episodes across 8 GPUs.
#   3) Aggregate JSONL episode logs into summary CSV/JSON/Markdown files.
#
# Quick smoke test:
#   SMOKE=1 bash eval_openvla_oft_libero10_8gpu_remerge.sh
# Full run:
#   bash eval_openvla_oft_libero10_8gpu_remerge.sh
# Common overrides:
#   GPUS=0,1,2,3 NUM_WORKERS=4 bash eval_openvla_oft_libero10_8gpu_remerge.sh
#   MERGE_ON_DEVICE=1 FORCE_REMERGE=1 bash eval_openvla_oft_libero10_8gpu_remerge.sh
#   EVAL_CHECKPOINT=/path/to/merged bash eval_openvla_oft_libero10_8gpu_remerge.sh
#   HF_ENDPOINT=https://hf-mirror.com bash eval_openvla_oft_libero10_8gpu_remerge.sh
#   DRY_RUN=1 bash eval_openvla_oft_libero10_8gpu_remerge.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"

MODEL_NAME="${MODEL_NAME:-openvla-oft}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
OPENVLA_OFT_TRANSFORMERS_ROOT="${OPENVLA_OFT_TRANSFORMERS_ROOT:-${BENCH_ROOT}/tmp/transformers-openvla-oft}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${BENCH_ROOT}/weights/openvla-oft/openvla-7b-oft-finetuned-libero-10}"
MERGED_CHECKPOINT="${MERGED_CHECKPOINT:-${BENCH_ROOT}/weights/openvla-oft/openvla-7b-oft-finetuned-libero-10-merged-blackwell}"
BASE_REPO_ID="${BASE_REPO_ID:-openvla/openvla-7b}"
BASE_CHECKPOINT_DIR="${BASE_CHECKPOINT_DIR:-${BENCH_ROOT}/weights/openvla/openvla-7b}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${BASE_CHECKPOINT_DIR}}"
EVAL_CHECKPOINT="${EVAL_CHECKPOINT:-}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUM_WORKERS="${NUM_WORKERS:-8}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SEED="${SEED:-7}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-10}"
ENV_IMG_RES="${ENV_IMG_RES:-256}"
NUM_OPEN_LOOP_STEPS="${NUM_OPEN_LOOP_STEPS:-8}"
NUM_IMAGES_IN_INPUT="${NUM_IMAGES_IN_INPUT:-2}"
LORA_RANK="${LORA_RANK:-32}"
CPU_THREADS_PER_WORKER="${CPU_THREADS_PER_WORKER:-8}"
LOAD_STAGGER_SECONDS="${LOAD_STAGGER_SECONDS:-10}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/colugo/bin/python}"

MERGE_ON_DEVICE="${MERGE_ON_DEVICE:-0}"
FORCE_REMERGE="${FORCE_REMERGE:-0}"
DOWNLOAD_BASE_MODEL="${DOWNLOAD_BASE_MODEL:-1}"
MERGE_SANITY_CHECK="${MERGE_SANITY_CHECK:-1}"
USE_SOURCE_ON_MERGE_MISMATCH="${USE_SOURCE_ON_MERGE_MISMATCH:-1}"
MERGE_MATCH_MAX_DIFF="${MERGE_MATCH_MAX_DIFF:-0.005}"
MERGE_GPU="${MERGE_GPU:-}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
OVERWRITE_LOGS="${OVERWRITE_LOGS:-0}"

CENTER_CROP="${CENTER_CROP:-1}"
USE_PROPRIO="${USE_PROPRIO:-1}"
USE_L1_REGRESSION="${USE_L1_REGRESSION:-1}"
USE_DIFFUSION="${USE_DIFFUSION:-0}"
USE_FILM="${USE_FILM:-0}"
LOAD_IN_8BIT="${LOAD_IN_8BIT:-0}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"

TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
if [[ "${SMOKE}" == "1" ]]; then
  MODE="smoke"
  NUM_TRIALS_PER_TASK="${SMOKE_TRIALS:-1}"
  NUM_WORKERS="${SMOKE_WORKERS:-1}"
  LOAD_STAGGER_SECONDS="${SMOKE_LOAD_STAGGER_SECONDS:-0}"
else
  MODE="run"
fi
RUN_DIR="${RUN_DIR:-${BENCH_ROOT}/runs/openvla-oft-libero10-${MODE}-${TIMESTAMP}}"
WORKER_LOG_DIR="${RUN_DIR}/logs/${MODEL_NAME}"
RESULTS_DIR="${RUN_DIR}/results"

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
if [[ "${#GPU_ARRAY[@]}" -eq 0 || -z "${GPU_ARRAY[0]}" ]]; then
  echo "No GPUs configured. Set GPUS=0,1,..." >&2
  exit 2
fi
if [[ -z "${MERGE_GPU}" ]]; then
  MERGE_GPU="${GPU_ARRAY[0]}"
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found or not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -d "${OPENVLA_OFT_ROOT}" ]]; then
  echo "OPENVLA_OFT_ROOT does not exist: ${OPENVLA_OFT_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${LIBERO_ROOT}" ]]; then
  echo "LIBERO_ROOT does not exist: ${LIBERO_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${SOURCE_CHECKPOINT}" ]]; then
  echo "SOURCE_CHECKPOINT does not exist: ${SOURCE_CHECKPOINT}" >&2
  exit 2
fi

ensure_openvla_oft_transformers() {
  if [[ ! -f "${OPENVLA_OFT_TRANSFORMERS_ROOT}/src/transformers/models/llama/modeling_llama.py" ]]; then
    mkdir -p "$(dirname "${OPENVLA_OFT_TRANSFORMERS_ROOT}")"
    git clone --depth 1 https://github.com/moojink/transformers-openvla-oft.git "${OPENVLA_OFT_TRANSFORMERS_ROOT}"
  fi
}

stage_support_files() {
  local src="$1"
  local dst="$2"
  "${PYTHON_BIN}" - "$src" "$dst" <<'PY'
import glob
import os
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)

required = [
    "lora_adapter",
    "dataset_statistics.json",
    "action_head--150000_checkpoint.pt",
    "proprio_projector--150000_checkpoint.pt",
]
missing = [name for name in required if not os.path.exists(os.path.join(src, name))]
if missing:
    raise SystemExit(f"Source checkpoint is missing required files: {missing}")

# Files needed by AutoProcessor/AutoTokenizer and by local OpenVLA remote-code loading.
copy_names = [
    ".gitattributes",
    "README.md",
    "added_tokens.json",
    "config.json",
    "configuration_prismatic.py",
    "dataset_statistics.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_prismatic.py",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
]
for name in copy_names:
    source = os.path.join(src, name)
    target = os.path.join(dst, name)
    if os.path.isfile(source):
        shutil.copy2(source, target)

for pattern in [
    "action_head--*_checkpoint.pt",
    "proprio_projector--*_checkpoint.pt",
    "noisy_action_projector--*_checkpoint.pt",
    "vision_backbone--*_checkpoint.pt",
]:
    for source in glob.glob(os.path.join(src, pattern)):
        shutil.copy2(source, os.path.join(dst, os.path.basename(source)))

adapter_src = os.path.join(src, "lora_adapter")
adapter_dst = os.path.join(dst, "lora_adapter")
if os.path.lexists(adapter_dst):
    if os.path.realpath(adapter_dst) != os.path.realpath(adapter_src):
        raise SystemExit(
            f"Refusing to replace existing lora_adapter with a different target: {adapter_dst}"
        )
else:
    os.symlink(adapter_src, adapter_dst, target_is_directory=True)
PY
}

checkpoint_has_merged_weights() {
  local ckpt="$1"
  [[ -f "${ckpt}/config.json" ]] || return 1
  [[ -f "${ckpt}/dataset_statistics.json" ]] || return 1
  compgen -G "${ckpt}/action_head--*_checkpoint.pt" >/dev/null || return 1
  compgen -G "${ckpt}/proprio_projector--*_checkpoint.pt" >/dev/null || return 1
  [[ -f "${ckpt}/model.safetensors.index.json" || -f "${ckpt}/model.safetensors" || -f "${ckpt}/pytorch_model.bin.index.json" || -f "${ckpt}/pytorch_model.bin" ]]
}

base_checkpoint_complete() {
  local ckpt="$1"
  [[ -f "${ckpt}/config.json" ]] || return 1
  compgen -G "${ckpt}/model-*.safetensors" >/dev/null && return 0
  compgen -G "${ckpt}/pytorch_model-*.bin" >/dev/null && return 0
  [[ -f "${ckpt}/model.safetensors" || -f "${ckpt}/pytorch_model.bin" ]] && return 0
  return 1
}

download_base_checkpoint_if_needed() {
  # Download the base OpenVLA model as a normal local directory so LoRA merging
  # never has to fetch the base weights from the default Hugging Face endpoint.
  if [[ "${BASE_CHECKPOINT}" != "${BASE_CHECKPOINT_DIR}" && "${BASE_CHECKPOINT}" != "${BASE_REPO_ID}" ]]; then
    echo "Using user-provided BASE_CHECKPOINT: ${BASE_CHECKPOINT}"
    return 0
  fi

  BASE_CHECKPOINT="${BASE_CHECKPOINT_DIR}"
  if base_checkpoint_complete "${BASE_CHECKPOINT_DIR}"; then
    echo "Base checkpoint already exists: ${BASE_CHECKPOINT_DIR}"
    return 0
  fi

  if [[ "${DOWNLOAD_BASE_MODEL}" != "1" ]]; then
    echo "Base checkpoint is missing: ${BASE_CHECKPOINT_DIR}" >&2
    echo "Set DOWNLOAD_BASE_MODEL=1 or BASE_CHECKPOINT=/path/to/local/openvla-7b." >&2
    return 2
  fi

  mkdir -p "${BASE_CHECKPOINT_DIR}"
  echo "Downloading ${BASE_REPO_ID} from ${HF_ENDPOINT} to ${BASE_CHECKPOINT_DIR}"
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    HF_ENDPOINT="${HF_ENDPOINT}" \
    HF_HOME="${HF_HOME}" \
    HF_HUB_CACHE="${HF_HUB_CACHE}" \
    HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}" \
    TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
    "${PYTHON_BIN}" - "${BASE_REPO_ID}" "${BASE_CHECKPOINT_DIR}" <<'PY'
import os
import sys

from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
kwargs = dict(
    repo_id=repo_id,
    local_dir=local_dir,
    resume_download=True,
)
try:
    path = snapshot_download(local_dir_use_symlinks=False, **kwargs)
except TypeError:
    path = snapshot_download(**kwargs)
print(f"Downloaded {repo_id} to {path}")
PY

  if ! base_checkpoint_complete "${BASE_CHECKPOINT_DIR}"; then
    echo "Download finished, but no model weight shards were found in ${BASE_CHECKPOINT_DIR}" >&2
    return 2
  fi
}

check_merged_matches_source() {
  local src="$1"
  local merged="$2"
  if [[ "${MERGE_SANITY_CHECK}" != "1" ]]; then
    return 0
  fi
  "${PYTHON_BIN}" - "$src" "$merged" "$MERGE_MATCH_MAX_DIFF" <<'PY'
import json
import os
import sys

from safetensors import safe_open

src, merged, max_allowed = sys.argv[1], sys.argv[2], float(sys.argv[3])
keys = [
    "language_model.model.layers.0.self_attn.q_proj.weight",
    "language_model.model.layers.0.mlp.gate_proj.weight",
    "projector.fc1.weight",
]

def has_full_weights(root):
    return os.path.exists(os.path.join(root, "model.safetensors.index.json"))

def load_tensor(root, key):
    with open(os.path.join(root, "model.safetensors.index.json"), "r") as f:
        weight_map = json.load(f)["weight_map"]
    filename = weight_map[key]
    with safe_open(os.path.join(root, filename), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float()

if not has_full_weights(src) or not has_full_weights(merged):
    print("Merge sanity check skipped: full source or merged safetensors are missing.")
    raise SystemExit(0)

bad = []
for key in keys:
    a = load_tensor(src, key)
    b = load_tensor(merged, key)
    max_diff = float((a - b).abs().max())
    print(f"Merge sanity check: {key} max_abs_diff={max_diff:.6f}")
    if max_diff > max_allowed:
        bad.append((key, max_diff))

if bad:
    print(
        f"Merge sanity check failed: max_abs_diff exceeded {max_allowed}. "
        "The re-merged model does not match the downloaded full checkpoint."
    )
    raise SystemExit(1)
PY
}

sync_checkpoint_logic() {
  local ckpt="$1"
  (
    cd "${OPENVLA_OFT_ROOT}"
    "${PYTHON_BIN}" - "$ckpt" <<'PY'
import sys
from experiments.robot.openvla_utils import check_model_logic_mismatch, update_auto_map

checkpoint = sys.argv[1]
update_auto_map(checkpoint)
check_model_logic_mismatch(checkpoint)
print(f"Prepared OpenVLA-OFT checkpoint logic at: {checkpoint}")
PY
  )
}

merge_on_current_machine() {
  ensure_openvla_oft_transformers
  stage_support_files "${SOURCE_CHECKPOINT}" "${MERGED_CHECKPOINT}"

  if [[ "${FORCE_REMERGE}" != "1" ]] && checkpoint_has_merged_weights "${MERGED_CHECKPOINT}"; then
    echo "Merged checkpoint already exists: ${MERGED_CHECKPOINT}"
    sync_checkpoint_logic "${MERGED_CHECKPOINT}"
    if ! check_merged_matches_source "${SOURCE_CHECKPOINT}" "${MERGED_CHECKPOINT}"; then
      if [[ "${USE_SOURCE_ON_MERGE_MISMATCH}" == "1" ]]; then
        echo "Using source checkpoint instead because merged checkpoint failed sanity check."
        EVAL_CHECKPOINT="${SOURCE_CHECKPOINT}"
        sync_checkpoint_logic "${SOURCE_CHECKPOINT}"
        return 0
      fi
      return 2
    fi
    return 0
  fi

  download_base_checkpoint_if_needed

  echo "Merging LoRA adapter on GPU ${MERGE_GPU}"
  echo "  base:     ${BASE_CHECKPOINT}"
  echo "  adapter:  ${SOURCE_CHECKPOINT}/lora_adapter"
  echo "  output:   ${MERGED_CHECKPOINT}"

  (
    cd "${OPENVLA_OFT_ROOT}"
    CUDA_VISIBLE_DEVICES="${MERGE_GPU}" \
    MUJOCO_EGL_DEVICE_ID="${MERGE_GPU}" \
    "${PYTHON_BIN}" vla-scripts/merge_lora_weights_and_save.py \
      --base_checkpoint "${BASE_CHECKPOINT}" \
      --lora_finetuned_checkpoint_dir "${MERGED_CHECKPOINT}"
  )

  # save_pretrained() may overwrite config/model code files, so restage and sync once after the merge.
  stage_support_files "${SOURCE_CHECKPOINT}" "${MERGED_CHECKPOINT}"
  sync_checkpoint_logic "${MERGED_CHECKPOINT}"
  if ! check_merged_matches_source "${SOURCE_CHECKPOINT}" "${MERGED_CHECKPOINT}"; then
    if [[ "${USE_SOURCE_ON_MERGE_MISMATCH}" == "1" ]]; then
      echo "Using source checkpoint instead because merged checkpoint failed sanity check."
      EVAL_CHECKPOINT="${SOURCE_CHECKPOINT}"
      sync_checkpoint_logic "${SOURCE_CHECKPOINT}"
      return 0
    fi
    return 2
  fi
}

build_extra_args() {
  EXTRA_ARGS=()
  [[ "${CENTER_CROP}" == "0" ]] && EXTRA_ARGS+=(--no-center-crop)
  [[ "${USE_PROPRIO}" == "0" ]] && EXTRA_ARGS+=(--no-use-proprio)
  [[ "${USE_L1_REGRESSION}" == "0" ]] && EXTRA_ARGS+=(--no-use-l1-regression)
  [[ "${USE_DIFFUSION}" == "1" ]] && EXTRA_ARGS+=(--use-diffusion)
  [[ "${USE_FILM}" == "1" ]] && EXTRA_ARGS+=(--use-film)
  [[ "${LOAD_IN_8BIT}" == "1" ]] && EXTRA_ARGS+=(--load-in-8bit)
  [[ "${LOAD_IN_4BIT}" == "1" ]] && EXTRA_ARGS+=(--load-in-4bit)
  return 0
}

worker_cmd() {
  local rank="$1"
  local gpu="$2"
  local jsonl="${WORKER_LOG_DIR}/run_shard_${rank}.jsonl"

  printf '%q ' \
    "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_openvla_oft_jsonl.py" \
    --repo-root "${OPENVLA_OFT_ROOT}" \
    --model-name "${MODEL_NAME}" \
    --pretrained-checkpoint "${EVAL_CHECKPOINT}" \
    --task-suite-name "${TASK_SUITE}" \
    --num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
    --num-steps-wait "${NUM_STEPS_WAIT}" \
    --env-img-res "${ENV_IMG_RES}" \
    --num-open-loop-steps "${NUM_OPEN_LOOP_STEPS}" \
    --num-images-in-input "${NUM_IMAGES_IN_INPUT}" \
    --lora-rank "${LORA_RANK}" \
    --seed "${SEED}" \
    --shard-rank "${rank}" \
    --num-shards "${NUM_WORKERS}" \
    --jsonl-log "${jsonl}" \
    "${EXTRA_ARGS[@]}"
}

run_worker() {
  local rank="$1"
  local gpu="$2"
  local jsonl="${WORKER_LOG_DIR}/run_shard_${rank}.jsonl"
  local stdout_log="${WORKER_LOG_DIR}/run_shard_${rank}.log"
  local hf_modules_cache="${RUN_DIR}/hf_modules_cache_${rank}"

  mkdir -p "${WORKER_LOG_DIR}" "${hf_modules_cache}"
  if [[ "${OVERWRITE_LOGS}" != "1" && ( -e "${jsonl}" || -e "${stdout_log}" ) ]]; then
    echo "Existing worker logs found for shard ${rank}; set OVERWRITE_LOGS=1 or choose a new RUN_DIR." >&2
    return 2
  fi

  (
    cd "${OPENVLA_OFT_ROOT}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export MUJOCO_EGL_DEVICE_ID="${gpu}"
    export HF_MODULES_CACHE="${hf_modules_cache}"
    export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
    export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_openvla_oft_jsonl.py" \
      --repo-root "${OPENVLA_OFT_ROOT}" \
      --model-name "${MODEL_NAME}" \
      --pretrained-checkpoint "${EVAL_CHECKPOINT}" \
      --task-suite-name "${TASK_SUITE}" \
      --num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
      --num-steps-wait "${NUM_STEPS_WAIT}" \
      --env-img-res "${ENV_IMG_RES}" \
      --num-open-loop-steps "${NUM_OPEN_LOOP_STEPS}" \
      --num-images-in-input "${NUM_IMAGES_IN_INPUT}" \
      --lora-rank "${LORA_RANK}" \
      --seed "${SEED}" \
      --shard-rank "${rank}" \
      --num-shards "${NUM_WORKERS}" \
      --jsonl-log "${jsonl}" \
      "${EXTRA_ARGS[@]}"
  ) >"${stdout_log}" 2>&1
}

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
export PYTHONPATH="${OPENVLA_OFT_TRANSFORMERS_ROOT}/src:${OPENVLA_OFT_ROOT}:${LIBERO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${BENCH_ROOT}/weights/hf_cache}"

if [[ -z "${EVAL_CHECKPOINT}" ]]; then
  if [[ "${MERGE_ON_DEVICE}" == "1" ]]; then
    EVAL_CHECKPOINT="${MERGED_CHECKPOINT}"
  else
    EVAL_CHECKPOINT="${SOURCE_CHECKPOINT}"
  fi
fi

build_extra_args

cat <<EOF2
OpenVLA-OFT LIBERO-10 evaluation
  mode:                ${MODE}
  source checkpoint:   ${SOURCE_CHECKPOINT}
  eval checkpoint:     ${EVAL_CHECKPOINT}
  merge on device:     ${MERGE_ON_DEVICE} (force=${FORCE_REMERGE}, base=${BASE_CHECKPOINT}, gpu=${MERGE_GPU})
  base repo/local dir:  ${BASE_REPO_ID} -> ${BASE_CHECKPOINT_DIR}
  HF endpoint:         ${HF_ENDPOINT}
  task suite:          ${TASK_SUITE}
  trials/task:         ${NUM_TRIALS_PER_TASK}
  seed:                ${SEED}
  gpus:                ${GPUS}
  workers:             ${NUM_WORKERS}
  run dir:             ${RUN_DIR}
  python:              ${PYTHON_BIN}
  LIBERO_CONFIG_PATH:  ${LIBERO_CONFIG_PATH}
EOF2

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1, not merging or launching evaluation. Planned worker commands:"
  for rank in $(seq 0 $((NUM_WORKERS - 1))); do
    gpu="${GPU_ARRAY[$((rank % ${#GPU_ARRAY[@]}))]}"
    echo "# shard=${rank} gpu=${gpu}"
    worker_cmd "${rank}" "${gpu}"
    printf '\n'
  done
  exit 0
fi

ensure_openvla_oft_transformers
mkdir -p "${WORKER_LOG_DIR}" "${RESULTS_DIR}"

if [[ "${MERGE_ON_DEVICE}" == "1" && "${EVAL_CHECKPOINT}" == "${MERGED_CHECKPOINT}" ]]; then
  merge_on_current_machine
else
  sync_checkpoint_logic "${EVAL_CHECKPOINT}"
fi

pids=()
for rank in $(seq 0 $((NUM_WORKERS - 1))); do
  gpu="${GPU_ARRAY[$((rank % ${#GPU_ARRAY[@]}))]}"
  echo "Launching shard ${rank}/${NUM_WORKERS} on GPU ${gpu}"
  run_worker "${rank}" "${gpu}" &
  pids+=("$!")
  if [[ "${LOAD_STAGGER_SECONDS}" != "0" && "${rank}" -lt $((NUM_WORKERS - 1)) ]]; then
    sleep "${LOAD_STAGGER_SECONDS}"
  fi
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ "${status}" != "0" ]]; then
  echo "One or more shards failed. Inspect logs in: ${WORKER_LOG_DIR}" >&2
  exit "${status}"
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_results.py" \
  --logs-dir "${RUN_DIR}/logs" \
  --out-dir "${RESULTS_DIR}" \
  --expected-models "${MODEL_NAME}" \
  --expected-tasks 10 \
  --expected-trials-per-task "${NUM_TRIALS_PER_TASK}"

echo "Done. Results:"
echo "  summary:      ${RESULTS_DIR}/libero10_summary.csv"
echo "  task scores:  ${RESULTS_DIR}/libero10_task_scores.csv"
echo "  episodes:     ${RESULTS_DIR}/libero10_results.json"
echo "  markdown:     ${RESULTS_DIR}/libero10_summary.md"
if [[ -f "${RESULTS_DIR}/libero10_summary.md" ]]; then
  cat "${RESULTS_DIR}/libero10_summary.md"
fi
