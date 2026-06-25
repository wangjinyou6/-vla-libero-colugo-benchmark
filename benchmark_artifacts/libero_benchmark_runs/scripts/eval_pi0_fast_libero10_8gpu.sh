#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU LIBERO-10 evaluation for the OpenPI pi0-FAST checkpoint.
#
# Defaults:
#   - checkpoint: /root/autodl-tmp/libero_benchmark_runs/weights/openpi_cache/openpi-assets/checkpoints/pi0_fast_libero
#   - suite:      libero_10
#   - workload:   10 tasks x 50 episodes, sharded across 8 GPUs
#
# Usage:
#   bash eval_pi0_fast_libero10_8gpu.sh
#   SMOKE=1 bash eval_pi0_fast_libero10_8gpu.sh
#   TASK_IDS=0 SMOKE=1 SKIP_AGGREGATE=1 bash eval_pi0_fast_libero10_8gpu.sh
#   GPUS=0,1,2,3 NUM_WORKERS=4 bash eval_pi0_fast_libero10_8gpu.sh
#   DRY_RUN=1 bash eval_pi0_fast_libero10_8gpu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"

MODEL_NAME="${MODEL_NAME:-pi0-fast}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
TASK_IDS="${TASK_IDS:-}"
POLICY_CONFIG="${POLICY_CONFIG:-pi0_fast_libero}"
POLICY_DIR="${POLICY_DIR:-${BENCH_ROOT}/weights/openpi_cache/openpi-assets/checkpoints/pi0_fast_libero}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUM_WORKERS="${NUM_WORKERS:-8}"
GPU_OFFSET="${GPU_OFFSET:-0}"
PORT_BASE="${PORT_BASE:-18000}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SEED="${SEED:-7}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-10}"
ENV_RESOLUTION="${ENV_RESOLUTION:-256}"
RESIZE_SIZE="${RESIZE_SIZE:-224}"
REPLAN_STEPS="${REPLAN_STEPS:-5}"
ROTATE_IMAGES="${ROTATE_IMAGES:-1}"
ACTION_DEBUG_LIMIT="${ACTION_DEBUG_LIMIT:-3}"
LOAD_STAGGER_SECONDS="${LOAD_STAGGER_SECONDS:-10}"
CPU_THREADS_PER_WORKER="${CPU_THREADS_PER_WORKER:-8}"

OPENPI_ENV="${OPENPI_ENV:-${BENCH_ROOT}/envs/openpi_eval_venv}"
SERVER_PYTHON="${SERVER_PYTHON:-${OPENPI_ENV}/bin/python}"
CLIENT_PYTHON="${CLIENT_PYTHON:-/root/miniconda3/envs/colugo/bin/python}"

# Leave these empty by default. The pi0_fast_libero OpenPI config already uses
# physical-intelligence/fast and max_token_len=180, which should match the checkpoint.
FAST_TOKENIZER_PATH="${FAST_TOKENIZER_PATH:-}"
MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-}"
DEFAULT_PROMPT="${DEFAULT_PROMPT:-}"

SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
OVERWRITE_LOGS="${OVERWRITE_LOGS:-0}"
SKIP_AGGREGATE="${SKIP_AGGREGATE:-0}"

TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
if [[ "${SMOKE}" == "1" ]]; then
  MODE="smoke"
  NUM_TRIALS_PER_TASK="${SMOKE_TRIALS:-1}"
  if [[ -n "${SMOKE_WORKERS:-}" ]]; then
    NUM_WORKERS="${SMOKE_WORKERS}"
  fi
  LOAD_STAGGER_SECONDS="${SMOKE_LOAD_STAGGER_SECONDS:-2}"
else
  MODE="run"
fi

RUN_DIR="${RUN_DIR:-${BENCH_ROOT}/runs/pi0-fast-libero10-${MODE}-${TIMESTAMP}}"
LOG_DIR="${RUN_DIR}/logs/${MODEL_NAME}"
RESULTS_DIR="${RUN_DIR}/results"

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
if [[ "${#GPU_ARRAY[@]}" -eq 0 || -z "${GPU_ARRAY[0]}" ]]; then
  echo "No GPUs configured. Set GPUS=0,1,..." >&2
  exit 2
fi
if [[ ! -x "${SERVER_PYTHON}" ]]; then
  echo "OpenPI server Python not found or not executable: ${SERVER_PYTHON}" >&2
  exit 2
fi
if [[ ! -x "${CLIENT_PYTHON}" ]]; then
  echo "LIBERO client Python not found or not executable: ${CLIENT_PYTHON}" >&2
  exit 2
fi
if [[ ! -d "${OPENPI_ROOT}" ]]; then
  echo "OPENPI_ROOT does not exist: ${OPENPI_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${LIBERO_ROOT}" ]]; then
  echo "LIBERO_ROOT does not exist: ${LIBERO_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${POLICY_DIR}/params" ]]; then
  echo "Policy params directory not found: ${POLICY_DIR}/params" >&2
  exit 2
fi
if [[ ! -d "${POLICY_DIR}/assets" ]]; then
  echo "Policy assets directory not found: ${POLICY_DIR}/assets" >&2
  exit 2
fi

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER}"

OPENPI_PYTHONPATH="${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"

build_server_cmd() {
  local port="$1"
  SERVER_CMD=("${SERVER_PYTHON}" "${SCRIPT_DIR}/serve_openpi_policy_custom.py" --port "${port}")
  if [[ -n "${DEFAULT_PROMPT}" ]]; then
    SERVER_CMD+=(--default-prompt "${DEFAULT_PROMPT}")
  fi
  if [[ -n "${FAST_TOKENIZER_PATH}" ]]; then
    SERVER_CMD+=(--fast-tokenizer-path "${FAST_TOKENIZER_PATH}")
  fi
  if [[ -n "${MAX_TOKEN_LEN}" ]]; then
    SERVER_CMD+=(--max-token-len "${MAX_TOKEN_LEN}")
  fi
  SERVER_CMD+=(policy:checkpoint --policy.config "${POLICY_CONFIG}" --policy.dir "${POLICY_DIR}")
}

build_client_cmd() {
  local rank="$1"
  local port="$2"
  local jsonl="${LOG_DIR}/run_shard_${rank}.jsonl"
  CLIENT_CMD=(
    "${CLIENT_PYTHON}" "${SCRIPT_DIR}/eval_openpi_client_jsonl.py"
    --openpi-root "${OPENPI_ROOT}"
    --model-name "${MODEL_NAME}"
    --host 127.0.0.1
    --port "${port}"
    --env-resolution "${ENV_RESOLUTION}"
    --resize-size "${RESIZE_SIZE}"
    --task-suite-name "${TASK_SUITE}"
    --num-trials-per-task "${NUM_TRIALS_PER_TASK}"
    --num-steps-wait "${NUM_STEPS_WAIT}"
    --replan-steps "${REPLAN_STEPS}"
    --action-debug-jsonl "${LOG_DIR}/action_debug_${rank}.jsonl"
    --action-debug-limit "${ACTION_DEBUG_LIMIT}"
    --seed "${SEED}"
    --shard-rank "${rank}"
    --num-shards "${NUM_WORKERS}"
    --jsonl-log "${jsonl}"
  )
  if [[ -n "${TASK_IDS}" ]]; then
    CLIENT_CMD+=(--task-ids "${TASK_IDS}")
  fi
  if [[ "${ROTATE_IMAGES}" == "1" ]]; then
    CLIENT_CMD+=(--rotate-images)
  else
    CLIENT_CMD+=(--no-rotate-images)
  fi
}

print_cmd() {
  printf ' %q' "$@"
  printf '\n'
}

run_worker() {
  local rank="$1"
  local gpu="$2"
  local port="$3"
  local server_log="${LOG_DIR}/run_server_${rank}.log"
  local client_log="${LOG_DIR}/run_shard_${rank}.log"
  local jsonl="${LOG_DIR}/run_shard_${rank}.jsonl"

  mkdir -p "${LOG_DIR}"
  if [[ "${OVERWRITE_LOGS}" != "1" && ( -e "${server_log}" || -e "${client_log}" || -e "${jsonl}" ) ]]; then
    echo "Existing logs found for shard ${rank}; set OVERWRITE_LOGS=1 or choose a new RUN_DIR." >&2
    return 2
  fi

  build_server_cmd "${port}"
  build_client_cmd "${rank}" "${port}"

  (
    set -euo pipefail

    (
      cd "${OPENPI_ROOT}"
      export PYTHONPATH="${OPENPI_PYTHONPATH}"
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE}"
      export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
      export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
      "${SERVER_CMD[@]}"
    ) >"${server_log}" 2>&1 &
    local server_pid=$!

    cleanup() {
      kill "${server_pid}" 2>/dev/null || true
      wait "${server_pid}" 2>/dev/null || true
    }
    trap cleanup EXIT

    (
      export PYTHONPATH="${LIBERO_ROOT}:${OPENPI_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export MUJOCO_EGL_DEVICE_ID="${gpu}"
      export MUJOCO_GL="${MUJOCO_GL}"
      export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM}"
      export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
      export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER}"
      "${CLIENT_CMD[@]}"
    ) >"${client_log}" 2>&1
  )
}

cat <<EOF
pi0-FAST LIBERO-10 evaluation
  mode:                ${MODE}
  policy config:       ${POLICY_CONFIG}
  policy dir:          ${POLICY_DIR}
  task suite:          ${TASK_SUITE}
  task ids:            ${TASK_IDS:-all}
  trials/task:         ${NUM_TRIALS_PER_TASK}
  seed:                ${SEED}
  gpus:                ${GPUS}
  workers:             ${NUM_WORKERS}
  ports:               ${PORT_BASE}..$((PORT_BASE + NUM_WORKERS - 1))
  env/resize/replan:   ${ENV_RESOLUTION}/${RESIZE_SIZE}/${REPLAN_STEPS}
  rotate images:       ${ROTATE_IMAGES}
  OpenPI python:       ${SERVER_PYTHON}
  LIBERO python:       ${CLIENT_PYTHON}
  run dir:             ${RUN_DIR}
EOF

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1, not launching evaluation. Planned commands:"
  for rank in $(seq 0 $((NUM_WORKERS - 1))); do
    gpu_index=$((GPU_OFFSET + (rank % ${#GPU_ARRAY[@]})))
    gpu="${GPU_ARRAY[$((gpu_index % ${#GPU_ARRAY[@]}))]}"
    port=$((PORT_BASE + rank))
    echo "# shard=${rank} gpu=${gpu} port=${port}"
    build_server_cmd "${port}"
    echo "server:"
    print_cmd "${SERVER_CMD[@]}"
    build_client_cmd "${rank}" "${port}"
    echo "client:"
    print_cmd "${CLIENT_CMD[@]}"
  done
  exit 0
fi

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

pids=()
for rank in $(seq 0 $((NUM_WORKERS - 1))); do
  gpu_index=$((GPU_OFFSET + (rank % ${#GPU_ARRAY[@]})))
  gpu="${GPU_ARRAY[$((gpu_index % ${#GPU_ARRAY[@]}))]}"
  port=$((PORT_BASE + rank))
  echo "Launching ${MODEL_NAME} shard ${rank}/${NUM_WORKERS} on GPU ${gpu}, port ${port}"
  run_worker "${rank}" "${gpu}" "${port}" &
  pids+=("$!")
  if [[ "${LOAD_STAGGER_SECONDS}" != "0" && "${rank}" -lt $((NUM_WORKERS - 1)) ]]; then
    sleep "${LOAD_STAGGER_SECONDS}"
  fi
done

cleanup_all() {
  for pid in "${pids[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup_all INT TERM

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
trap - INT TERM

if [[ "${status}" != "0" ]]; then
  echo "One or more shards failed. Inspect logs in: ${LOG_DIR}" >&2
  exit "${status}"
fi

if [[ "${SKIP_AGGREGATE}" != "1" ]]; then
  "${CLIENT_PYTHON}" "${SCRIPT_DIR}/aggregate_results.py" \
    --logs-dir "${RUN_DIR}/logs" \
    --out-dir "${RESULTS_DIR}" \
    --expected-models "${MODEL_NAME}" \
    --expected-tasks 10 \
    --expected-trials-per-task "${NUM_TRIALS_PER_TASK}"
fi

echo "Done. Results:"
echo "  summary:      ${RESULTS_DIR}/libero10_summary.csv"
echo "  task scores:  ${RESULTS_DIR}/libero10_task_scores.csv"
echo "  episodes:     ${RESULTS_DIR}/libero10_results.json"
echo "  markdown:     ${RESULTS_DIR}/libero10_summary.md"
if [[ -f "${RESULTS_DIR}/libero10_summary.md" ]]; then
  cat "${RESULTS_DIR}/libero10_summary.md"
fi
