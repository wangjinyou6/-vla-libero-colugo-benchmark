#!/usr/bin/env bash
set -euo pipefail

# 8-GPU LIBERO-10 evaluation for Colugo step-030000.
# Usage:
#   bash eval_libero10_step030000_8gpu.sh
# Optional overrides:
#   GPUS=0,1,2,3 OUTPUT_DIR=/path/to/out RESUME=1 bash eval_libero10_step030000_8gpu.sh
#   DRY_RUN=1 bash eval_libero10_step030000_8gpu.sh

COLUGO_ROOT="${COLUGO_ROOT:-/root/autodl-tmp/Colugo}"
LIBERO_ROOT="${LIBERO_ROOT:-/root/autodl-tmp/LIBERO}"
CACHE_RUN_DIR="${CACHE_RUN_DIR:-/root/autodl-tmp/colugo_eval_cache/colugo_pretrained_step030000_eval}"
CONFIG_SRC="${CONFIG_SRC:-/root/autodl-tmp/colugo_eval_cache/colugo_pretrained/config.json}"
LIBERO_STATS_SRC="${LIBERO_STATS_SRC:-/root/autodl-tmp/colugo_eval_cache/colugo_pretrained/dataset_statistics_libero.json}"
CHECKPOINT_SRC="${CHECKPOINT_SRC:-/root/autodl-fs/xyx_file/colugo_pretrained/step-030000-epoch-28-loss=0.0450.pt}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
TASK_IDS="${TASK_IDS:-0-9}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
UNNORM_KEY="${UNNORM_KEY:-libero_10_no_noops}"
SEED="${SEED:-7}"
ENV_IMG_RES="${ENV_IMG_RES:-256}"
OPEN_LOOP_STEPS="${OPEN_LOOP_STEPS:-8}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-10}"
CPU_THREADS_PER_WORKER="${CPU_THREADS_PER_WORKER:-8}"
LOAD_STAGGER_SECONDS="${LOAD_STAGGER_SECONDS:-60}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/colugo/bin/python}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-/root/autodl-fs/xyx_file/libero_eval}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-${LOCAL_LOG_DIR}/colugo_step030000_epoch28_libero10_50x10_8gpu_${TIMESTAMP}}"
COPY_CHECKPOINT_LOCAL="${COPY_CHECKPOINT_LOCAL:-1}"

safe_link() {
  local src="$1"
  local dst="$2"
  if [[ ! -e "$src" ]]; then
    echo "Missing source: $src" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$dst")"
  if [[ -e "$dst" || -L "$dst" ]]; then
    if [[ "$(readlink -f "$dst")" != "$(readlink -f "$src")" ]]; then
      echo "Refusing to overwrite existing path with different target: $dst" >&2
      echo "  existing -> $(readlink -f "$dst" || true)" >&2
      echo "  expected -> $(readlink -f "$src")" >&2
      exit 1
    fi
  else
    ln -s "$src" "$dst"
  fi
}

copy_with_progress() {
  local src="$1"
  local dst="$2"
  "$PYTHON_BIN" - "$src" "$dst" <<'PY'
from pathlib import Path
import os
import shutil
import sys
import time

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
tmp = dst.with_suffix(dst.suffix + ".tmp")
total = src.stat().st_size
copied = 0
last = time.time()
chunk = 128 * 1024 * 1024
with src.open("rb") as fsrc, tmp.open("wb") as fdst:
    while True:
        data = fsrc.read(chunk)
        if not data:
            break
        fdst.write(data)
        copied += len(data)
        now = time.time()
        if now - last >= 5 or copied == total:
            print(f"  copied {copied / 1024**3:.1f}/{total / 1024**3:.1f} GiB", flush=True)
            last = now
shutil.copystat(src, tmp)
os.replace(tmp, dst)
PY
}

prepare_checkpoint() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [[ "$COPY_CHECKPOINT_LOCAL" == "1" ]]; then
    local src_size dst_size
    src_size="$(stat -c '%s' "$src")"
    if [[ -f "$dst" && ! -L "$dst" ]]; then
      dst_size="$(stat -c '%s' "$dst")"
      if [[ "$dst_size" == "$src_size" ]]; then
        echo "Using existing local checkpoint copy: $dst"
        return 0
      fi
      echo "Existing local checkpoint has wrong size; recopying: $dst"
      rm -f "$dst"
    elif [[ -e "$dst" || -L "$dst" ]]; then
      echo "Replacing cached checkpoint symlink/path with local copy: $dst"
      rm -f "$dst"
    fi
    echo "Copying checkpoint to local disk first. This avoids 8 workers reading 31G from /autodl-fs at the same time."
    copy_with_progress "$src" "$dst"
  else
    safe_link "$src" "$dst"
  fi
}

cd "$COLUGO_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found or not executable: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN=/path/to/python or run after activating the colugo conda env." >&2
  exit 1
fi

# vla.load_vla() requires a run-dir layout: config.json, dataset_statistics.json,
# and checkpoints/<checkpoint>.pt. Put the large checkpoint on local disk by default.
CKPT_NAME="$(basename "$CHECKPOINT_SRC")"
SAFE_CHECKPOINT="${CACHE_RUN_DIR}/checkpoints/${CKPT_NAME}"
safe_link "$CONFIG_SRC" "${CACHE_RUN_DIR}/config.json"
safe_link "$LIBERO_STATS_SRC" "${CACHE_RUN_DIR}/dataset_statistics.json"
safe_link "$LIBERO_STATS_SRC" "${CACHE_RUN_DIR}/dataset_statistics_libero.json"
prepare_checkpoint "$CHECKPOINT_SRC" "$SAFE_CHECKPOINT"

mkdir -p "$OUTPUT_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$CPU_THREADS_PER_WORKER"
export MKL_NUM_THREADS="$CPU_THREADS_PER_WORKER"
export PYTHONPATH="${COLUGO_ROOT}:${LIBERO_ROOT}:${PYTHONPATH:-}"

EXTRA_ARGS=()
if [[ "${RESUME:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--resume)
fi
if [[ "${USE_BF16:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--use_bf16)
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  EXTRA_ARGS+=(--max_steps "$MAX_STEPS")
fi

cat <<EOF
Launching Colugo LIBERO-10 evaluation
  checkpoint:        $SAFE_CHECKPOINT -> $(readlink -f "$SAFE_CHECKPOINT")
  config:            ${CACHE_RUN_DIR}/config.json
  libero stats:      ${CACHE_RUN_DIR}/dataset_statistics_libero.json
  output_dir:        $OUTPUT_DIR
  gpus:              $GPUS
  tasks:             $TASK_SUITE task_ids=$TASK_IDS
  rollouts/task:     $NUM_TRIALS_PER_TASK
  save_videos:       none
EOF

CMD=(
  "$PYTHON_BIN" -u scripts/eval_libero_colugo.py
  --checkpoint "$SAFE_CHECKPOINT"
  --stats_path "${CACHE_RUN_DIR}/dataset_statistics_libero.json"
  --unnorm_key "$UNNORM_KEY"
  --colugo_root "$COLUGO_ROOT"
  --libero_root "$LIBERO_ROOT"
  --task_suite_name "$TASK_SUITE"
  --task_ids "$TASK_IDS"
  --num_trials_per_task "$NUM_TRIALS_PER_TASK"
  --gpus "$GPUS"
  --output_dir "$OUTPUT_DIR"
  --num_steps_wait "$NUM_STEPS_WAIT"
  --env_img_res "$ENV_IMG_RES"
  --open_loop_steps "$OPEN_LOOP_STEPS"
  --seed "$SEED"
  --action_model_type DiT-L
  --action_dim 7
  --Ta 16
  --save_videos none
  --load_stagger_seconds "$LOAD_STAGGER_SECONDS"
  --cpu_threads_per_worker "$CPU_THREADS_PER_WORKER"
  "${EXTRA_ARGS[@]}"
)

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not launching evaluation."
  exit 0
fi

"${CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/launcher.log"

echo "Done. Summary: ${OUTPUT_DIR}/summary.json"
echo "Per-task scores: ${OUTPUT_DIR}/task_scores.csv"
echo "Per-episode results: ${OUTPUT_DIR}/episodes.csv"
