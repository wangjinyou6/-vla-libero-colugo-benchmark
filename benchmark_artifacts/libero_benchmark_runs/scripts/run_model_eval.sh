#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 MODEL [smoke|run]"
  exit 2
fi

MODEL="$1"
MODE="${2:-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

TASK_SUITE="${TASK_SUITE:-libero_10}"
TRIALS="${TRIALS:-50}"
SEED="${SEED:-7}"
NUM_GPUS="${NUM_GPUS:-8}"
GPU_COUNT="${GPU_COUNT:-$NUM_GPUS}"
NUM_WORKERS="${NUM_WORKERS:-$NUM_GPUS}"
GPU_OFFSET="${GPU_OFFSET:-0}"
PORT_OFFSET="${PORT_OFFSET:-0}"
CONDA_ENV="${CONDA_ENV:-colugo}"
OPENPI_ENV="${OPENPI_ENV:-/root/autodl-tmp/libero_benchmark_runs/envs/openpi_eval_venv}"
OVERWRITE_LOGS="${OVERWRITE_LOGS:-0}"
LOGS_DIR="${LOGS_DIR:-$BENCH_ROOT/logs}"
RESULTS_DIR="${RESULTS_DIR:-$BENCH_ROOT/results}"
OPENVLA_OFT_TRANSFORMERS_ROOT="${OPENVLA_OFT_TRANSFORMERS_ROOT:-$BENCH_ROOT/tmp/transformers-openvla-oft}"
OPENPI_FAST_TOKENIZER_PATH="${OPENPI_FAST_TOKENIZER_PATH:-jadechoghari/tokenizer-lib-mean}"
OPENPI_FAST_MAX_TOKEN_LEN="${OPENPI_FAST_MAX_TOKEN_LEN:-200}"
PI0_FAST_BACKEND="${PI0_FAST_BACKEND:-lerobot}"
PI0_FAST_LEROBOT_CHECKPOINT="${PI0_FAST_LEROBOT_CHECKPOINT:-lerobot/pi0fast-libero}"
PI0_FAST_ROTATE_IMAGES="${PI0_FAST_ROTATE_IMAGES:-0}"
PI0_FAST_REPLAN_STEPS="${PI0_FAST_REPLAN_STEPS:-10}"
PI0_FAST_RESIZE_SIZE="${PI0_FAST_RESIZE_SIZE:-256}"
PI0_FAST_ENV_RESOLUTION="${PI0_FAST_ENV_RESOLUTION:-360}"
OPENVLA_OFT_CHECKPOINT="${OPENVLA_OFT_CHECKPOINT:-$BENCH_ROOT/weights/openvla-oft/openvla-7b-oft-finetuned-libero-10}"

if [[ "$MODE" == "smoke" ]]; then
  TRIALS="${SMOKE_TRIALS:-1}"
  NUM_WORKERS=1
  GPU_COUNT=1
fi

RUN_DIR="$LOGS_DIR/$MODEL"
mkdir -p "$RUN_DIR"

ensure_openvla_oft_transformers() {
  if [[ ! -f "$OPENVLA_OFT_TRANSFORMERS_ROOT/src/transformers/models/llama/modeling_llama.py" ]]; then
    git clone --depth 1 https://github.com/moojink/transformers-openvla-oft.git "$OPENVLA_OFT_TRANSFORMERS_ROOT"
  fi
}

run_worker() {
  local rank="$1"
  local gpu="$2"
  local log="$RUN_DIR/${MODE}_shard_${rank}.jsonl"
  local stdout_log="$RUN_DIR/${MODE}_shard_${rank}.log"
  if [[ "$OVERWRITE_LOGS" == "1" ]]; then
    rm -f "$log"
  fi

  case "$MODEL" in
    openvla)
      CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/eval_openvla_jsonl.py" \
        --repo-root "$OPENVLA_ROOT" \
        --model-name "$MODEL" \
        --pretrained-checkpoint "$BENCH_ROOT/weights/openvla/openvla-7b-finetuned-libero-10" \
        --task-suite-name "$TASK_SUITE" \
        --num-trials-per-task "$TRIALS" \
        --seed "$SEED" \
        --shard-rank "$rank" \
        --num-shards "$NUM_WORKERS" \
        --jsonl-log "$log" \
        >"$stdout_log" 2>&1
      ;;
    openvla-oft)
      ensure_openvla_oft_transformers
      mkdir -p "$RUN_DIR/hf_modules_cache_${rank}"
      PYTHONPATH="$OPENVLA_OFT_TRANSFORMERS_ROOT/src:$OPENVLA_OFT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
      HF_MODULES_CACHE="$RUN_DIR/hf_modules_cache_${rank}" \
      CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/eval_openvla_oft_jsonl.py" \
        --repo-root "$OPENVLA_OFT_ROOT" \
        --model-name "$MODEL" \
        --pretrained-checkpoint "$OPENVLA_OFT_CHECKPOINT" \
        --task-suite-name "$TASK_SUITE" \
        --num-trials-per-task "$TRIALS" \
        --seed "$SEED" \
        --shard-rank "$rank" \
        --num-shards "$NUM_WORKERS" \
        --jsonl-log "$log" \
        >"$stdout_log" 2>&1
      ;;
    univla)
      CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/eval_univla_jsonl.py" \
        --repo-root "$UNIVLA_ROOT" \
        --model-name "$MODEL" \
        --pretrained-checkpoint "$BENCH_ROOT/weights/univla/univla-7b-224-sft-libero/univla-libero-10" \
        --action-decoder-path "$BENCH_ROOT/weights/univla/univla-7b-224-sft-libero/univla-libero-10/action_decoder.pt" \
        --task-suite-name "$TASK_SUITE" \
        --num-trials-per-task "$TRIALS" \
        --seed "$SEED" \
        --shard-rank "$rank" \
        --num-shards "$NUM_WORKERS" \
        --jsonl-log "$log" \
        >"$stdout_log" 2>&1
      ;;
    worldvla)
      CUDA_VISIBLE_DEVICES="$gpu" \
      MUJOCO_EGL_DEVICE_ID="$gpu" \
      conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/eval_worldvla_jsonl.py" \
        --repo-root "${WORLDVLA_ROOT:-/root/autodl-tmp/WorldVLA-official}" \
        --model-name "$MODEL" \
        --resume-path "$BENCH_ROOT/weights/rynnvla/RynnVLA-002/VLA_model_256/libero_10" \
        --tokenizer-path "$BENCH_ROOT/weights/worldvla/WorldVLA/base_model" \
        --his "${WORLDVLA_HIS:-his_2_third_view_wrist_w_state}" \
        --action-steps "${WORLDVLA_ACTION_STEPS:-10}" \
        --time-horizon "${WORLDVLA_TIME_HORIZON:-10}" \
        --max-seq-len "${WORLDVLA_MAX_SEQ_LEN:-8192}" \
        --task-suite-name "$TASK_SUITE" \
        --num-trials-per-task "$TRIALS" \
        --seed "$SEED" \
        --shard-rank "$rank" \
        --num-shards "$NUM_WORKERS" \
        --jsonl-log "$log" \
        >"$stdout_log" 2>&1
      ;;
    pi0|pi0-fast|pi0.5)
      case "$MODEL" in
        pi0)
          policy_config="pi0_libero"
          policy_dir="$BENCH_ROOT/weights/openpi_cache/openpi-assets/checkpoints/pi0_libero"
          server_script="scripts/serve_policy.py"
          server_args=(policy:checkpoint --policy.config "$policy_config" --policy.dir "$policy_dir")
          ;;
        pi0-fast)
          if [[ "$PI0_FAST_BACKEND" == "lerobot" ]]; then
            server_script="$SCRIPT_DIR/serve_lerobot_pi0fast.py"
            server_args=(
              --checkpoint "$PI0_FAST_LEROBOT_CHECKPOINT"
              --cache-dir "$BENCH_ROOT/weights/lerobot_cache"
              --device cuda
            )
          else
            policy_config="pi0_fast_libero"
            policy_dir="$BENCH_ROOT/weights/openpi_cache/openpi-assets/checkpoints/pi0_fast_libero"
            server_script="$SCRIPT_DIR/serve_openpi_policy_custom.py"
            server_args=(
              --fast-tokenizer-path "$OPENPI_FAST_TOKENIZER_PATH"
              --max-token-len "$OPENPI_FAST_MAX_TOKEN_LEN"
              policy:checkpoint
              --policy.config "$policy_config"
              --policy.dir "$policy_dir"
            )
          fi
          ;;
        pi0.5)
          policy_config="pi05_libero"
          policy_dir="$BENCH_ROOT/weights/openpi_cache/openpi-assets/checkpoints/pi05_libero"
          server_script="scripts/serve_policy.py"
          server_args=(policy:checkpoint --policy.config "$policy_config" --policy.dir "$policy_dir")
          ;;
      esac
      port=$((PORT_OFFSET + 18000 + rank))
      server_log="$RUN_DIR/${MODE}_server_${rank}.log"
      (
        cd "$OPENPI_ROOT"
        PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}" \
        CUDA_VISIBLE_DEVICES="$gpu" \
        UV_PROJECT_ENVIRONMENT="$OPENPI_ENV" \
        UV_CACHE_DIR="$UV_CACHE_DIR" \
        TMPDIR="$TMPDIR" \
        GIT_LFS_SKIP_SMUDGE=1 \
        "$OPENPI_ENV/bin/python" "$server_script" \
          --port "$port" \
          "${server_args[@]}"
      ) >"$server_log" 2>&1 &
      server_pid=$!
      trap 'kill "$server_pid" 2>/dev/null || true' RETURN
      CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/eval_openpi_client_jsonl.py" \
        --openpi-root "$OPENPI_ROOT" \
        --model-name "$MODEL" \
        --host 127.0.0.1 \
        --port "$port" \
        --env-resolution "${ENV_RESOLUTION:-$([[ "$MODEL" == "pi0-fast" ]] && echo "$PI0_FAST_ENV_RESOLUTION" || echo 256)}" \
        --resize-size "${RESIZE_SIZE:-$([[ "$MODEL" == "pi0-fast" ]] && echo "$PI0_FAST_RESIZE_SIZE" || echo 224)}" \
        --task-suite-name "$TASK_SUITE" \
        --num-trials-per-task "$TRIALS" \
        --replan-steps "${REPLAN_STEPS:-$([[ "$MODEL" == "pi0-fast" ]] && echo "$PI0_FAST_REPLAN_STEPS" || echo 5)}" \
        "$([[ "$MODEL" == "pi0-fast" && "$PI0_FAST_ROTATE_IMAGES" == "0" ]] && echo --no-rotate-images || echo --rotate-images)" \
        --action-debug-jsonl "$RUN_DIR/${MODE}_action_debug_${rank}.jsonl" \
        --seed "$SEED" \
        --shard-rank "$rank" \
        --num-shards "$NUM_WORKERS" \
        --jsonl-log "$log" \
        >"$stdout_log" 2>&1
      client_status=$?
      kill "$server_pid" 2>/dev/null || true
      wait "$server_pid" 2>/dev/null || true
      return "$client_status"
      ;;
    *)
      echo "unsupported MODEL for this runner: $MODEL" >&2
      return 2
      ;;
  esac
}

pids=()
for rank in $(seq 0 $((NUM_WORKERS - 1))); do
  gpu=$((GPU_OFFSET + (rank % GPU_COUNT)))
  echo "launch $MODEL $MODE shard=$rank gpu=$gpu"
  run_worker "$rank" "$gpu" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

if [[ "${SKIP_AGGREGATE:-0}" != "1" ]]; then
  python "$SCRIPT_DIR/aggregate_results.py" --logs-dir "$LOGS_DIR" --out-dir "$RESULTS_DIR"
fi
exit "$status"
