#!/usr/bin/env bash
set -euo pipefail

export BENCH_ROOT="${BENCH_ROOT:-/root/autodl-tmp/libero_benchmark_runs}"
export LIBERO_ROOT="${LIBERO_ROOT:-/root/autodl-tmp/LIBERO}"
export OPENPI_ROOT="${OPENPI_ROOT:-/root/autodl-tmp/openpi}"
export OPENVLA_ROOT="${OPENVLA_ROOT:-/root/autodl-tmp/openvla}"
export OPENVLA_OFT_ROOT="${OPENVLA_OFT_ROOT:-/root/autodl-tmp/openvla-oft}"
export UNIVLA_ROOT="${UNIVLA_ROOT:-/root/autodl-tmp/UniVLA}"
export RYNNVLA_ROOT="${RYNNVLA_ROOT:-/root/autodl-tmp/RynnVLA-002}"
export WORLDVLA_ROOT="${WORLDVLA_ROOT:-/root/autodl-tmp/WorldVLA-official}"

export HF_HOME="${HF_HOME:-$BENCH_ROOT/weights/hf_home}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$BENCH_ROOT/weights/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$BENCH_ROOT/weights/transformers_cache}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$BENCH_ROOT/weights/openpi_cache}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export LIBGL_DRIVERS_PATH="${LIBGL_DRIVERS_PATH:-/usr/lib/x86_64-linux-gnu/dri}"
export EGL_VENDOR_LIBRARY_FILENAMES="${EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$BENCH_ROOT/libero_config}"
export PYTHONPATH="$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7890}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7890}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,::1}"
export no_proxy="${no_proxy:-$NO_PROXY}"
unset ALL_PROXY all_proxy

export TMPDIR="${TMPDIR:-$BENCH_ROOT/tmp/pip-tmp}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$BENCH_ROOT/tmp/uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BENCH_ROOT/tmp/pip-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$BENCH_ROOT/tmp/xdg-cache}"

mkdir -p "$BENCH_ROOT"/{weights,logs,results,tmp}
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"
