# Reproduction Notes

## Environment

The original experiments ran in an AutoDL-style Linux workspace with multiple GPUs, MuJoCo EGL rendering and local/persistent storage separation. Exact environment recreation requires reinstalling dependencies from each upstream project.

Recommended starting points:

```bash
# Colugo training/evaluation source
cd sources/Colugo
pip install -e .

# LIBERO source, after restoring official assets
cd ../../benchmarks/LIBERO
pip install -e .
```

## Colugo Training

The main training entry is:

```bash
cd sources/Colugo
torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/train.py ...
```

Important settings used in the workspace are documented in `interview_docs/colugo_libero_interview_doc.md`:

- FSDP across 8 GPUs.
- Global batch size around 256 with per-device batch size around 32.
- Mixed precision and activation checkpointing.
- Different learning rates for backbone and action head.
- `Ta=16`, repeated diffusion/flow steps, future RGB auxiliary loss.

## Colugo LIBERO Evaluation

The main evaluator is:

```bash
cd sources/Colugo
bash eval_libero10_step030000_8gpu.sh
```

or directly:

```bash
python scripts/eval_libero_colugo.py --help
```

When reproducing, replace all original absolute paths with the new paths for:

- Colugo checkpoint.
- dataset statistics JSON.
- LIBERO assets and task files.
- output directory.

Important environment variables:

```bash
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

## Multi-Model Benchmark Harness

The cross-model LIBERO harness is in:

```bash
benchmark_artifacts/libero_benchmark_runs/scripts/run_model_eval.sh
```

It dispatches model-specific evaluators such as:

- `eval_openvla_jsonl.py`
- `eval_openvla_oft_jsonl.py`
- `eval_univla_jsonl.py`
- `eval_worldvla_jsonl.py`
- `eval_openpi_client_jsonl.py`

## Expected Missing Files

This source release intentionally does not contain:

- Colugo checkpoints and baseline model weights.
- LIBERO/CALVIN assets and datasets.
- Python virtual environments or package caches.
- Large rollout videos.

If a script fails with a missing path, first check whether that path was one of the intentionally excluded artifacts and restore it from the official source or the original private storage.
