# Release Manifest

## Core Source

- `sources/Colugo/`: Colugo training, inference, CALVIN adaptation and LIBERO evaluation code.
- `sources/HiF-VLA/`: HiF-VLA source snapshot from the workspace.
- `sources/UniVLA/`: UniVLA source snapshot used by the benchmark harness.
- `sources/openvla/`: OpenVLA baseline source snapshot.
- `sources/openvla-oft/`: OpenVLA-OFT baseline source snapshot, including local workspace modifications captured in `patches/git_diffs/openvla-oft.diff`.
- `sources/openpi/`: OpenPI/pi0 client source snapshot, including local workspace modifications captured in `patches/git_diffs/openpi.diff`.
- `sources/WorldVLA-official/`: WorldVLA/RynnVLA-related source snapshot without ckpts.
- `sources/RynnVLA-002/`: RynnVLA source snapshot, including local workspace modifications captured in `patches/git_diffs/RynnVLA-002.diff`.

## Benchmark Environments

- `benchmarks/LIBERO/`: LIBERO benchmark source without heavyweight simulator assets.
- `benchmarks/calvin/`: CALVIN benchmark source without heavyweight environment assets/dependencies.

## Experiment Harness and Artifacts

- `benchmark_artifacts/libero_benchmark_runs/scripts/`: multi-model LIBERO-10 evaluation scripts.
- `benchmark_artifacts/libero_benchmark_runs/logs/`: lightweight logs from model runs and smoke tests.
- `benchmark_artifacts/libero_benchmark_runs/results/`: aggregated result files.
- `benchmark_artifacts/libero_benchmark_runs/verified/`: verified rerun metadata and summaries.
- `benchmark_artifacts/colugo_eval_fs_metadata/`: Colugo sweep and multi-seed evaluation metadata copied from persistent storage.
- `benchmark_artifacts/RESULTS_SUMMARY.md`: human-readable summary of the important numbers.

## Interview Docs

- `interview_docs/colugo_libero_interview_prompt.md`: the prompt used to generate the interview document.
- `interview_docs/colugo_libero_interview_doc.md`: detailed Chinese interview/defense document.
- `interview_docs/batch_fsdp_resource_analysis.md`: batch size, FSDP and resource-estimation supplement.
- `interview_docs/data_alignment_training_interview_doc.md`: detailed data-alignment, mixture-ratio, training-method and compute-estimation supplement.

## Patches and Status

- `patches/libero_diff/`: LIBERO fine-tuning patch draft.
- `patches/git_diffs/*.status.txt`: original repo remotes, HEADs and local dirty status.
- `patches/git_diffs/*.diff`: local tracked modifications from the original workspace.

## Excluded By Design

- Model weights/checkpoints and Hugging Face caches.
- Raw datasets, TFDS/RLDS shards, OXE/CALVIN/LIBERO assets.
- Python virtual environments, CUDA toolkits, package caches and temporary build dirs.
- Rollout videos and massive run directories.
