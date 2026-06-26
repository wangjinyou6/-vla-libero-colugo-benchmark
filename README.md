# VLA LIBERO Colugo Benchmark Release

这个仓库是从 `/root/autodl-tmp` 工作区整理出来的面试/答辩源码包。主线不是单纯 CALVIN，而是围绕 Colugo/VLA 在仿真 benchmark 上的训练、数据适配、LIBERO-10 评测、多 checkpoint sweep、多 seed 复评，以及 OpenVLA-OFT / WorldVLA / UniVLA / OpenPI 等 baseline 的对照评测。

## What Is Included

- `sources/Colugo/`：核心 Colugo 源码，包含训练入口、FSDP 策略、数据管线、CALVIN 转换/部署 wrapper、LIBERO 评测脚本和 8 GPU 启动脚本。
- `sources/UniVLA/`、`sources/HiF-VLA/`、`sources/openvla*`、`sources/openpi/`、`sources/WorldVLA-official/`、`sources/RynnVLA-002/`：工作区中用于对照、适配或评测的 VLA baseline 源码快照；不包含权重。
- `benchmarks/LIBERO/`、`benchmarks/calvin/`：benchmark 环境源码快照；大型仿真 assets/data 已排除。
- `benchmark_artifacts/libero_benchmark_runs/`：多模型 LIBERO-10 评测脚本、日志和轻量结果摘要。
- `benchmark_artifacts/colugo_eval_fs_metadata/`：Colugo LIBERO-10 checkpoint sweep 和多 seed 复评的 JSON/CSV/TXT 元数据。
- `patches/`：LIBERO fine-tuning patch 草案，以及原工作区各 Git 仓库的本地 diff/status 记录。
- `interview_docs/`：面试文档生成 prompt 和已经生成的详细中文面试文档。

## What Is Excluded

为避免 GitHub 仓库过大或泄露运行环境，以下内容没有打包：

- 模型权重/checkpoint：`*.pt`、`*.pth`、`*.safetensors`、`*.bin`、`weights/`、`ckpts/`、`checkpoints/`。
- 数据集和缓存：`colugo_eval_cache/`、`libero_benchmark_runs/weights/`、`libero_benchmark_runs/envs/`、`libero_benchmark_runs/tmp/`、`cuda-128/`。
- 视频和临时产物：`*.mp4`、`*.avi`、`runs/`、`tmp/`、`wandb/`。
- LIBERO simulator assets 和部分 CALVIN assets/dependencies，见 `benchmarks/LIBERO/ASSETS_EXCLUDED.md`、`benchmarks/calvin/ASSETS_EXCLUDED.md`。

## Headline Results

- Colugo step-002000 checkpoint 在默认 LIBERO-10 checkpoint sweep 中约 `0.892` success rate。
- 同一 checkpoint 在 `max_steps=700` 单次设置中达到 `0.894`，但面试中更建议强调严格多 seed 平均。
- 10 seed 复评均值约 `0.8832`，区间约 `0.868-0.902`。
- Verified baseline rerun：OpenVLA-OFT `0.944`，WorldVLA `0.916`。

详细结果见 `benchmark_artifacts/RESULTS_SUMMARY.md`，面试表述见 `interview_docs/colugo_libero_interview_doc.md`；数据处理、混合数据对齐和训练/算力细节见 `interview_docs/data_alignment_training_interview_doc.md`。

## Quick Pointers

- Colugo 训练入口：`sources/Colugo/scripts/train.py`
- Colugo 模型主体：`sources/Colugo/vla/vla.py`
- Future Guidance：`sources/Colugo/vla/future_guidence.py`
- ActionModel / flow matching：`sources/Colugo/action_model/action_model.py`
- FSDP 训练策略：`sources/Colugo/training/strategies/fsdp.py`
- LIBERO 评测：`sources/Colugo/scripts/eval_libero_colugo.py`
- 多模型评测入口：`benchmark_artifacts/libero_benchmark_runs/scripts/run_model_eval.sh`

## Reproduction Caveat

这个仓库是源码与实验记录包，不是完整离线复现包。要真正跑训练或评测，还需要重新准备：

1. Colugo / baseline 权重和 dataset statistics。
2. LIBERO / CALVIN 官方 assets、任务数据和 Python 环境。
3. GPU 机器上的 CUDA、MuJoCo EGL、torch/transformers/rlds/tensorflow 等依赖。
4. 原始评测脚本中绝对路径对应的新路径替换。

更多说明见 `REPRODUCTION_NOTES.md`。
