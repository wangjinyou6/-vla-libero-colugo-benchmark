# Workspace Analysis

## 一句话结论

这个工作区不是单纯的 CALVIN/CVILIN 项目。它更准确地说是一个围绕 Colugo/VLA 的机器人仿真 benchmark 实验工作区：核心成果集中在 Colugo 对 LIBERO-10 的训练/评测适配、8 GPU 并行 rollout、checkpoint sweep、多 seed 复评和多模型 baseline 对照；CALVIN 部分主要体现为数据转换、fine-tune 脚本和 policy wrapper。

## 主要模块

- `Colugo/` 是主项目源码，包含训练入口、FSDP 分布式策略、RLDS 数据管线、Future Guidance、DiT/flow matching action model，以及 CALVIN/LIBERO 的适配脚本。
- `libero_benchmark_runs/` 是多模型 LIBERO-10 benchmark 平台，包含 OpenVLA、OpenVLA-OFT、UniVLA、WorldVLA/RynnVLA、OpenPI/pi0 系列的评测脚本、日志和聚合结果。
- `libero_eval/` 与 `/root/autodl-fs/xyx_file/libero_eval/` 保存 Colugo LIBERO 评测元数据，包括每个 checkpoint 的 500 episode 结果、task score 和多 seed 稳定性结果。
- `libero_diff/` 是 LIBERO fine-tuning patch 草案，用于把 LIBERO no-noops 数据注册进训练数据体系。
- `LIBERO/` 与 `calvin/` 是仿真 benchmark 环境源码，当前发布包只保留源码和 patch，不包含大型 assets/data。
- `HiF-VLA/`、`UniVLA/`、`openvla/`、`openvla-oft/`、`openpi/`、`WorldVLA-official/`、`RynnVLA-002/` 是对照或适配用的 VLA baseline 源码快照。

## Colugo 工作主线

1. 理解并整理 Colugo 在 OpenVLA/Prismatic VLM 基础上的连续动作生成结构。
2. 处理 RLDS/TFDS 训练数据、future frame auxiliary target、action chunk 和 q01/q99 normalization。
3. 配置 8 GPU FSDP 训练/微调，处理 batch size、mixed precision、activation checkpoint、optimizer group 和 checkpoint 存储。
4. 编写或适配 LIBERO 评测脚本，实现一 GPU 一个 worker、任务/episode shard、resume、EGL headless rendering 和结果聚合。
5. 对多个 checkpoint 做 LIBERO-10 500 episode sweep，再对最佳 checkpoint 做 10 seed 稳定性复评。
6. 搭建多模型 benchmark，对 OpenVLA-OFT、WorldVLA、UniVLA、OpenPI/pi0 等 baseline 做同协议评测或 smoke/verified rerun。

## CALVIN 部分定位

CALVIN 不是当前结果最完整的主线，但并不是无关内容：

- `Colugo/scripts/convert_calvin_lerobot_to_rlds.py` 体现了 LeRobot parquet 到 RLDS/TFDS 的数据转换。
- `Colugo/finetune_calvin_prismatic.sh` 和 `Colugo/finetune_calvin_prismatic2.sh` 体现了 CALVIN fine-tune 配置。
- `Colugo/deploy/colugo_policy_calvin.py` 体现了 Colugo 接入 CALVIN evaluation 的 policy wrapper。

面试中建议表述为：LIBERO-10 是完整实验闭环，CALVIN 是数据/训练/部署适配线。

## 为什么需要分布式训练/评测设计

- 训练侧：VLM backbone + DiT action head + future RGB auxiliary loss 的显存占用较高，单卡难以容纳合理 batch；因此采用 FSDP、mixed precision、activation checkpoint 和梯度累积来平衡显存与吞吐。
- 评测侧：LIBERO-10 是 10 个任务 × 50 episode，单 episode 最多数百步，串行评测耗时过长；因此采用 8 GPU shard 并行 rollout，并通过本地 checkpoint cache 和 staggered loading 降低 I/O 峰值。
- 资源估计侧：checkpoint 单个约 30GB 量级，多个 checkpoint sweep 需要预留百 GB 级空间；500 episode 完整评测需要按单 episode 耗时估算 GPU 小时，并考虑 MuJoCo/EGL 初始化和模型加载时间。

## 可用于面试的核心亮点

- 不只跑现成脚本，而是完成了数据、训练、推理、仿真评测、结果聚合和复现实验的完整工程链路。
- 用 closed-loop success rate 做 checkpoint selection，避免只看 offline loss。
- 做了 10 seed 复评，能说明单次高分不是偶然。
- 对比 OpenVLA-OFT/WorldVLA 等强 baseline，能解释模型差距和下一步优化方向。
- 对 task 8 等失败瓶颈进行了定位，体现对 benchmark 结果的诊断能力。
