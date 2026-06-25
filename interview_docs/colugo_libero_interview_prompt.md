# 面试文档生成 Prompt：Colugo / LIBERO / CALVIN VLA 项目

你是一名资深机器人学习、VLA（Vision-Language-Action）和分布式训练方向的技术面试辅导专家。请根据下面的项目事实，为候选人生成一份可用于面试讲解、简历扩展、项目答辩和技术追问准备的详细 Markdown 文档。

## 写作目标

生成的文档需要帮助候选人在面试中讲清楚：

1. 这个项目要解决什么问题，为什么有价值。
2. 候选人从头到尾做了哪些工作，而不仅仅是“跑了脚本”。
3. 实验设计、数据集处理、训练设置、分布式训练设计、评测设计和结果分析。
4. 背后的模型原理，包括 VLA、OpenVLA/Prismatic 基座、Colugo 的动作生成、Future Guidance、flow matching / diffusion action head、future RGB auxiliary loss 等。
5. 为什么这样设计分布式训练，如何估计显存、吞吐和总训练/评测资源。
6. 项目中的工程 trick、debug 经验、评测可靠性控制和复现实验方法。
7. 面试中可能被追问的问题及推荐回答。

## 项目事实

工作区主要位于 `/root/autodl-tmp`，不是单纯 CALVIN 项目，而是一个围绕 Colugo/VLA 的机器人仿真 benchmark 实验工作区。核心工作是 Colugo 在 LIBERO-10 上的评测、checkpoint sweep、推理适配和多模型对照；同时包含 CALVIN 数据转换/微调/部署适配，以及 LIBERO fine-tuning patch 草案。

### 关键代码与目录

- `Colugo/`：Colugo 主代码，非官方实现，基于 OpenVLA / Prismatic 框架。
- `Colugo/scripts/train.py`：训练入口，负责加载 VLA/Colugo checkpoint、构建数据、保存 config/statistics、启动 FSDP 训练。
- `Colugo/vla/vla.py`：Colugo 主模型。包含 VLM、ActionModel、FutureGuidence；训练时同时优化动作 loss 和未来 RGB 重建 loss。
- `Colugo/vla/future_guidence.py`：从 VLM hidden states 中抽取 fast/slow guidance tokens，并重建 fast/slow future RGB。
- `Colugo/action_model/action_model.py`：DiT action model，采用 flow matching/diffusion 风格训练，预测 action chunk。
- `Colugo/prismatic/vla/datasets/datasets.py`：RLDS 数据变换，将 observation/action/language 转为 VLA 训练样本，并生成 future RGB targets。
- `Colugo/prismatic/vla/datasets/fast_datasets.py`：fast RLDS pipeline，按 dataset 单独建 iterator，并用同步 weighted sampling 采样，避免一个全局 interleaved dataset 的瓶颈。
- `Colugo/training/strategies/fsdp.py`、`Colugo/training/strategies/base_strategy_colugo.py`：FSDP 分布式训练、混合精度、activation checkpoint、optimizer group、梯度累积、checkpoint 保存。
- `Colugo/scripts/eval_libero_colugo.py`：Colugo 在 LIBERO 上的评测脚本，一 GPU 一个 worker，支持 `libero_10`、task shard、resume、保存视频。
- `Colugo/eval_libero10_step030000_8gpu.sh`：8 GPU LIBERO-10 评测启动脚本。
- `Colugo/finetune_calvin_prismatic.sh`、`Colugo/finetune_calvin_prismatic2.sh`：CALVIN fine-tune 训练脚本。
- `Colugo/scripts/convert_calvin_lerobot_to_rlds.py`：将 CALVIN LeRobot parquet 转成 TFDS/RLDS。
- `Colugo/deploy/colugo_policy_calvin.py`：Colugo 接入 CALVIN evaluation 的 wrapper。
- `LIBERO/`：LIBERO benchmark 环境。
- `calvin/`：CALVIN benchmark 环境。
- `libero_diff/`：LIBERO fine-tuning patch 草案，包含数据注册、mixture、transform、`finetune_libero.sh`。
- `libero_benchmark_runs/`：多模型 LIBERO-10 benchmark 对照评测平台，包含 OpenVLA、OpenVLA-OFT、UniVLA、WorldVLA/RynnVLA、OpenPI/pi0 等权重、脚本、日志和结果。
- `colugo_eval_cache/`、`/root/autodl-fs/xyx_file/colugo_pretrained`、`/root/autodl-fs/xyx_file/libero_eval`：Colugo checkpoint、cache 和 LIBERO 评测结果。

### Colugo 模型原理

Colugo 在 OpenVLA/Prismatic VLM 基础上增加连续动作生成模块。输入为当前 RGB 图像和语言指令，VLM 输出 hidden states。模型从文本最后有效 token 获得 cognition feature，同时用 FutureGuidence 从 VLM hidden states 生成 fast/slow guidance tokens。ActionModel 是 DiT 风格 action model，训练时用 flow matching：从随机噪声 action `x0` 和真实 action chunk `x1` 插值到 `x_t`，让网络预测速度场 `u_t = x1 - x0`。推理时从噪声开始沿时间步积分生成 action chunk。

训练 loss 为：

```text
loss = action_loss + obs_loss_weight * obs_loss
obs_loss = MSE(fast_future_rgb_pred, fast_future_rgb_target) + MSE(slow_future_rgb_pred, slow_future_rgb_target)
```

其中 action chunk 长度 `Ta=16`，动作维度 `action_dim=7`，常用 action model 是 `DiT-L`。

### 数据处理

训练数据采用 RLDS/TFDS 格式，读取 OXE、CALVIN 或 LIBERO 数据。数据处理重点：

- 对每条轨迹按当前时刻构造 action chunk，`future_action_window_size = Ta - 1`。
- 使用 q01/q99 bounds normalization 归一化动作，并保存 dataset statistics 供推理反归一化。
- 生成未来 observation 帧作为辅助监督：fast future frames 与 slow future frames。
- prompt 形式：`What action should the robot take to {instruction}?`
- CALVIN 部分通过 LeRobot parquet 到 TFDS/RLDS 转换脚本适配 Colugo 数据管线。
- LIBERO fine-tune patch 草案增加了 `libero_10_no_noops`、`libero_goal_no_noops`、`libero_object_no_noops`、`libero_spatial_no_noops` 的 registry/mixture/transform。

### 训练设置

典型训练/微调设置：

- 8 GPU `torchrun --standalone --nnodes 1 --nproc-per-node 8`。
- `vla.type=prism-dinosiglip-224px+oxe+diffusion`。
- `vla.data_pipeline=fast`。
- `global_batch_size=256`、`per_device_batch_size=32`，8 卡时梯度累积为 1。
- `learning_rate=1e-4`，`backbone_learning_rate=1e-5`，backbone 与 head 分组学习率。
- scheduler 常用 `linear-warmup+cosine-decay`，warmup ratio 0.05，cosine min LR ratio 0.1。
- `save_interval=5000`，`repeated_diffusion_steps=16`，`Ta=16`，`obs_loss_weight=1.0`，`action_model_type=DiT-L`。
- checkpoint 大约 30.5 GiB，一个完整 run 需要给多个 checkpoint 预留百 GB 级空间。

### 分布式训练设计

训练采用 PyTorch FSDP：

- 支持 `fsdp-full-shard` 和 `fsdp-shard-grad-op`。
- BF16 mixed precision；reduction 可 BF16 或 FP32。
- 对 LLM transformer layer 使用 non-reentrant activation checkpointing，降低 activation 显存。
- FSDP auto wrap policy 覆盖 vision backbone、LLM backbone、projector、DiT、FutureGuidence。
- `global_batch_size / per_device_batch_size / world_size` 计算梯度累积步数。
- 保存 checkpoint 时 rank0 聚合 full state dict 并 offload 到 CPU。
- fast data pipeline 在分布式下 rank0 采样 dataset index 并 broadcast，保证各 rank 同步抽同一个数据源 batch，避免不同 rank 数据分布错位。

### LIBERO 评测设计

LIBERO eval 脚本做了如下设计：

- 一 GPU 一个 worker，按 `(task_id, episode_idx)` 分配任务。
- 默认 suite `libero_10`，10 tasks × 50 episodes = 500 episodes。
- 每个 episode 用固定 initial state，seed 可控。
- 先执行若干 dummy/no-op wait steps，再闭环执行模型动作。
- Colugo 一次生成 action chunk，只执行前 `open_loop_steps` 个动作，然后重新规划。
- 默认 `open_loop_steps=8`，`num_steps_wait=10`，`env_img_res=256`，LIBERO-10 max steps 约 520。
- 支持保存失败/全部视频、resume、summary/task_scores/episodes CSV。

### 重要结果

Colugo step-020000 epoch18：

- LIBERO-10，500 episodes，396 success，success rate 0.792。
- task 8 “put both moka pots on the stove” 是明显短板，9/50 = 0.18。

后续 checkpoint sweep：

- step-000100：0.858。
- step-000200：0.840。
- step-001000：0.872。
- step-002000 loss=0.0288：0.892。
- step-002000 loss=0.0271：0.874。
- step-003000：0.838。
- step-005000：0.864。
- step-010000：0.774。
- step-002000 loss=0.0288 做 10 seed 复评，平均约 0.8832，范围 0.868 到 0.902。

多模型 verified LIBERO-10 对照：

- OpenVLA-OFT：472/500 = 0.944。
- WorldVLA：458/500 = 0.916。

### 工程 trick

需要写入文档的 trick 包括：

- 将 checkpoint 从 `/root/autodl-fs` 拷贝到本地 cache，避免 8 个 worker 同时读 31G 权重导致 I/O 抖动。
- `LOAD_STAGGER_SECONDS` 分批启动 worker，避免多 GPU 同时加载模型造成显存/CPU/RAM/I/O 峰值。
- `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`MUJOCO_EGL_DEVICE_ID` 保证无头服务器渲染。
- action gripper 后处理：LIBERO/CALVIN 使用 -1/+1 或 0/1 不同语义，评测要统一。
- 保存 dataset statistics 并显式传 `unnorm_key`，防止动作反归一化用错数据集。
- 评测保留 per-episode CSV 和 video，有利于定位某个 task 的失败模式。
- 多 seed 复评区分单次幸运分数和稳定泛化能力。
- 使用 fast pipeline 降低 TFDS interleave 的瓶颈。

## 输出文档要求

请输出一个完整的 Markdown 文档，建议包含以下章节：

1. 项目一句话总结。
2. 项目背景与问题定义。
3. 我的工作范围。
4. 系统结构与代码地图。
5. 模型原理。
6. 数据集与数据处理。
7. 训练设计。
8. 分布式训练与资源估计。
9. 评测设计。
10. 实验结果与分析。
11. 工程 trick 与踩坑。
12. 面试讲法：2 分钟版、5 分钟版、深入版。
13. 面试高频追问与回答。
14. 简历 bullet points。
15. 后续改进方向。

文档要用第一人称/候选人视角描述，但不要夸大事实。对于没有完全确认的内容，要使用“我设计/整理了 patch 草案”“我进行了适配/验证”等准确措辞。语言为中文，技术细节要足够深入，适合机器学习/机器人/VLA/系统工程岗位面试。
