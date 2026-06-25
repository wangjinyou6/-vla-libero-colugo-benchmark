# Colugo / LIBERO / CALVIN VLA 项目面试文档

> 定位：这是一份面向面试讲解的项目文档，不是论文式报告。重点是把“我做了什么、为什么这么做、如何验证、有哪些工程判断”讲清楚。

## 1. 项目一句话总结

我在一个基于 Colugo / OpenVLA / Prismatic 的机器人 VLA 工作区中，完成了 Colugo 模型在仿真 benchmark 上的训练与评测适配：重点是 LIBERO-10 的 8 GPU 并行评测、checkpoint sweep、多 seed 复评和多模型对照，同时整理了 CALVIN 数据转换、fine-tuning 和部署评测接口，并对 LIBERO fine-tuning 的数据注册和训练脚本做了 patch 草案。

更适合面试时的说法：

> 这个项目不是单纯跑一个机器人 benchmark，而是围绕一个连续动作 VLA 模型 Colugo，搭建从数据处理、分布式训练、checkpoint 管理、仿真闭环评测到结果分析的一套实验管线。我主要负责把 Colugo 接到 CALVIN/LIBERO 这类仿真任务上，处理动作归一化和数据格式差异，设计 8 卡训练/评测脚本，并通过 LIBERO-10 的 500-episode 标准评测和多 seed 复评分析模型稳定性和失败模式。

## 2. 项目背景与问题定义

### 2.1 背景：VLA 模型为什么需要仿真 benchmark

VLA（Vision-Language-Action）模型的目标是从视觉观测和语言指令直接输出机器人动作。相比传统机器人学习里为每个任务单独训练策略，VLA 希望利用大规模多任务数据和视觉语言模型的表征能力，让机器人策略具备更强的任务泛化能力。

但是 VLA 项目很容易只停留在“能输出动作”的层面，真正做实验时会遇到几个关键问题：

- 输入输出协议不统一：不同 benchmark 的图像视角、action space、gripper 语义、归一化统计都不同。
- 评测成本高：一个 LIBERO-10 标准评测是 10 个任务 × 50 个 episode，总共 500 个闭环 rollout。
- checkpoint 大：Colugo checkpoint 单个约 30.5 GiB，多 checkpoint sweep 很快达到百 GB 级存储。
- 分布式训练复杂：VLM backbone + action diffusion/flow head + future RGB auxiliary loss 对显存、吞吐、数据加载都有压力。
- 评测结果有随机性：单次 500 episodes 的成功率不能完全说明模型稳定性，需要 seed sweep 和 per-task 分析。

因此，我的工作重点是把 Colugo 的模型、数据、训练和仿真评测管线做成可复现、可分析、可对比的形式。

### 2.2 项目中的两个 benchmark

工作区里同时有 CALVIN 和 LIBERO，但主次不同：

- CALVIN：主要作为 Colugo fine-tuning / deployment 适配的一部分。它是长程语言条件控制 benchmark，强调多步任务序列和连续控制。
- LIBERO：是当前结果最多、评测最完整的部分。主要做了 LIBERO-10 500-episode 评测、checkpoint sweep、多 seed 复评和 OpenVLA-OFT / WorldVLA 等对照。

面试中如果被问“这个到底是 CALVIN 还是 LIBERO 项目”，可以这样回答：

> 这个工作区覆盖 CALVIN 和 LIBERO 两个仿真 benchmark。CALVIN 部分我主要做了数据转换、fine-tune 脚本和 policy wrapper；LIBERO 部分是最完整的实验闭环，我做了 Colugo 的评测脚本、8 GPU 并行 rollout、checkpoint sweep、多 seed 稳定性评估，以及和 OpenVLA-OFT、WorldVLA 等模型的对照。因此如果从项目成果看，主线是 Colugo 在 LIBERO-10 上的训练/评测与工程化实验管线。

## 3. 我的工作范围

### 3.1 我实际完成/整理的工作

1. **阅读和梳理 Colugo 代码结构**
   - 理解 Colugo 如何基于 OpenVLA/Prismatic VLM 增加连续动作生成模块。
   - 梳理 VLM hidden states、Future Guidance、DiT action model、future RGB auxiliary loss 的数据流。

2. **适配数据管线**
   - 理解 RLDS/TFDS 数据读取方式。
   - 梳理 action chunk、future observation、q01/q99 normalization、dataset statistics 保存逻辑。
   - 整理 CALVIN LeRobot parquet 到 TFDS/RLDS 的转换脚本。
   - 整理 LIBERO fine-tuning registry patch，包括 `libero_10_no_noops` 等数据集注册、mixture 和 transform。

3. **训练配置和分布式训练脚本**
   - 使用 8 GPU `torchrun` + FSDP 训练。
   - 设计 global batch / per-device batch / gradient accumulation 的配置。
   - 使用 BF16 mixed precision、activation checkpointing、backbone/head 分组学习率。
   - 根据 checkpoint 体积和评测缓存需求估计存储与 I/O。

4. **LIBERO 评测脚本与实验流程**
   - 完成/使用 `eval_libero_colugo.py` 进行 Colugo 在 LIBERO 上的闭环评测。
   - 设计一 GPU 一个 worker 的并行评测方式。
   - 记录 per-episode、per-task、summary 结果。
   - 支持 resume、video 保存、load stagger、本地 checkpoint cache。

5. **实验结果分析**
   - 跑 Colugo 在 LIBERO-10 上的 500-episode 标准评测。
   - 对多个 checkpoint 做 sweep。
   - 对表现较好的 checkpoint 做 10 seed 复评，分析均值、波动和失败任务。
   - 和 OpenVLA-OFT / WorldVLA 等模型做 benchmark 对照。

6. **工程 trick 和 debug**
   - 处理无头服务器 MuJoCo/EGL 渲染。
   - 处理 checkpoint 大文件加载导致的 I/O 峰值。
   - 处理 LIBERO/CALVIN gripper 语义差异。
   - 显式保存和传入 `dataset_statistics.json` / `unnorm_key`，避免动作反归一化错误。

### 3.2 哪些地方要避免夸大

面试中要注意，不要说“我从零实现了整个 Colugo 论文”。更准确的说法是：

- 我基于现有 Colugo/OpenVLA/Prismatic 框架做了 benchmark 适配、训练/评测工程化和实验分析。
- 我实现/整理了 CALVIN 数据转换和 deployment wrapper，以及 LIBERO fine-tuning patch 草案。
- 我重点完成的是“让模型能在仿真 benchmark 上标准化地训练、评测、比较和复现”。

## 4. 系统结构与代码地图

### 4.1 主目录结构

```text
/root/autodl-tmp
├── Colugo/                    # Colugo 主代码
├── LIBERO/                    # LIBERO benchmark 环境
├── calvin/                    # CALVIN benchmark 环境
├── libero_benchmark_runs/     # 多模型 LIBERO-10 benchmark 平台
├── colugo_eval_cache/         # Colugo 本地评测 checkpoint cache
├── libero_eval/               # 本地 Colugo rollout/video 结果
├── openvla/                   # OpenVLA baseline
├── openvla-oft/               # OpenVLA-OFT baseline
├── openpi/                    # pi0 / pi0-fast / pi0.5 相关代码
├── UniVLA/                    # UniVLA baseline
├── WorldVLA-official/         # WorldVLA/RynnVLA baseline
├── RynnVLA-002/               # RynnVLA baseline
├── HiF-VLA/                   # HiF-VLA 相关代码
├── Colugo2/                   # StarVLA 上的 Colugo-like 设计探索
└── libero_diff/               # LIBERO fine-tuning patch 草案
```

### 4.2 Colugo 主代码地图

```text
Colugo/
├── scripts/train.py                         # 训练入口
├── scripts/eval_libero_colugo.py            # LIBERO 评测入口
├── scripts/convert_calvin_lerobot_to_rlds.py# CALVIN 数据转换
├── vla/vla.py                               # Colugo 主模型
├── vla/future_guidence.py                   # future guidance 模块
├── action_model/action_model.py             # DiT action flow model
├── prismatic/vla/datasets/datasets.py       # RLDS batch transform
├── prismatic/vla/datasets/fast_datasets.py  # fast data pipeline
├── training/strategies/fsdp.py              # FSDP 策略
├── training/strategies/base_strategy_colugo.py # 训练循环
├── finetune_calvin_prismatic.sh             # CALVIN fine-tune
├── finetune_calvin_prismatic2.sh            # 从 20k 继续 fine-tune 到 50k
└── eval_libero10_step030000_8gpu.sh         # LIBERO-10 8 GPU 评测脚本
```

### 4.3 实验产物地图

```text
/root/autodl-fs/xyx_file/colugo_pretrained
├── config.json
├── dataset_statistics.json
├── dataset_statistics_libero.json
├── checkpoints/
│   ├── step-010000-epoch-00-loss=0.2461.pt
│   ├── step-020000-epoch-03-loss=0.1621.pt
│   ├── step-020000-epoch-18-loss=0.0713.pt
│   ├── step-045000-epoch-08-loss=0.0570.pt
│   └── step-050000-epoch-09-loss=0.0939.pt
└── step-030000-epoch-28-loss=0.0450.pt
```

这些 checkpoint 单个约 30.5 GiB，因此评测脚本里要考虑本地缓存、避免多 worker 同时从网络盘读取。

## 5. 模型原理

### 5.1 整体输入输出

Colugo 的任务是：

```text
输入：当前 RGB 图像 + 自然语言指令
输出：连续机器人动作 chunk，例如 16 步，每步 7 维
```

7 维 action 通常可以理解为：

```text
[x, y, z, roll, pitch, yaw, gripper]
```

不同 benchmark 对最后一维 gripper 的语义可能不同，这也是评测适配中必须处理的地方。

### 5.2 从 OpenVLA/Prismatic 到 Colugo

OpenVLA/Prismatic 负责把视觉和语言融合成 VLM hidden states。Colugo 在此基础上不再只做离散 action token prediction，而是增加连续动作生成模块：

```text
Image + Language
    -> Vision Backbone + LLM Backbone
    -> VLM Hidden States
    -> cognition feature + future guidance tokens
    -> DiT Action Model
    -> continuous action chunk
```

更细的训练数据流：

```text
当前图像 + 指令
    -> VLM forward(output_hidden_states=True)
    -> last hidden states
    -> cognition feature: 文本最后一个有效 token 的 hidden state
    -> FutureGuidence: 从 VLM hidden states 中生成 fast/slow guidance tokens
    -> ActionModel: 用 flow matching 预测 action chunk
    -> Shared RGB decoder: 重建未来 RGB 作为辅助监督
```

### 5.3 cognition feature 的作用

代码中从文本 hidden states 里取最后一个有效 token 对应的 hidden state 作为 cognition feature。直观理解：这个 token 已经融合了图像和指令上下文，可以作为“当前状态下应该执行什么动作”的高层条件。

但只用一个 cognition feature 可能过于压缩，所以 Colugo 额外引入 FutureGuidence tokens，让动作模型获得更多与未来变化相关的条件信息。

### 5.4 FutureGuidence 的作用

FutureGuidence 做了两件事：

1. 从 VLM hidden states 中抽取 fast/slow guidance tokens。
2. 训练时用这些 tokens 重建未来 RGB 帧，逼迫 tokens 编码与未来状态变化相关的信息。

可以理解为：

> 它不是直接用未来图像做推理，而是在训练时让中间表征具备预测未来的能力；推理时只保留 guidance tokens，不需要未来图像，也不运行视频重建 decoder。

训练时：

```text
VLM hidden states
    -> hidden projection
    -> fast tokens + slow tokens
    -> frame queries cross-attend tokens
    -> shared decoder
    -> fast future RGB + slow future RGB
```

推理时：

```text
VLM hidden states
    -> FutureGuidence.encode_tokens()
    -> fast tokens + slow tokens
    -> ActionModel
```

这个设计的直觉是：机器人动作不是只依赖当前静态场景，还依赖“接下来场景应该怎么变化”。future RGB auxiliary loss 相当于给动作条件加了一个时序预测正则。

### 5.5 ActionModel：flow matching / diffusion 风格动作生成

ActionModel 使用 DiT 结构生成连续动作 chunk。训练逻辑可以这样讲：

- 真实动作 chunk 是 `x1`。
- 随机噪声动作是 `x0`。
- 随机采样时间 `t`，构造插值：

```text
x_t = (1 - t) * x0 + t * x1
```

- 真实速度场为：

```text
u_t = x1 - x0
```

- 网络输入 `x_t`、时间 `t`、cognition feature、fast/slow guidance tokens，预测速度场。
- 用 MSE 训练：

```text
action_loss = MSE(predicted_velocity, x1 - x0)
```

推理时从噪声 action chunk 开始，沿时间从 0 积分到 1：

```text
x = random noise
for t in linspace(0, 1):
    dx = model(x, t, condition)
    x = x + dx * dt
```

这种方式比离散 action token 有两个优势：

- 可以直接建模连续控制，避免离散化误差。
- 一次输出 action chunk，降低闭环评测时的模型调用频率。

### 5.6 总损失函数

训练总 loss：

```text
loss = action_loss + obs_loss_weight * obs_loss

obs_loss = MSE(fast_future_pred, fast_future_target)
         + MSE(slow_future_pred, slow_future_target)
```

在当前训练设置里，`obs_loss_weight` 常用 `1.0`，表示 future RGB auxiliary loss 对训练信号比较重要。

面试中可以强调：

> 我不是只关注最终成功率，还关注模型为什么能更稳定地产生动作。future RGB loss 的作用是把“未来场景变化”的监督注入到 action conditioning 里，使 action head 不只是拟合动作数值，而是学习与视觉状态转移相关的表征。

## 6. 数据集与数据处理

### 6.1 数据格式：RLDS/TFDS

Colugo 训练管线读取 RLDS/TFDS 格式数据。每条样本包含：

```text
observation.image
observation.state / proprio
action
language_instruction
```

对于 VLA 训练，会转为：

```text
pixel_values
input_ids
attention_mask
labels
actions
action_masks
fast_future_pixel_values
slow_future_pixel_values
```

### 6.2 prompt 构造

训练和推理使用类似的 prompt：

```text
What action should the robot take to {instruction}?
```

这样做的好处是：

- 和 OpenVLA 的指令格式保持一致。
- 语言指令被显式放在 action prediction 问题中。
- 推理和训练 prompt 一致，减少 prompt mismatch。

### 6.3 action chunk 构造

训练时不只预测当前一步动作，而是预测未来 `Ta=16` 步 action chunk。

```text
future_action_window_size = Ta - 1 = 15
```

数据处理会从当前 timestep 开始取：

```text
当前动作 + 未来 15 步动作
```

如果超过 trajectory 末尾或 goal timestep，会用 neutral action 补齐，并生成 `action_mask`。这样可以避免模型把 padding 区域当成真实动作学习。

### 6.4 动作归一化和反归一化

动作训练时使用 q01/q99 bounds normalization。直观公式：

```text
normalized_action = 2 * (action - q01) / (q99 - q01) - 1
```

推理时再反归一化：

```text
action = 0.5 * (normalized_action + 1) * (q99 - q01) + q01
```

为什么要保存 `dataset_statistics.json`？

因为不同数据集的动作尺度不同。例如 CALVIN、LIBERO、OXE 的 end-effector delta 范围和 gripper 语义不完全一致。如果推理时用错 statistics，模型输出的 normalized action 即使看起来合理，落到环境里也可能动作尺度完全错误。

所以评测脚本必须显式传：

```text
--stats_path dataset_statistics_libero.json
--unnorm_key libero_10_no_noops
```

### 6.5 future RGB targets

数据 transform 会从 observation 中取未来帧：

- fast future：较密集的未来帧，用于学习细粒度动态。
- slow future：稀疏关键帧，用于学习更长时间尺度的变化。

在当前实现中，future observation 索引来自 action chunk 的时间窗口。`RLDSBatchTransform` 会把未来图像变成 tensor，collator 再堆叠成：

```text
fast_future_pixel_values["rgb"]: [B, T_fast, C, H, W]
slow_future_pixel_values["rgb"]: [B, T_slow, C, H, W]
```

### 6.6 CALVIN 数据转换

CALVIN 部分使用 `convert_calvin_lerobot_to_rlds.py` 把 LeRobot parquet 数据转成 TFDS/RLDS prepared dataset：

```text
<input>/meta/*.jsonl + parquet episodes
    -> <output_root>/calvin/0.1.0/
```

生成的 schema 包括：

```text
steps.observation.image
steps.observation.state
steps.action
steps.language_instruction
```

这样 CALVIN 就可以走 Colugo 已有的 OXE/RLDS 数据读取逻辑，而不需要为 CALVIN 单独写一整套 PyTorch Dataset。

### 6.7 LIBERO fine-tuning patch 草案

`libero_diff/` 中整理了 LIBERO fine-tuning 所需改动：

- 在 `configs.py` 中注册：
  - `libero_10_no_noops`
  - `libero_goal_no_noops`
  - `libero_object_no_noops`
  - `libero_spatial_no_noops`
- 在 `mixtures.py` 中定义 `libero` mix。
- 在 `transforms.py` 中增加 `libero_dataset_transform`，把 `state` 映射到 `proprio`。
- 增加 `finetune_libero.sh`，使用 modified LIBERO RLDS 数据进行 fine-tune。

面试中建议这样描述：

> LIBERO fine-tuning 的主代码 patch 我整理成了 `libero_diff`，它把 OpenVLA/OXE 风格的数据注册方式扩展到 LIBERO 的 no-noops 数据集。当前主线实验更多是 LIBERO eval 和 checkpoint sweep，fine-tuning patch 是为后续把训练闭环补齐准备的。

## 7. 训练设计

### 7.1 典型训练命令

CALVIN fine-tuning 脚本的核心设置：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/train.py \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.data_mix calvin \
  --vla.data_pipeline fast \
  --vla.expected_world_size 8 \
  --vla.global_batch_size 256 \
  --vla.per_device_batch_size 32 \
  --vla.max_steps 20000 \
  --vla.learning_rate 1e-4 \
  --backbone_learning_rate 1e-5 \
  --data_root_dir /root/autodl-tmp/dataset/calvin-rlds \
  --save_interval 5000 \
  --repeated_diffusion_steps 16 \
  --Ta 16 \
  --obs_loss_weight 1.0 \
  --action_model_type DiT-L
```

### 7.2 batch size 设计

配置为：

```text
global_batch_size = 256
per_device_batch_size = 32
world_size = 8
```

因此：

```text
grad_accumulation_steps = global_batch_size / per_device_batch_size / world_size
                        = 256 / 32 / 8
                        = 1
```

为什么这样设？

- 每张卡 batch 32 可以充分利用 GPU 吞吐。
- 梯度累积为 1，训练循环更简单，optimizer step 频率高。
- 如果换成显存更小的 GPU，可以保持 global batch 256，把 per-device batch 降到 8 或 16，再用 gradient accumulation 补齐。

例如 8 卡、per-device batch 16：

```text
grad_accumulation_steps = 256 / 16 / 8 = 2
```

### 7.3 学习率设计

训练中使用 backbone/head 分组学习率：

```text
head/action/future_guidance lr = 1e-4
vision + LLM backbone lr       = 1e-5
```

原因：

- backbone 已经有大规模预训练能力，不希望大步长破坏视觉语言表征。
- action head 和 FutureGuidence 是更任务相关的模块，需要更快适配机器人动作分布。
- 分组学习率可以在 full fine-tune 时平衡稳定性和适应速度。

### 7.4 scheduler 设计

常用：

```text
linear-warmup + cosine decay
warmup_ratio = 0.05
cosine_min_lr_ratio = 0.1
```

直觉：

- warmup 前期避免刚加载 checkpoint 时梯度震荡。
- cosine decay 后期降低学习率，提升收敛稳定性。
- min ratio 0.1 表示最后不降到 0，避免训练后段完全停滞。

### 7.5 diffusion repeated steps

`repeated_diffusion_steps=16` 表示对同一个 batch 重复采样 diffusion/flow matching timestep，提高 action model 在不同噪声水平上的学习密度。

代价是：

- 计算量近似线性增加。
- 但是对 action flow model 学习更稳定。

面试中可以说：

> 对 flow matching action head 来说，单个 action chunk 需要学习从噪声到真实动作的连续速度场。重复采样多个 t，相当于用同一批数据覆盖更多 denoising/flow 时间点，提高训练信号密度，但需要在吞吐和稳定性之间权衡。

### 7.6 checkpoint 保存策略

常用：

```text
save_interval = 5000 steps
```

但实际 checkpoint 很大，单个约 30.5 GiB。因此需要考虑：

- 保存太频繁会占满磁盘。
- 保存太少不利于 checkpoint sweep。
- 对面试项目来说，我保留了关键 step 的 checkpoint，并对表现较好的 checkpoint 做完整 LIBERO-10 评测。

## 8. 分布式训练与资源估计

### 8.1 为什么用 FSDP

Colugo 包含：

- Vision backbone：DINO/SigLIP 等视觉特征。
- LLM backbone：Prismatic/OpenVLA 使用的语言模型。
- Projector：视觉 token 到 LLM embedding。
- ActionModel：DiT-L action head。
- FutureGuidence：cross-attention + shared RGB decoder。

如果用普通 DDP，每张卡都完整复制模型参数、梯度和 optimizer state。对于 7B 级 VLM + action head 来说显存压力很大。FSDP 的优势是把参数、梯度、optimizer state shard 到不同 GPU 上，在 forward/backward 时按需 all-gather，从而支持更大模型训练。

### 8.2 FSDP 配置

项目中支持：

```text
fsdp-full-shard
fsdp-shard-grad-op
```

实际训练常用 `fsdp-full-shard`，并使用：

- BF16 mixed precision。
- FSDP auto wrapping。
- activation checkpointing。
- rank0 full state dict 保存。

### 8.3 mixed precision

BF16 的好处：

- 比 FP32 显存占用低。
- 动态范围比 FP16 更大，更适合 LLM/VLM 训练。
- 在 A100/H100/新卡上通常有较好硬件支持。

注意点：

- 代码中会检查 BF16 支持。
- reduction 可以选择 BF16 或 FP32；FP32 reduction 更稳但通信/显存压力略高。

### 8.4 activation checkpointing

LLM transformer layer 的 activation 是显存大头。项目中没有直接用 HF 默认 gradient checkpointing，而是在 FSDP 下使用 non-reentrant checkpoint wrapper。

原理：

- forward 时不保存全部中间 activation。
- backward 时重新计算需要的 activation。
- 用计算换显存。

这对于 7B VLM full fine-tune 很重要。

### 8.5 optimizer group

FSDP strategy 中按参数名分组：

```text
backbone decay
backbone no_decay
head decay
head no_decay
```

其中：

- backbone：vision backbone + LLM backbone。
- head：projector、action model、future guidance 等。
- no_decay：bias、LayerNorm 等一维参数。

这样的好处是：

- backbone/head 可以用不同 lr。
- 对 bias/Norm 不做 weight decay，符合大模型 fine-tune 常规做法。

### 8.6 数据并行中的 fast pipeline 同步采样

fast RLDS pipeline 中，每个 dataset 有单独 iterator，然后按 mixture weights 采样 dataset index。

分布式训练时有一个细节：如果每个 rank 独立随机采样 dataset，可能出现一个 step 中不同 GPU 来自不同 dataset，导致：

- batch 统计不一致。
- mixture 权重在 global batch 维度不稳定。
- 不利于可复现。

因此实现中 rank0 采样 dataset index，然后 broadcast 给其他 rank，保证同一个 step 的所有 rank 从同一个数据源取 batch。

### 8.7 资源估计

#### 显存

训练显存主要由以下部分组成：

```text
模型参数 + 梯度 + optimizer state + activation + batch 数据 + temporary all-gather buffer
```

使用 FSDP + BF16 + activation checkpointing 后：

- 参数/梯度/optimizer state 被 shard。
- activation 通过 checkpointing 降低。
- per-device batch 32 是在 8 卡环境下平衡吞吐和显存后的设置。

如果面试官问如何迁移到更小显存 GPU，可以回答：

1. 降低 `per_device_batch_size`。
2. 增加 `grad_accumulation_steps` 保持 global batch。
3. 冻结 vision/LLM backbone，只训练 action head/FutureGuidence。
4. 降低 `repeated_diffusion_steps`。
5. 用更小的 DiT-B 而不是 DiT-L。
6. 减少 future RGB decoder 的分辨率或帧数。

#### 存储

实际文件大小：

- Colugo checkpoint：单个约 30.5 GiB。
- 多个 checkpoint + optimizer state + cache 很容易超过 100 GiB。
- `colugo_eval_cache/` 约 214 GiB。
- `libero_benchmark_runs/weights/` 约 146 GiB，包含多个 baseline 权重。

因此实验中需要：

- 定期清理失败/无效 eval cache。
- 保存关键 checkpoint，而不是每几百步保存一次。
- 评测前把 checkpoint copy 到本地盘，避免网络盘 I/O 抖动。

#### 评测时间

LIBERO-10 标准评测：

```text
10 tasks × 50 episodes = 500 episodes
```

Colugo 8 GPU 并行评测时，每个 worker 约 62-63 episodes。单个 episode 常见 10-20 秒级，完整评测大约十几分钟到几十分钟，取决于模型加载和任务难度。

### 8.8 计算资源估计的面试回答模板

> 我会先拆成训练和评测两部分估计。训练侧，核心是 7B 级 VLM + DiT-L action head，因此普通 DDP 会复制参数、梯度和 optimizer state，显存压力不现实，所以采用 FSDP full-shard、BF16 和 activation checkpointing。batch 方面按 `global_batch = per_device_batch × world_size × grad_accum` 计算，在 8 卡上用 32 per device 正好得到 256 global batch、梯度累积为 1。如果显存不够，就降低 per-device batch 并增加 grad accumulation。评测侧，LIBERO-10 是固定 500 episodes，天然可以按 episode shard 到 8 张卡；瓶颈主要是模型加载、MuJoCo 渲染和大 checkpoint I/O，所以我做了 checkpoint local copy 和 staggered loading。

## 9. LIBERO 评测设计

### 9.1 标准评测协议

LIBERO-10 评测：

```text
10 tasks
50 episodes per task
500 total episodes
```

每个 task 使用 benchmark 提供的 fixed initial states。这样不同模型之间可以公平比较。

### 9.2 并行评测方式

`eval_libero_colugo.py` 的核心设计：

```text
主进程：解析 task ids、episodes、GPU 列表
    -> 构建 assignments: (task_id, episode_idx)
    -> round-robin 分给 worker
    -> 每个 GPU 起一个 worker process

worker：
    -> 加载 Colugo checkpoint
    -> 创建 LIBERO env
    -> 按分配的 episode 执行 rollout
    -> 写 worker_xx_episodes.csv

主进程：
    -> merge worker CSV
    -> 生成 episodes.csv、task_scores.csv、summary.json
```

这样设计的好处：

- 评测任务天然 embarrassingly parallel。
- 每个 GPU 独立加载模型和仿真环境，互不阻塞。
- 即使某个 worker 失败，也能通过已有 CSV resume。

### 9.3 rollout 流程

每个 episode：

1. `env.reset()`。
2. 设置 benchmark 固定 initial state。
3. 先执行 `num_steps_wait=10` 的 dummy action，让环境稳定。
4. 读取 `agentview_image`。
5. 调用 `model.predict_action(image, instruction, unnorm_key)` 生成 action chunk。
6. 执行前 `open_loop_steps=8` 个动作。
7. 如果没有成功，则重新规划。
8. 达到 success 或 max steps 后结束。

### 9.4 为什么 action chunk 只执行前几步

模型一次生成 16 步 action chunk，但评测时默认只执行 8 步然后重新规划。

原因：

- 执行太少：模型调用频繁，评测慢；也可能动作不连续。
- 执行太多：open-loop 时间太长，误差累积，尤其在接触/抓取任务中容易偏离。
- `open_loop_steps=8` 是一个折中。

实验中也尝试过不同 open-loop steps，例如 4、8、16，结果显示过小或过大都可能影响成功率。

### 9.5 max steps 设置

默认 LIBERO-10 max steps 约 520，部分实验尝试 `max_steps=700`。

观察：延长 max steps 不一定显著提高成功率，因为很多失败不是“差一点但时间不够”，而是策略进入错误状态或抓取失败。延长 episode 可能只增加耗时。

### 9.6 结果记录

输出包括：

```text
episodes.csv        # 每个 episode 的 success、steps、elapsed、worker、gpu
task_scores.csv     # 每个 task 的 success_rate、mean steps
summary.json        # 总成功率、checkpoint、task 列表、commit hash
worker_*.log        # worker 日志
worker_*.stdout     # 加载和运行输出
videos/             # 可选保存 rollout 视频
```

这种记录方式的价值是：

- 可以定位失败集中在哪些 task。
- 可以复查某个 episode 的运行状态。
- 可以把 summary 和 checkpoint/config 对齐，避免结果和模型版本混淆。

## 10. 实验结果与分析

### 10.1 Colugo step-020000 epoch18 基线结果

完整 LIBERO-10：

```text
checkpoint: step-020000-epoch-18-loss=0.0713.pt
suite: libero_10
episodes: 500
successes: 396
success rate: 0.792
```

per-task：

| Task | 指令 | 成功率 |
|---:|---|---:|
| 0 | put both the alphabet soup and the tomato sauce in the basket | 0.86 |
| 1 | put both the cream cheese box and the butter in the basket | 0.96 |
| 2 | turn on the stove and put the moka pot on it | 0.92 |
| 3 | put the black bowl in the bottom drawer of the cabinet and close it | 0.70 |
| 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 0.82 |
| 5 | pick up the book and place it in the back compartment of the caddy | 0.96 |
| 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 0.64 |
| 7 | put both the alphabet soup and the cream cheese box in the basket | 0.98 |
| 8 | put both moka pots on the stove | 0.18 |
| 9 | put the yellow and white mug in the microwave and close it | 0.90 |

分析：

- 大部分 pick/place 类型任务表现较好，例如 task 1、5、7。
- task 8 是明显瓶颈，涉及两个 moka pot 和 stove，可能需要更精确的长程组合操作和接触控制。
- task 6 也偏低，说明在多物体空间关系约束下策略稳定性不足。

### 10.2 task 8 视频小测

对 task 8 进行了 10 episode 带视频的 rollout：

```text
successes: 2/10
success rate: 0.2
```

这个小测和 50 episode 的 0.18 基本一致，说明 task 8 低分不是偶然，而是稳定失败模式。

视频保存的意义：

- 可以检查是抓取失败、放置失败、物体碰撞，还是动作尺度问题。
- 可以判断是否需要数据增强、task-specific fine-tuning，还是动作后处理修正。

### 10.3 checkpoint sweep

多个 checkpoint 的 LIBERO-10 结果：

| Checkpoint | Success Rate |
|---|---:|
| step-000100 epoch00 loss=0.0340 | 0.858 |
| step-000200 epoch00 loss=0.0273 | 0.840 |
| step-001000 epoch00 loss=0.0274 | 0.872 |
| step-002000 epoch00 loss=0.0288 | 0.892 |
| step-002000 epoch00 loss=0.0271 | 0.874 |
| step-003000 epoch00 loss=0.0212 | 0.838 |
| step-005000 epoch01 loss=0.0206 | 0.864 |
| step-010000 epoch25 loss=0.0319 | 0.774 |
| step-020000 epoch18 loss=0.0713 | 0.792 |

观察：

- 训练 loss 低不一定代表 LIBERO success rate 高。
- 较早 checkpoint 反而可能更适合 LIBERO eval，可能存在 overfitting、数据分布偏移或训练目标与闭环成功率不完全一致的问题。
- step-002000 loss=0.0288 在默认 checkpoint sweep 中表现最好，达到 0.892；同一 checkpoint 在 `max_steps=700` 的单次评测变体中达到 0.894，因此面试中建议表述为“约 0.89，严格多 seed 平均 0.8832”。

面试中可以强调：

> 对机器人闭环控制来说，offline loss 和 online success rate 经常不完全一致。所以我没有只看训练 loss，而是做了 checkpoint sweep，用标准化 rollout 成功率选择模型，并进一步做多 seed 复评验证稳定性。

### 10.4 多 seed 稳定性

对 step-002000 loss=0.0288 做 10 seed 复评：

```text
rates = [0.884, 0.876, 0.892, 0.900, 0.876, 0.872, 0.882, 0.902, 0.868, 0.880]
mean  = 0.8832
min   = 0.868
max   = 0.902
std   ≈ 0.0109
```

分析：

- 成功率在 0.87 到 0.90 之间波动，标准差约 1.1%。
- 单次 0.892 不算偶然高分，模型稳定性较好。
- 多 seed 复评比单次结果更适合在面试和报告中展示。

### 10.5 多模型对照

verified LIBERO-10 对照中：

| Model | Successes | Episodes | Success Rate |
|---|---:|---:|---:|
| OpenVLA-OFT | 472 | 500 | 0.944 |
| WorldVLA | 458 | 500 | 0.916 |
| Colugo best sweep | 约 446 | 500 | 0.892 |

分析：

- Colugo 在当前设置下低于 OpenVLA-OFT 和 WorldVLA，但已经接近 0.89。
- 差距可能来自：
  - 专门的 LIBERO fine-tuning 程度不足。
  - action head/未来视觉辅助监督尚未完全调优。
  - wrist camera/proprio 使用方式与 baseline 不同。
  - 某些任务如 task 8 的长程组合操作仍是瓶颈。

面试中可以这样讲：

> 我没有只报一个绝对分数，而是把 Colugo 放到相同 LIBERO-10 评测协议下和 OpenVLA-OFT、WorldVLA 对比。这样能看出模型在哪些任务上接近 baseline，在哪些任务上还有 gap。这个对照也帮助我判断下一步优化应该优先放在 LIBERO-specific fine-tuning、wrist/proprio 输入以及 task 8 失败模式分析上。

## 11. 工程 trick 与踩坑

### 11.1 checkpoint 本地缓存

问题：checkpoint 单个约 31 GiB，如果 8 个 worker 同时从 `/root/autodl-fs` 读取，会产生严重 I/O 峰值，导致加载慢甚至失败。

解决：评测脚本先把 checkpoint copy 到本地 `colugo_eval_cache`，然后每个 worker 从本地盘读取。

面试表达：

> 这是典型的大模型评测工程问题。GPU 计算不是唯一瓶颈，模型加载阶段的网络盘 I/O 也会成为瓶颈。我通过本地缓存和加载错峰降低了 8 worker 同时读大文件的压力。

### 11.2 staggered loading

问题：8 个 worker 同时启动会同时：

- 初始化 Python/torch/transformers。
- 加载 31G checkpoint。
- 创建 MuJoCo/EGL 环境。
- 占用 CPU RAM 和磁盘 I/O。

解决：使用 `LOAD_STAGGER_SECONDS`，例如每个 worker 间隔 8 到 60 秒启动。

### 11.3 无头渲染

服务器没有显示器，需要配置：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=<gpu_id>
```

如果不设置，LIBERO/robosuite 可能无法 offscreen render。

### 11.4 gripper 语义差异

不同环境中 gripper 可能是：

```text
0/1
-1/+1
open/close 方向相反
```

Colugo 推理里针对 `calvin_deploy=True` 使用 -1/+1 阈值，否则使用 0/1。LIBERO 评测注释中也强调 LIBERO 数据保留 env-native -1/+1 gripper space。

这个细节很重要，因为 gripper 语义错了会导致模型看起来会移动，但永远抓不起来或放不开。

### 11.5 unnorm_key 显式传递

必须显式传：

```text
unnorm_key = libero_10_no_noops
stats_path = dataset_statistics_libero.json
```

否则如果模型 checkpoint 里有多个数据集 statistics，可能用错动作尺度。

### 11.6 per-episode 结果保留

不要只保存最终成功率，还要保存：

- task id
- episode id
- success
- steps
- exception
- elapsed time
- worker/gpu id

这样可以：

- 支持 resume。
- 统计 per-task 成功率。
- 定位某个 GPU 或某个 task 的异常。
- 做多 seed 聚合。

### 11.7 用视频定位失败模式

对低分 task 保存视频，比盲目调参有效。比如 task 8 只有约 0.18-0.20 成功率，通过视频可以判断失败是：

- 没抓到 moka pot。
- 抓起但放置位置偏。
- 两个物体顺序错误。
- stove interaction 失败。
- action scale / gripper 后处理错误。

### 11.8 训练 loss 与闭环成功率不一致

checkpoint sweep 显示 loss 更低的 checkpoint 不一定 success rate 更高。这是机器人模仿学习常见现象：

- offline loss 是逐步动作拟合。
- online success 是闭环长期滚动结果。
- 小误差会累积。
- 多模态动作会让 MSE 类目标和成功率不完全一致。

因此需要在线 rollout 评测作为最终选择依据。

## 12. 面试讲法

### 12.1 2 分钟版

> 我做的这个项目是围绕 Colugo 这种连续动作 VLA 模型，把它接到 CALVIN 和 LIBERO 机器人仿真 benchmark 上，完成数据处理、分布式训练、闭环评测和结果分析。模型上，Colugo 基于 OpenVLA/Prismatic 的 VLM backbone，从图像和语言指令得到 hidden states，然后用 Future Guidance 预测 fast/slow future tokens，并用 DiT 风格 action model 通过 flow matching 生成 16 步连续动作 chunk。训练时除了 action loss，还加了 future RGB reconstruction loss，让中间表征具备预测未来状态变化的能力。
>
> 工程上，我重点做了 LIBERO-10 的 8 GPU 并行评测脚本，一张 GPU 一个 worker，把 10 个任务 × 50 个 episode 分片跑完，并保存 per-episode、per-task 和 summary 结果。我还处理了 MuJoCo EGL 无头渲染、31G checkpoint 的本地缓存、worker staggered loading、动作反归一化和 gripper 语义差异等问题。实验上，Colugo 在 LIBERO-10 上最好的 checkpoint 达到约 0.892 success rate，10 seed 复评平均约 0.883；我还和 OpenVLA-OFT 0.944、WorldVLA 0.916 做了对照，分析出 task 8 是主要失败瓶颈。

### 12.2 5 分钟版

可以按以下结构讲：

1. **背景**：VLA 要从 RGB + language 输出连续动作，仿真 benchmark 用来标准化验证。
2. **模型**：OpenVLA/Prismatic backbone + Colugo FutureGuidence + DiT action flow model。
3. **数据**：RLDS/TFDS，构造 action chunk 和 future RGB target，保存 q01/q99 statistics。
4. **训练**：8 GPU FSDP，BF16，activation checkpoint，global batch 256，per GPU 32，head lr 1e-4，backbone lr 1e-5。
5. **评测**：LIBERO-10 500 episodes，一 GPU 一 worker，open-loop action chunk replan，保存 CSV/JSON/video。
6. **结果**：best checkpoint 0.892，10 seed mean 0.8832，task 8 是瓶颈，和 OpenVLA-OFT/WorldVLA 对照。
7. **工程经验**：checkpoint cache、stagger loading、EGL、gripper 语义、unnorm key、多 seed。

### 12.3 深入版：如果面试官是机器人/VLA 方向

重点讲：

- 为什么 action chunk 能降低推理调用频率，但 open-loop steps 不能太长。
- 为什么 future RGB auxiliary loss 可以作为时序表征正则。
- 为什么 flow matching 适合连续 action generation。
- 为什么 offline loss 和 online success rate 不一致。
- 为什么必须做 per-task 和 multi-seed 分析。

### 12.4 深入版：如果面试官是系统/分布式方向

重点讲：

- FSDP 相比 DDP 如何降低显存。
- BF16 mixed precision 和 activation checkpointing 的取舍。
- global batch / per-device batch / grad accumulation 的计算。
- 大 checkpoint I/O 和多 worker 加载峰值如何处理。
- fast data pipeline 中 rank0 broadcast dataset index 的原因。

## 13. 面试高频追问与推荐回答

### Q1：你这个项目最大的技术难点是什么？

推荐回答：

> 最大难点不是单个模型 forward，而是把 VLA 模型真正放到仿真 benchmark 里做可复现闭环评测。这里有很多容易导致结果失真的细节：动作归一化 statistics、gripper 语义、LIBERO initial state、MuJoCo EGL 渲染、action chunk 执行步数、大 checkpoint 并行加载等。任何一个细节错了，模型可能看起来能跑但成功率很低。我做的工作就是把这些环节标准化，并通过 per-episode log、video 和 multi-seed 验证结果可信。

### Q2：Colugo 和 OpenVLA 的区别是什么？

推荐回答：

> OpenVLA 原始路线更偏向把 action 离散成 token 或通过标准 VLA head 输出动作。Colugo 在 VLM backbone 上增加连续动作生成模块，用 DiT/flow matching 生成 action chunk，并引入 FutureGuidence，从 VLM hidden states 中抽取 fast/slow tokens，通过 future RGB reconstruction 让条件表征包含未来状态变化信息。简单说，Colugo 不只是“看到当前图像输出下一步动作”，而是希望通过 future guidance 改善动作生成的时序一致性。

### Q3：为什么要预测 future RGB？推理时又看不到未来，这不是作弊吗？

推荐回答：

> 不是作弊，因为 future RGB 只在训练时作为辅助监督。推理时不会输入未来图像，也不会依赖真实未来帧。它的作用类似 self-supervised auxiliary task：让中间 tokens 学会编码“当前动作应该导致什么样的视觉变化”。对于机器人控制，动作和未来状态变化强相关，所以这个辅助目标可以帮助 action head 学到更有物理意义的条件表征。

### Q4：为什么用 flow matching / diffusion action head，而不是直接 MSE 回归动作？

推荐回答：

> 直接 MSE 回归适合单模态动作，但机器人任务经常有多模态策略，比如可以从左侧或右侧抓取。MSE 会把多个合理动作平均，可能得到不合理动作。flow matching/diffusion 通过从噪声生成动作分布，理论上更适合建模多模态连续动作。同时它可以一次生成 action chunk，提升推理效率。

### Q5：你怎么评估模型好坏？为什么不只看训练 loss？

推荐回答：

> 机器人控制最终要看闭环成功率。训练 loss 是 offline action fitting，和 online rollout success 不完全一致，因为 rollout 会产生分布偏移和误差累积。我做了 LIBERO-10 的 500-episode 标准评测，并保留 per-task 分数。checkpoint sweep 显示 loss 更低的 checkpoint 不一定成功率更高，所以最终选择模型要以在线评测为主。

### Q6：为什么 task 8 表现很差？你会怎么改？

推荐回答：

> task 8 是“put both moka pots on the stove”，需要连续操作两个相似物体，并且要准确放到 stove 上，长程组合和接触精度都更难。它的失败可能来自抓取失败、目标位置偏差、第二个物体操作时状态分布偏移等。我会先通过失败视频分类定位主要失败原因；如果是视觉定位问题，可以加入 wrist/proprio 或增强对应任务数据；如果是动作尺度/接触问题，可以检查 gripper 后处理和 action unnormalization；如果是长程规划问题，可以缩短 open-loop steps 或引入更频繁 replan。

### Q7：FSDP 的收益是什么？

推荐回答：

> DDP 会在每张卡上复制完整模型、梯度和 optimizer state；对于 7B 级 VLM 加 action head，显存压力很大。FSDP 把参数、梯度、optimizer state shard 到多张 GPU 上，forward/backward 时按需 all-gather。配合 BF16 和 activation checkpointing，可以在 8 卡上做 full fine-tune 或较大规模 action head 训练。

### Q8：global batch size 是怎么算的？

推荐回答：

> 公式是 `global_batch = per_device_batch × world_size × grad_accumulation_steps`。我这里 8 卡、每卡 batch 32、global batch 256，所以梯度累积是 1。如果换成小显存卡，可以把每卡 batch 降到 16，然后 grad accumulation 设为 2，保持 global batch 不变。

### Q9：为什么评测要一 GPU 一个 worker？

推荐回答：

> LIBERO rollout 之间基本独立，天然适合 episode-level parallelism。一 GPU 一个 worker 可以让每个 worker 独立加载模型和环境，把 500 episodes 分片执行。这样比单进程串行快很多，也方便记录 worker-level log 和失败恢复。

### Q10：你做过哪些可靠性控制？

推荐回答：

> 第一，固定 LIBERO benchmark initial states 和 seed；第二，保存每个 episode 的 CSV，而不是只保存总分；第三，支持 resume，避免中断后重复跑；第四，保存失败视频定位问题；第五，对 best checkpoint 做 10 seed 复评，确认分数不是偶然；第六，把 checkpoint、stats_path、unnorm_key、commit hash 都写入 summary，保证结果可追溯。

### Q11：如果让你继续优化，你会做什么？

推荐回答：

> 我会优先做四件事：第一，把 LIBERO fine-tuning patch 合入主代码，直接用 modified LIBERO RLDS 做针对性 fine-tune；第二，围绕 task 8 做失败视频分类和 targeted data augmentation；第三，系统比较 open_loop_steps、max_steps、inference timesteps、gripper threshold 对成功率的影响；第四，引入 wrist camera/proprio，对比只用 agentview 的设置，缩小和 OpenVLA-OFT/WorldVLA 的差距。

## 14. 简历 bullet points

可以根据岗位选择以下 bullet：

- 基于 Colugo/OpenVLA/Prismatic 搭建 VLA 机器人仿真实验管线，完成 CALVIN/LIBERO 数据适配、训练配置、分布式训练和闭环评测。
- 设计并实现 Colugo 在 LIBERO-10 上的 8 GPU 并行评测流程，支持 episode sharding、resume、per-task/per-episode logging、视频保存和 summary 聚合。
- 基于 PyTorch FSDP 进行 7B 级 VLA 模型训练配置，使用 BF16 mixed precision、activation checkpointing、backbone/head 分组学习率和 global batch 256 的训练设置。
- 处理 RLDS/TFDS 数据管线，构造 16-step action chunk、future RGB auxiliary targets，并维护 q01/q99 dataset statistics 用于动作反归一化。
- 对 Colugo 多个 checkpoint 进行 LIBERO-10 500-episode sweep，best checkpoint 达到约 0.892 success rate，并通过 10 seed 复评验证平均成功率约 0.883。
- 搭建多模型 LIBERO-10 对照评测环境，对比 OpenVLA-OFT、WorldVLA、UniVLA、OpenPI/pi0 等 baseline 的权重、脚本和结果。
- 优化大模型评测工程细节，包括 31 GiB checkpoint 本地缓存、worker staggered loading、MuJoCo EGL 无头渲染和 gripper/action unnormalization 适配。

## 15. 后续改进方向

### 15.1 合入 LIBERO fine-tuning

当前 `libero_diff/` 已整理 patch 草案，下一步可以合入 Colugo 主树：

- 注册 LIBERO no-noops 数据集。
- 使用 `modified_libero_rlds` 训练。
- 保存 LIBERO-specific checkpoint。
- 重新跑 LIBERO-10 标准评测。

预期收益：减少 CALVIN/OXE 到 LIBERO 的 domain gap。

### 15.2 针对 task 8 的 failure-driven debugging

对 task 8 视频进行分类：

```text
抓取失败
抓取成功但放置失败
第一个 pot 成功、第二个失败
stove interaction 失败
物体碰撞或状态偏移
```

然后针对主要失败模式优化。

### 15.3 系统化 ablation

建议做：

- `open_loop_steps = 4 / 8 / 16`
- `max_steps = 520 / 700`
- `repeated_diffusion_steps = 8 / 16`
- `obs_loss_weight = 0.1 / 0.3 / 1.0`
- `DiT-B` vs `DiT-L`
- with/without future RGB auxiliary loss
- with/without wrist camera/proprio

### 15.4 更严格的统计报告

当前已有 10 seed 复评，后续可以进一步：

- 对 per-task success rate 给 confidence interval。
- 对不同 checkpoint 做 paired comparison。
- 聚合失败视频标签，给出 failure taxonomy。

### 15.5 代码发布和复现

发布到 GitHub 前建议：

- 删除大 checkpoint、cache、权重文件。
- 保留核心源码、patch、脚本、README 和小型示例配置。
- 用 `.gitignore` 排除 `*.pt`、`*.pth`、`*.safetensors`、`libero_benchmark_runs/weights`、`colugo_eval_cache` 等。
- 写清楚环境、数据下载、训练命令、评测命令和结果复现路径。

## 16. 面试收尾总结

如果最后让你总结项目价值，可以这样说：

> 这个项目让我比较完整地经历了 VLA 模型从数据到训练再到仿真闭环评测的全过程。技术上，我理解并实践了 VLM backbone、flow matching action head、future guidance auxiliary loss 和 FSDP 分布式训练；工程上，我解决了 benchmark 适配、大 checkpoint I/O、无头渲染、动作归一化和多 GPU rollout 等问题；实验上，我不是只跑单次结果，而是做了 checkpoint sweep、多 seed 复评和多模型对照。这个过程让我对机器人学习项目中“模型、数据、系统、评测”四个环节的耦合有了比较深的理解。
