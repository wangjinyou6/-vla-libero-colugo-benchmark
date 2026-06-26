# Colugo 数据处理、混合数据对齐与训练配置面试文档

> 定位：这份文档专门补齐“模型架构和算法之外”的部分，重点讲清楚数据从异构机器人数据集进入 Colugo 训练前经历了什么、不同模态和时间步如何对齐、混合数据配比怎么生效、训练时为什么这样设置，以及这些设置对应的算力/显存含义。

## 1. 面试中先给出的总回答

如果面试官问“你们的数据处理和训练到底怎么做”，可以先用下面这段话概括：

> 我们把不同来源的机器人数据统一成一个 RLDS/OXE 风格的中间协议：每条 trajectory 先通过 dataset registry 把原始图像、语言、状态、动作字段映射成统一 key；再把动作统一到 end-effector delta pose + gripper 的语义，并用每个数据集自己的 q01/q99 统计量归一化到 `[-1, 1]`。训练样本以当前时刻图像和语言为条件，取当前到未来 16 步动作作为 action chunk，同时从同一段 trajectory 中抽取 8 个 fast future RGB 和 2 个 slow future RGB 作为 FutureGuidence 的辅助监督。混合数据时，慢速 pipeline 使用 TFDS interleave，快速 pipeline 使用每个数据集一个 iterator 并按 mixture weight 抽 batch；LIBERO fine-tuning 里四个 suite 设成 1:1:1:1，是为了避免某个 suite 因样本量更大而压过其它 suite。训练用 8 卡 FSDP full-shard、BF16、activation checkpointing、global batch 256，action head 侧用 `repeated_diffusion_steps=16` 增加 flow matching 时间点监督密度。

更短的回答：

> 关键不是简单拼数据，而是先对齐“字段协议、动作语义、时间窗口和归一化统计”，再在标准 batch contract 上训练 Colugo 的 VLM + FutureGuidence + DiT action head。

## 2. 源码地图

| 问题 | 主要源码 |
|---|---|
| 训练入口如何接数据 | `sources/Colugo/scripts/train.py` |
| 数据集和 collator 如何创建 | `sources/Colugo/prismatic/vla/materialize.py` |
| RLDS batch 如何转成 Colugo batch | `sources/Colugo/prismatic/vla/datasets/datasets.py` |
| fast mixture pipeline 如何抽数据集 | `sources/Colugo/prismatic/vla/datasets/fast_datasets.py` |
| TFDS/RLDS 如何读取、标准化、interleave | `sources/Colugo/prismatic/vla/datasets/rlds/dataset.py` |
| 轨迹级时间窗口、action chunk、future obs | `sources/Colugo/prismatic/vla/datasets/rlds/traj_transforms.py` |
| 动作/状态归一化和 dataset statistics | `sources/Colugo/prismatic/vla/datasets/rlds/utils/data_utils.py` |
| OXE 数据集字段注册 | `sources/Colugo/prismatic/vla/datasets/rlds/oxe/configs.py` |
| 混合数据配比注册 | `sources/Colugo/prismatic/vla/datasets/rlds/oxe/mixtures.py` |
| LIBERO fine-tuning 注册草案 | `patches/libero_diff/files/prismatic/vla/datasets/rlds/oxe/*.py` |
| CALVIN LeRobot 转 RLDS | `sources/Colugo/scripts/convert_calvin_lerobot_to_rlds.py` |
| Colugo forward 使用哪些 batch 字段 | `sources/Colugo/vla/vla.py` |
| FSDP、LR group、checkpoint 保存 | `sources/Colugo/training/strategies/fsdp.py` |
| 训练 loop 如何传 batch | `sources/Colugo/training/strategies/base_strategy_colugo.py` |
| LIBERO 评测如何反归一化/执行 action chunk | `sources/Colugo/scripts/eval_libero_colugo.py` |

## 3. 数据流总览

### 3.1 从原始数据到训练 batch

完整数据路径可以抽象成：

```text
原始 TFDS/RLDS 或 LeRobot 数据
  -> dataset registry: 每个数据集声明图像/状态/动作/语言字段
  -> standardize_fn: 修正数据集私有 schema 和 action 语义
  -> restructure: 统一成 observation / task / action / dataset_name
  -> per-dataset statistics: mean/std/min/max/q01/q99
  -> normalize_action_and_proprio: 动作和 proprio 归一化
  -> chunk_act_obs: 当前 obs + 未来 action chunk + 未来 RGB 索引
  -> frame transforms: decode / resize / optional image augmentation
  -> RLDSBatchTransform: 构造 prompt、当前图像、future RGB target、actions
  -> PaddedCollatorForActionPrediction: pad token、stack 图像/动作/未来帧
  -> Colugo.forward: VLM hidden states + FutureGuidence + DiT action model
```

源码中，`scripts/train.py` 通过 `get_vla_dataset_and_collator(...)` 创建数据集，并显式传入：

```python
future_action_window_size=cfg.Ta - 1,
past_action_window_size=0,
data_pipeline=cfg.vla.data_pipeline,
fast_shuffle_buffer_size=cfg.vla.fast_shuffle_buffer_size,
```

所以当前主设置下，一个样本不是单步 action，而是：

```text
当前图像 + 当前语言指令
  -> 未来 16 步 action chunk
  -> 8 帧 fast future RGB target
  -> 2 帧 slow future RGB target
```

### 3.2 Colugo 训练 batch 的字段契约

`RLDSBatchTransform` 和 `PaddedCollatorForActionPrediction` 最终输出的核心字段如下：

| 字段 | 典型 shape | 作用 |
|---|---:|---|
| `pixel_values` | `[B, 3, 224, 224]` 或图像 dict | 当前观测，走 VLM vision backbone |
| `input_ids` | `[B, L]` | prompt token，形如 “What action should the robot take to ...?” |
| `attention_mask` | `[B, L]` | 文本 padding mask |
| `actions` | `[B, 16, 7]` | 当前步到未来 15 步的连续动作 chunk |
| `action_masks` | `[B, 16]` | 边界处 action 是否真实有效，当前训练 forward 尚未实际用于 loss mask |
| `fast_future_pixel_values["rgb"]` | `[B, 8, 3, 224, 224]` | FutureGuidence 的密集未来 RGB 监督 |
| `slow_future_pixel_values["rgb"]` | `[B, 2, 3, 224, 224]` | FutureGuidence 的稀疏未来 RGB 监督 |
| `dataset_names` | `B` 个字符串 | 记录样本来源，便于统计/调试 |

这里有一个容易被问到的点：当前图像和 future RGB 的 transform 不完全一样。

- 当前图像使用 VLM 自己的 `image_transform`，要匹配 DINO/SigLIP backbone 的输入分布。
- future RGB target 使用 `Resize -> CenterCrop -> ToTensor`，作为 RGB decoder 的 MSE target。

这样设置的原因是：当前图像是 VLM 表征输入，future 图像是辅助重建目标，二者服务的模块不同，不必强制共用同一套 normalization。

## 4. 异构数据集如何对齐

异构数据集的难点不是“文件格式不同”这么简单，而是下面几类不一致：

- 图像字段名不同：有的叫 `image`，有的叫 `image_0`，有的叫 `rgb_static`。
- 摄像头数量不同：有的数据集有外部相机，有的有 wrist camera，有的缺某个视角。
- 动作语义不同：delta EEF、absolute EEF、joint delta、gripper 连续/二值语义不同。
- 语言字段不同：有的在 trajectory 级别，有的在 step 级别，有的字段名不同。
- 采样频率/episode 长度不同：同样的 16 步在不同数据集里代表的真实时间可能不同。
- 动作尺度不同：不同机器人、不同控制器的 raw action 范围不能直接混在一起。

Colugo 的处理思路是：先把每个数据集投影到统一协议，再让模型只看统一协议。

### 4.1 字段对齐：dataset registry

`oxe/configs.py` 为每个数据集声明一份配置，核心是：

```python
"bridge_orig": {
    "image_obs_keys": {"primary": "image_0", "secondary": "image_1", "wrist": None},
    "state_obs_keys": ["EEF_state", None, "gripper_state"],
    "action_encoding": ActionEncoding.EEF_POS,
}
```

这类配置的作用是把原始字段映射为统一字段：

```text
raw image key   -> observation.image_primary / image_wrist / ...
raw state key   -> observation.proprio
raw action key  -> action
raw language    -> task.language_instruction
```

`make_dataset_from_rlds(...)` 中的 `restructure` 会执行这个映射，并把输出统一成：

```text
trajectory = {
  "observation": {...},
  "task": {"language_instruction": ...},
  "action": float32 action,
  "dataset_name": repeated dataset name,
}
```

面试中可以强调：

> 我们没有让模型直接处理每个数据集的私有 schema，而是通过 registry 把 heterogeneous schema 转成统一 contract。这样模型代码和训练 loop 不需要知道样本来自 Bridge、RT-1、CALVIN 还是 LIBERO。

### 4.2 摄像头对齐：当前主线只用 primary view

Colugo 的 RLDS 初始化里传的是：

```python
load_camera_views=("primary",)
load_depth=False
load_proprio=False
load_language=True
```

也就是说，虽然 registry 里有 `secondary`、`wrist` 等字段，当前主训练/评测路径主要加载 `image_primary` 作为 VLM 的图像输入。

这样做有三个工程理由：

1. OpenVLA/Prismatic 主干本来就是单图像 VLM 输入，直接用 primary view 最稳定。
2. 多视角会显著增加视觉 token、显存和 batch collate 复杂度。
3. LIBERO 评测时使用的是 `agentview_image`，训练侧 primary view 更容易和评测侧对齐。

LIBERO patch 中配置了：

```python
"image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"}
```

但只要 `load_camera_views=("primary",)` 不改，训练实际仍只消费 primary view。面试中如果被问“为什么不用 wrist”，可以回答：

> 当前这条 Colugo 管线优先保持和 OpenVLA-style 单图像输入兼容，先用 primary view 建立稳定 baseline；wrist view 可以作为后续扩展，但需要同步改 image transform、collator、VLM 输入协议和评测侧观测选择，否则会引入额外变量。

### 4.3 语言对齐：统一成 instruction prompt

原始语言字段通过 `language_key="language_instruction"` 进入 `task.language_instruction`。`RLDSBatchTransform` 里会把它 lower-case 后写成固定 prompt：

```text
What action should the robot take to {instruction}?
```

为什么要固定 prompt：

- 让不同数据集的语言都落在同一 VLM 对话模板里。
- 保持训练和推理 prompt 一致。
- 让 cognition feature 始终对应“看到当前图像和指令后，下一步应该做什么”的位置。

此外，trajectory transform 设置了 `skip_unlabeled=True`，没有语言标签的数据会被过滤。这样做是因为 Colugo 是 language-conditioned policy，没有语言时如果强行训练，会让模型学习到“空指令也能动作”的错误条件分布。

### 4.4 动作语义对齐：只接受可解释的 EEF action

`oxe/materialize.py` 只允许部分 action encoding：

```text
EEF_POS      : delta xyz + delta rpy + gripper
EEF_R6       : delta xyz + rotation-6D + gripper
ABS_EEF_POS  : absolute xyz/rpy + gripper
```

当前 Colugo 主线的 `action_dim=7`，LIBERO/CALVIN/Bridge 这类训练和评测都落在 7 维动作：

```text
[x, y, z, roll, pitch, yaw, gripper]
```

这里的“对齐”不是把所有机器人 raw action 变成完全同单位的物理量，而是先对齐语义：

- 前 6 维表示末端执行器位姿控制相关量。
- 最后一维表示 gripper。
- 相对动作维度按连续值归一化。
- gripper 维度按二值/环境原生语义保留，不做 q99 连续归一化。

为什么不把所有数据集强行用一个全局 raw scale？因为不同机器人控制器、采样频率和 workspace 范围不同，全局 raw scale 会让大尺度机器人主导 loss。更稳妥的做法是：每个数据集保存自己的 statistics，训练在 normalized action space 里混合，推理时用目标数据集的 `unnorm_key` 反归一化。

### 4.5 归一化对齐：q01/q99 到 `[-1, 1]`

当前数据管线使用：

```python
action_proprio_normalization_type=NormalizationType.BOUNDS_Q99
```

核心公式是：

```text
normalized = clip(2 * (x - q01) / (q99 - q01 + eps) - 1, -1, 1)
```

选择 q01/q99 而不是 min/max 的原因：

- 机器人数据里常有异常动作、记录噪声或极端 reset 动作。
- min/max 容易被极端值拉宽，使大多数正常动作落在很窄区间。
- q01/q99 保留绝大多数动作范围，同时降低 outlier 对训练 scale 的影响。

gripper 维度通过 `action_normalization_mask` 设置为不归一化。LIBERO 的 stats 中可以看到：

```text
mask = [True, True, True, True, True, True, False]
```

也就是说，前 6 维走 q99 连续归一化，最后 gripper 不走连续反归一化。

### 4.6 dataset statistics 和 `unnorm_key`

训练时 rank 0 会调用：

```python
save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)
```

保存 `dataset_statistics.json`。推理时 `Colugo.predict_action(...)` 会：

1. 先得到 DiT 输出的 normalized action。
2. 按 `unnorm_key` 取对应数据集的 `q01/q99/mask`。
3. 对 `mask=True` 的维度反归一化。
4. 对 gripper 维度按目标环境语义 threshold。

多数据集训练时必须传 `unnorm_key`。例如 LIBERO 评测脚本默认：

```text
--unnorm_key libero_10_no_noops
--stats_path dataset_statistics_libero.json
```

如果 `unnorm_key` 传错，模型输出的 normalized action 会用错误数据集的 scale 反归一化，闭环成功率会严重下降。这是 VLA 项目里非常常见也非常隐蔽的 bug。

## 5. 时间对齐：图像、动作、未来帧怎么对应

### 5.1 当前时刻定义

在 Colugo RLDS 主线里，时间对齐以 trajectory step index 为准。对一个 base timestep `t`：

```text
当前图像      : obs[t]
当前语言      : instruction[t] 或 trajectory-level instruction
动作 chunk   : action[t], action[t+1], ..., action[t+15]
未来 RGB     : 从 obs[t+1] 到 obs[t+15] 中抽样
```

也就是说，训练样本表达的是：

> 在当前图像和语言条件下，预测接下来一段短 horizon 的连续控制动作，同时让中间 guidance tokens 具备预测未来视觉变化的能力。

### 5.2 `Ta=16` 和 action chunk

训练脚本中 `Ta=16`，数据集创建时传 `future_action_window_size=Ta-1=15`，`past_action_window_size=0`。因此 `chunk_act_obs(...)` 为每个 timestep 构造：

```text
action_chunk_indices = [0, 1, 2, ..., 15] + t
```

最终进入模型的 `actions` 是 `[B, 16, 7]`。`Colugo.forward(...)` 里又取：

```python
actions_future = actions[:, -self.Ta :, :]
```

因为当前没有 past action，所以这 16 步就是完整的当前+未来动作窗口。

为什么是 16 步：

- 太短会退化成单步 BC，模型没有短期规划能力。
- 太长会让 action diffusion/flow head 更难拟合，而且未来 RGB target 更容易跨越任务阶段。
- 16 步是机器人 VLA 里常见的折中：训练时学短 horizon，评测时再闭环滚动执行。

LIBERO 评测中模型一次生成 16 步，但脚本只把前 `open_loop_steps` 步放进 action queue 执行；queue 用完后重新看图像、重新规划。这样避免纯 open-loop 执行太久导致误差积累。

### 5.3 future RGB 的 fast/slow 时间点

`traj_transforms.chunk_act_obs(...)` 里固定构造 8 个 fast future observation 时间点。当前 `future_action_window_size=15` 时，内部索引是：

```text
future_obs_column_indices = [0, 1, 3, 5, 7, 9, 11, 13, 15]
```

第 0 个是当前帧 `obs[t]`，后 8 个是 future 帧：

```text
fast future RGB = obs[t+1], obs[t+3], obs[t+5], obs[t+7], obs[t+9], obs[t+11], obs[t+13], obs[t+15]
```

`RLDSBatchTransform` 会把第 0 帧拿来当当前图像，剩下 8 帧作为 `fast_future_pixel_values`。

slow future 则从 fast future 中取第 4 和第 8 个：

```text
slow future RGB = obs[t+7], obs[t+15]
```

也就是一个中期帧和一个 horizon 末端帧。

为什么这样设置：

- fast future 提供更密的视觉变化监督，帮助 tokens 捕捉短期运动趋势。
- slow future 提供更粗粒度的阶段/终点监督，避免只关注局部像素变化。
- 不用所有 16 帧，是为了控制显存和 decoder 计算量。
- 抽样覆盖整个 action horizon，而不是只看下一帧，这更符合 action chunk 的预测范围。

### 5.4 episode 边界怎么处理

训练样本经常会落在 episode 开头或结尾附近。如果简单索引 `t+15`，就会越界。`chunk_act_obs(...)` 的处理逻辑是：

- observation index 会 clamp 到合法范围，并记录 `pad_mask`。
- action index 会 clamp 到 `[0, goal_timestep]`。
- 对超过目标时间的未来 action，会替换成 neutral action。
- 相对动作的 neutral 是“反归一化后为 0”的动作。
- 绝对动作的 neutral 是重复最后有效动作。

这个处理很重要，因为 action chunk 训练不应该因为 episode 末尾缺未来步就产生随机 label。边界处更合理的监督是：任务完成后保持不动或保持 gripper 状态。

一个实现细节需要讲准确：当前代码确实生成并 collate 了 `action_masks`，训练 loop 也把它传进 `Colugo.forward(...)`；但当前 `Colugo.forward(...)` 中 action loss 没有实际使用这个 mask。也就是说，当前版本边界处理主要依赖 neutral action，而不是 loss masking。面试中如果被追问，可以主动说这是后续可优化点：把 `action_masks` 接入 action loss，显式忽略无效 future step。

### 5.5 物理时间和不同 fps 怎么办

Colugo 的 RLDS/OXE 主线默认按 step index 对齐，而不是按真实秒数重采样。原因是：

- 大多数 OXE/RLDS 数据已经把 observation 和 action 按控制步组织好。
- 模型学习的是 policy step，而不是视频预测模型里的严格物理时间。
- 评测时也是环境 step 闭环执行，step-level 对齐更直接。

但如果使用 LeRobot 视频文件形式的数据，则需要显式按 timestamp 取视频帧。本机工作区里另有 StarVLA/GR00T-style 探索代码采用这种逻辑：`get_video(...)` 会用 action/state 的 `timestamp` 生成 `video_timestamp`，再通过 `get_frames_by_timestamps(...)` 从视频中取帧。它不是这个 release 仓库的主线源码，只作为“视频和低维控制分开存储时如何对齐”的思路参考。

面试中可以这样区分：

> RLDS 主线假设数据已经是 step-synchronized，所以用 step index 对齐；LeRobot 视频主线如果视频是单独 mp4，则要用 timestamp 对齐。两者本质都是保证同一个 base step 下的图像、语言、状态和未来动作来自同一条 trajectory 的同一段时间窗口。

## 6. 混合数据配比怎么生效

### 6.1 mixture registry

`oxe/mixtures.py` 里维护了不同数据混合方案。例如：

```python
"oxe_magic_soup_local": [
    ("fractal20220817_data", 4.0),
    ("kuka", 4.0),
    ("bridge", 4.0),
    ("jaco_play", 1.0),
    ("toto", 1.0),
    ("furniture_bench_dataset_converted_externally_to_rlds", 1.0),
    ("bc_z", 1.0),
]
```

如果使用 fast pipeline，这些 weight 会被归一化后直接作为“每个 batch 抽哪个数据集”的概率。所以上面这个 mix 的概率大致是：

| Dataset | Weight | Fast pipeline probability |
|---|---:|---:|
| fractal20220817_data | 4 | 25.00% |
| kuka | 4 | 25.00% |
| bridge | 4 | 25.00% |
| jaco_play | 1 | 6.25% |
| toto | 1 | 6.25% |
| furniture_bench | 1 | 6.25% |
| bc_z | 1 | 6.25% |

这样设计的逻辑是：核心目标域或高质量大数据集给更高概率，小数据集保留一定多样性但不让它们主导训练。

### 6.2 LIBERO 的配比

LIBERO fine-tuning patch 中注册了：

```python
"libero": [
    ("libero_10_no_noops", 1.0),
    ("libero_goal_no_noops", 1.0),
    ("libero_object_no_noops", 1.0),
    ("libero_spatial_no_noops", 1.0),
]
```

在 fast pipeline 下就是四个 suite 约 25% / 25% / 25% / 25%。

为什么不是按样本量自然采样：

- LIBERO 的不同 suite 代表不同泛化维度：spatial、object、goal、long-horizon 10 tasks。
- 如果按 transitions 数量采样，样本更多的 suite 会占更高比例，导致模型偏向某类任务。
- 面试/benchmark 更关心 suite-level 的任务泛化，而不是让某个大 suite 的 loss 更低。
- 等权采样可以让每个 suite 都稳定出现在 batch 中。

### 6.3 slow pipeline vs fast pipeline

Colugo 里有两条数据 pipeline：

#### slow pipeline

`RLDSDataset` 调 `make_interleaved_dataset(...)`，内部使用：

```python
dl.DLataset.sample_from_datasets(datasets, sample_weights)
```

并且配置里有 `balance_weights=True`。这会把 declared weight 乘以数据集大小后再归一化。直观效果是：如果 declared weight 一样，一个“epoch”的期望含义更接近每个 primary dataset 都被遍历一遍。

优点：更接近 TFDS/RLDS 原生 interleave 语义。

缺点：多数据集时全局 shuffle buffer 和 TF pipeline 更重，调试/内存更麻烦。

#### fast pipeline

`FastRLDSDataset` 是一套 UniAct-style per-dataset iterator：

```text
每个数据集单独 make_dataset_from_rlds
每个数据集单独 apply_trajectory_transforms / shuffle / frame_transform
训练时先按 sample_weights 抽 dataset_idx
然后从该数据集自己的 DataLoader 取一个 batch
```

分布式训练时，rank 0 采样 `dataset_idx`，再 broadcast 给其它 rank。这一点很重要：

- 如果每张 GPU 独立抽数据集，同一个 optimizer step 内不同 rank 的数据源可能差异很大。
- broadcast 后，所有 rank 在同一步训练同一个数据集来源的 batch，loss 分布更一致，debug 也更容易。

fast pipeline 的优点是：

- 每个数据集独立 shuffle buffer，内存压力小。
- 可以直接控制“每个 batch 来自哪个数据集”。
- 对 fine-tuning 的小/中规模 mixture 更好调。

代价是：

- 一个 batch 内通常来自同一数据集，不是样本级混合。
- 如果某个数据集 iterator 读盘慢，会导致对应 batch step 慢。

当前 LIBERO/CALVIN fine-tuning 使用 fast pipeline，是因为它更适合单机 8 卡、局部数据、明确 mixture 权重的工程场景。

## 7. 训练方法怎么和数据设置配合

### 7.1 训练主配置

LIBERO fine-tuning 草案脚本 `patches/libero_diff/files/finetune_libero.sh` 的核心配置是：

```bash
--vla.data_mix libero
--vla.data_pipeline fast
--vla.expected_world_size 8
--vla.global_batch_size 256
--vla.per_device_batch_size 32
--vla.learning_rate 1e-4
--backbone_learning_rate 1e-5
--vla.max_steps 50000
--repeated_diffusion_steps 16
--Ta 16
--obs_loss_weight 1.0
--action_model_type DiT-L
```

对应解释：

| 设置 | 数值 | 为什么这样设 |
|---|---:|---|
| `data_mix` | `libero` | 训练目标是 LIBERO 多 suite 泛化 |
| `data_pipeline` | `fast` | per-dataset iterator 更省内存，更容易控制 suite 配比 |
| `global_batch_size` | 256 | 保持 action flow matching 的梯度统计稳定 |
| `per_device_batch_size` | 32 | 8 卡时刚好不需要梯度累积 |
| `learning_rate` | `1e-4` | action head / FutureGuidence 是需要快速适配的新增模块 |
| `backbone_learning_rate` | `1e-5` | VLM backbone 只小步更新，避免破坏预训练表征 |
| `max_steps` | 50k | fine-tuning 预算，约 12.8M samples |
| `Ta` | 16 | 预测短 horizon action chunk |
| `repeated_diffusion_steps` | 16 | 每个 batch 采更多 flow matching 时间点 |
| `obs_loss_weight` | 1.0 | 强化 FutureGuidence 的未来视觉约束 |
| `action_model_type` | `DiT-L` | action head 容量更大，适配复杂任务 |

### 7.2 loss 组成

`Colugo.forward(...)` 里实际优化的是：

```text
loss = act_loss + obs_loss_weight * obs_loss
```

其中：

```text
act_loss = flow matching velocity MSE over action chunk
obs_loss = MSE(fast_future_rgb_pred, fast_future_rgb_target)
         + MSE(slow_future_rgb_pred, slow_future_rgb_target)
```

`act_loss` 的数据来自 action chunk，`obs_loss` 的数据来自同一 trajectory 的 future RGB。这样做的逻辑是：

- action loss 直接监督策略输出。
- future RGB loss 不用于推理时生成视频，而是训练中逼迫 FutureGuidence tokens 编码“动作后环境会怎样变化”。
- 推理时只保留 fast/slow tokens 给 DiT action model 做 cross-attention，跳过 RGB decoder。

### 7.3 `repeated_diffusion_steps` 为什么重要

flow matching 训练需要采样噪声起点 `x0`、真实动作 `x1` 和时间 `t`，监督速度场：

```text
x_t = (1 - t) * x0 + t * x1
u_t = x1 - x0
model(x_t, t, condition) -> u_t
```

`repeated_diffusion_steps=16` 的意思是：同一个 VLM batch 的条件特征会重复 16 次，每次采不同 diffusion/flow 时间点。

以 8 卡训练为例：

```text
per-GPU VLM batch = 32
world size        = 8
global batch      = 256
repeated steps    = 16
```

那么：

```text
每卡 action head 侧样本数 ~= 32 * 16 = 512
全局 action head 侧样本数 ~= 256 * 16 = 4096
```

为什么这样做：

- VLM forward 很贵，如果只对每个样本采一个 `t`，action head 得到的速度场监督较稀疏。
- 复用同一批 VLM condition，给 action model 多采几个 `t`，能提高 flow matching 学习密度。
- 代价主要落在 DiT action head 和 FutureGuidence token repeat 上，而不是完整重复 VLM backbone。

### 7.4 学习率分组

`FSDPStrategy._build_optimizer_groups()` 会把参数分成 backbone 和 head 两组：

```text
backbone: vlm.vision_backbone / vlm.llm_backbone
head    : projector / action_model / future_guidence / decoder 等
```

并支持：

```bash
--backbone_learning_rate 1e-5
--vla.learning_rate 1e-4
```

这样做的逻辑是：

- VLM backbone 已有大规模视觉语言预训练，不希望被小规模机器人数据快速冲坏。
- action model 和 FutureGuidence 是任务特定模块，需要更大的学习率快速适配机器人控制。
- 同一个 optimizer 内分组，比冻结 backbone 更灵活：还能做轻微 domain adaptation。

### 7.5 FSDP full-shard 的作用

训练使用 `fsdp-full-shard`，核心原因是模型太大。Colugo 基于 7B 级 VLM，再加 action model 和 FutureGuidence。单个 checkpoint 约 30GB，说明 FP32 参数量大约是：

```text
30 GiB / 4 bytes ~= 7.5B parameters
```

普通 DDP 每张卡都要放完整参数、梯度和 AdamW state，粗略会变成：

```text
参数       ~= 30 GB
AdamW m/v  ~= 60 GB
梯度       ~= 15-30 GB
activation 还没算
```

所以必须用 FSDP full-shard 把参数、梯度和 optimizer state 切到多张 GPU 上。代码里还启用了：

- BF16 mixed precision：降低 forward/backward activation 和通信开销。
- activation checkpointing：主要降低 LLM 层 activation 显存。
- `limit_all_gathers=True`：减少 FSDP all-gather 峰值。
- rank0-only full state dict save：保存 checkpoint 时只让 rank 0 落盘。

## 8. 算力和显存估计

### 8.1 batch size 和样本量

当前 8 卡配置：

```text
global_batch_size = per_device_batch_size * world_size * grad_accumulation_steps
256               = 32                    * 8          * 1
```

50k steps 对应的训练样本数：

```text
seen_examples = 50,000 * 256 = 12,800,000
```

如果考虑 action flow matching 的 repeated time samples：

```text
action_time_samples = 12,800,000 * 16 = 204,800,000
```

注意，这不是 2.048 亿条独立图像样本，而是 action head 看到的 noise-time 监督点数量。

### 8.2 batch tensor 显存粗算

单个样本的 future RGB target：

```text
fast 8 frames + slow 2 frames = 10 frames
10 * 3 * 224 * 224 float32 ~= 5.74 MiB
```

每卡 batch 32：

```text
5.74 MiB * 32 ~= 184 MiB
```

全局 batch 256：

```text
5.74 MiB * 256 ~= 1.47 GiB
```

这部分不是最大头，但它说明 Colugo 的每个样本比普通 VLM fine-tuning 更重。真正显存大头仍然是：

```text
VLM 参数 / 梯度 / optimizer state
LLM activation
FutureGuidence activation
DiT action head repeated steps activation
FSDP all-gather 临时 buffer
```

### 8.3 训练耗时估算公式

如果机器上实测单步耗时是 `step_time_seconds`，8 卡训练 50k steps 的 GPU-hour 是：

```text
wall_time_hours = step_time_seconds * 50,000 / 3600
gpu_hours       = wall_time_hours * 8
```

例如：

| 单步耗时 | 50k wall time | 8 卡 GPU-hour |
|---:|---:|---:|
| 1.0 s/step | 13.9 h | 111 GPU-h |
| 2.0 s/step | 27.8 h | 222 GPU-h |
| 3.0 s/step | 41.7 h | 333 GPU-h |

面试中不要硬报没有日志支撑的精确耗时。更稳妥的说法是：

> 我会用 step time 乘以 max_steps 估 wall time，再乘 GPU 数得到 GPU-hour；显存上按参数/optimizer/梯度/activation 分开估，Colugo 的额外项是 future RGB target 和 repeated DiT action head。

## 9. 为什么这样设置：设计取舍总结

| 设置 | 不是随便设的原因 |
|---|---|
| 使用 RLDS/OXE contract | 把异构原始数据变成统一 observation/action/task 协议，模型和训练 loop 不关心原始 schema |
| 只加载 primary camera | 保持 OpenVLA-style 单图像 VLM 输入稳定，降低显存和多视角工程复杂度 |
| `Ta=16` | 在单步 BC 和长 horizon planning 之间折中，适合闭环滚动执行 |
| fast future 8 帧 | 覆盖整个 action horizon，又不把 16 帧全量塞进 RGB decoder |
| slow future 2 帧 | 提供中期/终点级别监督，让 guidance token 不只关注局部变化 |
| q01/q99 normalization | 降低 outlier 对动作尺度的影响，适合多机器人混合 |
| gripper 不连续归一化 | gripper 通常是二值/环境原生语义，用连续 q99 反归一化容易出错 |
| 每数据集保存 stats | 多数据集混合训练后，推理必须按目标数据集 action scale 反归一化 |
| LIBERO 四 suite 等权 | 避免按 transitions 数量导致某 suite 主导训练，强调 suite-level 泛化 |
| fast pipeline | 单机多卡 fine-tuning 更省内存，更容易控制每个 batch 来源 |
| `repeated_diffusion_steps=16` | 复用昂贵 VLM condition，提高 action flow matching 的时间点监督密度 |
| backbone LR 小于 head LR | backbone 保持预训练表征，action/FutureGuidence 快速适配目标域 |
| FSDP full-shard | 7B 级 VLM full fine-tune 下 DDP 显存不可行 |

## 10. 常见面试追问

### Q1：不同数据集动作单位不同，混在一起不会乱吗？

不会直接混 raw action。处理流程是：先把动作语义尽量统一到 EEF pose + gripper，再按每个数据集自己的 q01/q99 归一化到 `[-1, 1]`。模型训练在 normalized action space 里进行；推理时用目标数据集的 `unnorm_key` 反归一化。这样避免某个数据集因为 raw action 尺度大而主导 loss。

### Q2：为什么不用一个全局 normalization？

全局 normalization 会混合不同机器人、不同 controller、不同 workspace 的尺度，容易让小尺度机器人动作被压扁。per-dataset normalization 更符合多 embodiment 数据混合的现实。真正执行时也必须回到目标环境自己的动作尺度，所以保留 per-dataset stats 是必要的。

### Q3：future image 会不会泄漏未来信息？

不会在推理时泄漏。future image 只在训练时作为 auxiliary target，用来监督 FutureGuidence tokens。推理时 `predict_action(...)` 调的是 `future_guidence.encode_tokens(...)`，只从当前图像和语言的 hidden states 得到 fast/slow tokens，不运行 RGB decoder，也不输入未来图像。

### Q4：为什么 action chunk 和 future RGB 要来自同一段 trajectory？

因为 action chunk 表示“如果按这段动作执行，视觉状态会怎样变化”。如果 future RGB 和 action 不来自同一段 trajectory，FutureGuidence 学到的就是错配监督，会削弱 tokens 对动作结果的编码能力。

### Q5：不同数据集 fps 不同，`t+15` 的真实时间不一样怎么办？

RLDS 主线按 policy step 对齐，不按秒对齐。因为训练/评测都是 step-level control，模型要学的是“未来 16 个控制步”的动作分布。如果视频和动作分开存储，像 LeRobot/mp4 数据，就需要用 timestamp 取帧；本机另一个 StarVLA/GR00T-style dataloader 探索分支里有这种 timestamp 对齐逻辑，但它不是当前 release 仓库的主线。

### Q6：为什么 LIBERO fine-tuning 不是只训 `libero_10_no_noops`？

只训 `libero_10` 会更贴近目标评测，但泛化风险更高。把 `goal/object/spatial/libero_10` 等权混合，可以让模型同时看到不同类型的组合泛化，降低只记住 10 个任务分布的风险。面试时可以说这是在 target performance 和 suite-level generalization 之间的折中。

### Q7：`action_masks` 生成了为什么还说没用？

数据管线确实生成了 `action_masks`，collator 也 stack 了，训练 loop 也传给模型。但当前 `Colugo.forward(...)` 的 `act_loss` 没有用 mask 加权。因此当前边界处理主要靠 neutral action。这个地方可以作为后续改进：把 mask 接入 flow matching loss，显式忽略 episode 边界外的无效 future step。

### Q8：如果显存不够，优先改什么？

优先级可以这样排：

1. 降 `per_device_batch_size`，用 gradient accumulation 保持 global batch。
2. 降 `repeated_diffusion_steps`，减少 action head 重复计算。
3. 降 `action_model_type`，例如 DiT-L 改 DiT-B。
4. 降 future RGB 监督帧数或 `obs_loss_weight`。
5. 冻结更多 backbone 参数，只训练 action/FutureGuidence。

## 11. 我在面试中会主动说明的坑

1. **`unnorm_key` 是高风险点**：多数据集训练必须选对目标数据集 stats，否则动作尺度错。
2. **gripper 语义要单独查**：LIBERO/CALVIN/不同 OXE 数据集可能是 `0/1` 或 `-1/+1`，不能盲目连续反归一化。
3. **action mask 当前没有进入 loss**：边界样本靠 neutral action 处理，mask loss 是可优化点。
4. **primary-only 是设计选择，不是数据集没有 wrist**：registry 里可声明 wrist，但当前主线只加载 primary。
5. **fast pipeline 是 batch-level sampling**：一个 batch 通常来自一个数据集，和样本级 interleave 不一样。
6. **future RGB target 很占 batch 内存**：虽然不是显存最大头，但会影响 dataloader 和 host-to-device 吞吐。
7. **checkpoint 保存有 I/O 峰值**：FSDP rank0 full state dict 保存 30GB 级文件，需要考虑磁盘和网络盘。

## 12. 最推荐的面试讲解顺序

如果时间只有 3-5 分钟，可以按这个顺序讲：

```text
1. 先讲统一数据协议：raw heterogeneous data -> RLDS/OXE contract
2. 再讲时间窗口：obs[t] + actions[t:t+16] + future RGB targets
3. 再讲归一化：per-dataset q01/q99 + gripper mask + unnorm_key
4. 再讲混合配比：fast pipeline 按 mixture weights 抽 batch，LIBERO 四 suite 等权
5. 最后讲训练：FSDP/BF16/global batch 256/repeated_diffusion_steps=16/obs auxiliary loss
```

一句话收束：

> 这个项目里数据处理的核心逻辑，是把不同机器人数据先对齐到同一个“当前视觉语言条件 -> 未来动作 chunk + 未来视觉变化”的监督问题，然后用 per-dataset normalization 和可控 mixture sampling 保证训练既稳定又不丢目标域泛化。
