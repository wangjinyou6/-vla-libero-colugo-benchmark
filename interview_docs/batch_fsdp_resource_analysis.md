# Batch Size、显存/算力估计与 FSDP 设计解析

## 1. 本项目里 batch size 到底是多少？

从当前工作区的训练脚本看，Colugo 训练/微调的主设置是 8 GPU：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/train.py \
  --vla.expected_world_size 8 \
  --vla.global_batch_size 256 \
  --vla.per_device_batch_size 32 \
  ...
```

所以训练时的 batch 关系是：

```text
global_batch_size = per_device_batch_size * world_size * grad_accumulation_steps
256               = 32                    * 8          * 1
```

也就是说：

- `per_device_batch_size = 32`：每张 GPU 每次 forward/backward 处理 32 个 RLDS 训练样本。
- `world_size = 8`：单机 8 卡并行训练。
- `grad_accumulation_steps = 1`：不做梯度累积，每个 mini-batch 后就做一次 optimizer step。
- `global_batch_size = 256`：每次参数更新等价于看了 256 个样本。

代码里这个计算发生在 `Colugo/training/strategies/base_strategy_colugo.py`：

```python
self.grad_accumulation_steps = self.global_batch_size // self.per_device_batch_size // overwatch.world_size()
```

如果未来换成更小显存的 GPU，可以保持 global batch 不变，用梯度累积补齐：

| GPUs | Per-GPU Batch | Grad Accum | Effective Global Batch |
|---:|---:|---:|---:|
| 8 | 32 | 1 | 256 |
| 8 | 16 | 2 | 256 |
| 8 | 8 | 4 | 256 |
| 4 | 16 | 4 | 256 |
| 4 | 8 | 8 | 256 |

注意：这里的一个样本不是普通图像分类样本，而是一个 VLA 训练样本，包含：

- 当前 RGB observation。
- language instruction / prompt tokens。
- 未来 action chunk，`Ta = 16`，动作维度 `action_dim = 7`。
- fast future RGB targets 和 slow future RGB targets，用于 FutureGuidence 的未来图像重建辅助损失。
- action mask、labels、attention mask 等。

因此同样是 batch 32，它比普通 VLM fine-tuning 的单样本更重。

## 2. 训练步数和总样本量怎么算？

训练脚本中常见设置：

```bash
--vla.max_steps 10000    # OXE/Colugo pretrain-style run
--vla.max_steps 20000    # CALVIN fine-tune 20k
--vla.max_steps 50000    # CALVIN from 20k continue to 50k
```

每个 optimizer step 的 effective global batch 是 256，因此理论样本量是：

```text
seen_examples = global_batch_size * max_steps
```

对应为：

| Setting | Max Steps | Global Batch | Effective Samples |
|---|---:|---:|---:|
| Colugo/OXE run | 10,000 | 256 | 2,560,000 |
| CALVIN fine-tune | 20,000 | 256 | 5,120,000 |
| CALVIN continued run | 50,000 | 256 | 12,800,000 |

这里的 RLDS pipeline 通常是 iterable / repeat-style 数据流，因此 `max_steps` 比传统 epoch 更重要。面试中可以说：我用 `max_steps` 控制总训练预算，用 `global_batch_size` 控制每一步梯度估计的统计稳定性。

## 3. 为什么不能只看 batch size，还要看 Colugo 的额外计算？

Colugo 不是简单的 OpenVLA forward。一次训练 forward 包含四部分：

1. **VLM backbone forward**：DINO/SigLIP vision encoder + LLM + projector，输出 hidden states。
2. **FutureGuidence**：从 VLM hidden states 中抽取 fast/slow guidance tokens，并重建 fast/slow future RGB。
3. **ActionModel / DiT**：用 flow matching 预测 action chunk 的速度场。
4. **Loss**：`loss = act_loss + obs_loss_weight * obs_loss`。

尤其要注意代码里的 `repeated_diffusion_steps`：

```python
fast_tokens_repeated = fast_tokens.repeat(repeated_diffusion_steps, 1, 1)
slow_tokens_repeated = slow_tokens.repeat(repeated_diffusion_steps, 1, 1)
actions_repeated = actions_future.repeat(repeated_diffusion_steps, 1, 1)
```

项目训练脚本中常用：

```bash
--repeated_diffusion_steps 16
--Ta 16
--action_model_type DiT-L
--obs_loss_weight 1.0
```

这意味着：

- VLM backbone 的 batch 仍然是每卡 32。
- 但 ActionModel/DiT 的 action loss 部分相当于把 action 条件重复 16 次。
- 每卡 action head 看到的 action chunk 数量近似是 `32 * 16 = 512`。
- 全局 action loss 侧相当于 `256 * 16 = 4096` 个 action chunk noise-time samples。

这样做的目的，是在一个 batch 内采多个 diffusion/flow matching 时间点，让 action model 对连续时间速度场的监督更充分；代价是 action head 的计算和显存都会上升。

面试表达：

> 本项目的 batch size 不能只看 `per_device_batch_size=32`。VLM 部分是每卡 32，但 action diffusion/flow matching 部分因为 `repeated_diffusion_steps=16`，会把 action 条件重复，提升 action head 的监督密度。因此资源估计时要把 VLM 和 DiT action head 分开算。

## 4. 显存占用由哪些部分组成？

训练显存可以拆成：

```text
GPU memory = model parameters
           + gradients
           + optimizer states
           + activations
           + FSDP all-gather / communication buffers
           + batch tensors / dataloader staging
           + CUDA fragmentation and temporary kernels
```

对于本项目，主要显存大头是：

### 4.1 模型参数

Colugo 基于 Prismatic/OpenVLA 风格的 7B 级 VLM backbone，再加：

- DiT-L action model。
- FutureGuidence 模块。
- future RGB reconstruction head。

项目里保存出来的 checkpoint 单个约 30GB，这和 7B 级模型 FP32 参数量一致：

```text
7.5B params * 4 bytes ~= 30 GB
```

这说明如果普通 DDP 每张卡复制完整模型，仅参数就已经接近或超过很多 GPU 的显存上限。

### 4.2 AdamW optimizer state

如果 full fine-tune 使用 AdamW，optimizer 通常有两份 FP32 state：

```text
m: 4 bytes/param
v: 4 bytes/param
optimizer states ~= 8 bytes/param
```

对 7.5B 参数就是约 60GB。如果 DDP 每张卡都保存完整 optimizer state，显存基本不可行。

### 4.3 梯度

梯度也要占显存，取决于 dtype 和 FSDP 策略。粗略可以按 2 到 4 bytes/param 估计。

### 4.4 Activation

Activation 和 batch size 强相关：

```text
activation memory ∝ per_device_batch_size * sequence_length * hidden_size * num_layers
```

Colugo 的 activation 更重，因为：

- 训练时需要 `output_hidden_states=True`，FutureGuidence 要用 VLM hidden states。
- 图像 token + 文本 token 一起进 VLM。
- FutureGuidence 和 DiT action head 又引入额外中间激活。
- `repeated_diffusion_steps=16` 会放大 action head 侧的激活/计算。

因此 per-GPU batch 32 是一个比较激进但能提高吞吐的设置，需要 FSDP + BF16 + activation checkpointing 才比较合理。

## 5. 如果不用 FSDP，显存为什么不现实？

假设模型参数量约 `P = 7.5B`，用 DDP + AdamW full fine-tune 粗略估计每卡持有：

```text
parameters:      P * 4 bytes  ~= 30 GB
optimizer m/v:   P * 8 bytes  ~= 60 GB
gradients:       P * 2~4 bytes ~= 15~30 GB
activations:     batch dependent, often tens of GB
```

即使不算 activation，也可能是：

```text
30 + 60 + 15 = 105 GB per GPU
```

这对 8 张 24GB/40GB/48GB/80GB GPU 都很吃紧，尤其还要放 VLM activation、DiT action head、future RGB loss 和 batch tensors。

所以本项目采用 FSDP 的核心动机是：

> 不让每张 GPU 都保存完整参数、梯度和 optimizer state，而是把这些状态 shard 到多张 GPU 上。

## 6. FSDP 后显存如何下降？

FSDP 的思想类似 ZeRO：

- 参数分片到不同 GPU。
- 梯度分片到不同 GPU。
- optimizer state 分片到不同 GPU。
- forward/backward 到某一层时，再临时 all-gather 该层所需参数。

粗略估计，如果 8 卡 full-shard：

```text
persistent model/grad/optimizer memory per GPU
≈ (parameters + gradients + optimizer states) / 8
```

如果按 `params + grads + Adam states ≈ 105GB` 估算：

```text
105GB / 8 ≈ 13GB per GPU
```

实际会更高，因为还有：

- 当前 FSDP unit all-gather 出来的临时完整参数。
- activation。
- batch tensors。
- CUDA workspace。
- 通信 buffer。

但 FSDP 至少把最不可承受的 optimizer state 和参数复制问题压下来了。

## 7. 本项目 FSDP 具体怎么设置？

训练策略在 `Colugo/training/materialize.py` 中注册：

```python
TRAIN_STRATEGIES = {
    "fsdp-shard-grad-op": {"cls": FSDPStrategy, "kwargs": {"sharding_strategy": "shard-grad-op"}},
    "fsdp-full-shard": {"cls": FSDPStrategy, "kwargs": {"sharding_strategy": "full-shard"}},
}
```

配置默认使用：

```python
train_strategy = "fsdp-full-shard"
```

脚本没有覆盖这个值，所以主训练采用 `fsdp-full-shard`。

在 `Colugo/training/strategies/fsdp.py` 中：

```python
if sharding_strategy == "shard-grad-op":
    self.fsdp_sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
elif sharding_strategy == "full-shard":
    self.fsdp_sharding_strategy = ShardingStrategy.HYBRID_SHARD
```

这里命名上是项目封装的 `fsdp-full-shard`，底层使用 PyTorch 的 `HYBRID_SHARD`。在单机 8 卡场景中，shard group 基本就在本机 GPU 内，效果上是把参数/梯度/optimizer state 在 8 卡内切分；如果扩展到多机，则可以做到组内 shard、组间复制，减少跨节点通信压力。

## 8. 为什么要 auto wrap？

FSDP 不是简单把整个大模型包成一个模块就结束。wrap 粒度会影响：

- all-gather 一次拉多少参数。
- 通信是否能和计算 overlap。
- 临时显存峰值。
- Python/FSDP 管理开销。

Colugo 的 wrapping policy 来自 `Colugo/vla/vla.py`：

```python
vision_fsdp_wrapping_policy = self.vlm.vision_backbone.get_fsdp_wrapping_policy()
llm_fsdp_wrapping_policy = self.vlm.llm_backbone.get_fsdp_wrapping_policy()
prismatic_fsdp_wrapping_policy = partial(
    _module_wrap_policy,
    module_classes={LinearProjector, MLPProjector, FusedMLPProjector, DiT, FutureGuidence},
)
```

也就是说它会分别 wrap：

- vision backbone 的合适 block。
- LLM transformer layer。
- projector。
- DiT action model。
- FutureGuidence。

背后的考虑：

- 如果 wrap 整个 7B 模型，一次 all-gather 太大，显存峰值和通信峰值都不可控。
- 如果 wrap 过细，FSDP 管理开销和通信次数太多。
- 按 transformer block / DiT / FutureGuidence 这种大模块 wrap，是比较合理的折中。

## 9. 为什么使用 BF16 mixed precision？

本项目开启了：

```python
enable_mixed_precision_training = True
mixed_precision_dtype = torch.bfloat16
```

FSDP 中：

```python
MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=reduce_buffer_dtype,
    buffer_dtype=reduce_buffer_dtype,
)
```

同时训练 loop 外层也用了：

```python
with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
    ...
```

选择 BF16 的原因：

- BF16 比 FP32 省显存，矩阵乘更快。
- BF16 相比 FP16 有更大的 exponent range，对大模型训练更稳定。
- 对 7B VLM fine-tuning，BF16 通常比 FP16 更不容易出现 overflow/underflow。

项目配置里 `reduce_in_full_precision=True`，意味着通信/归约可以用 FP32，牺牲一点通信和显存换更稳定的梯度归约。面试中可以说：BF16 用于 compute，FP32 reduction 用于稳定性，这是大模型 fine-tuning 的常见折中。

## 10. 为什么用 activation checkpointing？

FSDP 主要降低参数、梯度、optimizer state 显存，但 activation 仍然和 batch size 成正比。Colugo 又因为 FutureGuidence 需要 hidden states，activation 压力更明显。

代码中：

```python
non_reentrant_wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

def check_fn(submodule: nn.Module) -> bool:
    return isinstance(submodule, self.llm_transformer_layer_cls)

apply_activation_checkpointing(self.vlm, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=check_fn)
```

这里不是直接用 HuggingFace 的 `gradient_checkpointing_enable()`，因为 FSDP 包装后默认 HF checkpointing 语义可能不可靠，所以项目里自己对 LLM transformer layer 应用 non-reentrant checkpoint wrapper。

原理：

- forward 时不保存全部中间 activation。
- backward 时重新计算需要的 forward activation。
- 显存下降，计算时间上升。

面试表达：

> FSDP 解决的是参数和 optimizer state 的复制问题，activation checkpointing 解决的是 batch size 和序列长度带来的中间激活问题。Colugo 训练需要 VLM hidden states、future guidance 和 action head，所以我必须同时考虑这两类显存来源。

## 11. 为什么 global batch 设成 256？

这个设置是吞吐、稳定性和显存之间的折中。

### 11.1 梯度稳定性

机器人 imitation learning 数据噪声大，不同任务、不同相机、不同动作尺度混在一起。global batch 太小会导致：

- 梯度噪声大。
- action loss / obs loss 波动大。
- 多数据集 mixture sampling 不稳定。

global batch 256 能让每次更新覆盖更多任务和轨迹片段。

### 11.2 吞吐效率

8 卡每卡 batch 32，梯度累积为 1，意味着每次 backward 后直接 step，GPU 利用率较高。如果每卡 batch 太小，可能出现：

- GPU kernel 不够饱和。
- 通信占比变高。
- dataloader/TFDS overhead 占比变高。

### 11.3 显存约束

per-device batch 是真正影响单卡 activation 显存的量。项目当前在 FSDP + BF16 + checkpointing 下选择 32；如果 OOM，就优先降 per-device batch，而不是直接改 global batch。

推荐调参顺序：

1. 先把 `per_device_batch_size` 从 32 降到 16 或 8。
2. 增加 `grad_accumulation_steps`，保持 `global_batch_size=256`。
3. 如果 action head 仍 OOM，降低 `repeated_diffusion_steps`，例如 16 -> 8。
4. 如果 VLM 仍 OOM，检查 activation checkpointing、冻结 backbone、降低图像/序列长度或使用 LoRA。

## 12. 如何估算训练算力？

最可靠的方法是先跑一个 short profiling，得到平均 step time：

```text
gpu_hours = max_steps * step_time_seconds * num_gpus / 3600
wall_clock_hours = max_steps * step_time_seconds / 3600
```

例如 8 卡训练：

| Step Time | 10k Steps Wall Time | 10k Steps GPU Hours | 20k Steps Wall Time | 20k Steps GPU Hours |
|---:|---:|---:|---:|---:|
| 2 s/step | 5.6 h | 44.4 GPU-h | 11.1 h | 88.9 GPU-h |
| 5 s/step | 13.9 h | 111.1 GPU-h | 27.8 h | 222.2 GPU-h |
| 10 s/step | 27.8 h | 222.2 GPU-h | 55.6 h | 444.4 GPU-h |

理论 FLOPs 可以粗略理解为：

```text
training FLOPs per step
≈ global_batch_size * VLM_forward_backward_cost_per_sample
 + global_batch_size * repeated_diffusion_steps * DiT_action_cost_per_sample
 + FutureGuidence / future RGB reconstruction cost
```

对 Transformer 大模型常见粗估是：

```text
forward + backward FLOPs ≈ 6 * trainable_params * tokens
```

但本项目里 tokens 包含视觉 patch tokens 和文本 tokens，而且 action head 是额外 DiT 计算，所以工程上更推荐用实际 step time 估算资源。

面试中可以这样回答：

> 我会先用公式估算上界，再用短跑 profiling 校准。公式上，总训练样本量是 `global_batch * max_steps`，总 GPU 小时是 `step_time * steps * num_gpus / 3600`。显存上，DDP 会复制参数、梯度和 Adam state，所以 7B 级 VLM full fine-tune 不现实；FSDP 把这些状态按 GPU shard，activation 再用 checkpointing 控制。最后根据真实 step time 和显存占用决定是否降低 per-device batch 或 repeated diffusion steps。

## 13. 本项目的 FSDP 设计取舍总结

| 设计 | 本项目设置 | 目的 | 代价 |
|---|---|---|---|
| FSDP full-shard | `fsdp-full-shard` / `HYBRID_SHARD` | shard 参数、梯度、optimizer state | 增加 all-gather 通信 |
| BF16 mixed precision | `param_dtype=bf16` + autocast | 降低显存、提升 matmul 吞吐 | 数值上需关注稳定性 |
| FP32 reduction | `reduce_in_full_precision=True` | 提升梯度归约稳定性 | 通信/缓冲略重 |
| Activation checkpointing | LLM transformer layer non-reentrant checkpoint | 降低 activation 显存 | backward 需重算，训练变慢 |
| Auto wrap policy | vision/LLM block + projector + DiT + FutureGuidence | 控制 all-gather 粒度和峰值显存 | wrap 过细/过粗都可能影响效率 |
| `limit_all_gathers=True` | FSDP 初始化参数 | 限制 all-gather 峰值 | 可能牺牲一点 overlap |
| `use_orig_params=True` | FSDP 初始化参数 | 支持原参数视图、冻结/分组 LR | FSDP 内部管理更复杂 |
| Global batch 256 | 8 * 32 * 1 | 梯度稳定、吞吐好 | per-GPU activation 压力较大 |
| DiT repeated steps 16 | `repeated_diffusion_steps=16` | action flow matching 监督更密 | action head 计算/显存上升 |

## 14. 面试中的推荐表述

可以用下面这段回答：

> 我这个项目训练时主要用 8 卡 FSDP，`per_device_batch_size=32`，`global_batch_size=256`，所以梯度累积是 1。这里一个样本包含当前图像、语言指令、16 步 action chunk 以及 fast/slow future RGB target。Colugo 的训练比普通 VLM 更重，因为除了 VLM forward，还要用 FutureGuidence 从 hidden states 产生 guidance tokens，并用 DiT action model 做 flow matching。尤其 `repeated_diffusion_steps=16` 会让 action head 侧相当于重复采 16 个噪声时间点，所以资源估计时要把 VLM 和 action head 分开看。
>
> 显存上，如果用普通 DDP，每张卡都要复制 7B 级 VLM 的参数、梯度和 Adam optimizer state，仅参数约 30GB，Adam state 约 60GB，再加梯度和 activation，单卡会超过 100GB，很不现实。所以我采用 FSDP full-shard，把参数、梯度、optimizer state 分到 8 张卡上；再配合 BF16 mixed precision 降低计算显存，用 FP32 reduction 保证稳定性，用 activation checkpointing 降低 LLM 中间激活。FSDP 的 wrap policy 不是包整个模型，而是按 vision/LLM block、projector、DiT 和 FutureGuidence 分块，这样控制 all-gather 粒度，避免一次拉整个 7B 模型造成显存峰值。
>
> 算力估计上，我会先用 `global_batch * max_steps` 得到总样本量，例如 20k steps 就是 512 万样本；再用短跑 profiling 得到 step time，用 `step_time * steps * num_gpus / 3600` 得到 GPU hours。如果显存不足，优先降 per-GPU batch 并增加 grad accumulation 保持 global batch；如果 action head 成为瓶颈，再考虑降低 repeated diffusion steps。
