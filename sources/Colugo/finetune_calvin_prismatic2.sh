#!/bin/bash
set -euo pipefail

eval "$(/root/miniconda3/bin/conda shell.bash hook)"
conda activate colugo

export TF_NUM_INTRAOP_THREADS=12
export TF_NUM_INTEROP_THREADS=4
export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=12
export NUMEXPR_NUM_THREADS=12
export MALLOC_ARENA_MAX=2

torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/train.py \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.data_mix calvin \
  --vla.data_pipeline fast \
  --vla.fast_shuffle_buffer_size 64 \
  --vla.expected_world_size 8 \
  --vla.global_batch_size 256 \
  --vla.per_device_batch_size 32 \
  --vla.lr_scheduler_type linear-warmup+cosine-decay \
  --vla.warmup_ratio 0.05 \
  --vla.max_steps 50000 \
  --vla.learning_rate 1e-4 \
  --backbone_learning_rate 1e-5 \
  --cosine_min_lr_ratio 0.1 \
  --data_root_dir /root/autodl-tmp/dataset/calvin-rlds \
  --run_root_dir /root/autodl-tmp/Colugo/run/finetune \
  --pretrained_checkpoint /root/autodl-tmp/Colugo/run/finetune/colugo-calvin-abcd-d-finetune-20k/checkpoints/step-020000-epoch-03-loss=0.1621.pt \
  --run_id colugo-calvin-abcd-d-finetune-50k-from-20k \
  --image_aug False \
  --wandb_project colugo \
  --wandb_entity yuxiangxu0109-ucas \
  --save_interval 5000 \
  --repeated_diffusion_steps 16 \
  --Ta 16 \
  --obs_loss_weight 1.0 \
  --action_model_type DiT-L \
  --is_resume False
