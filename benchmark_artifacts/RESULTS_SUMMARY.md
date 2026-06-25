# LIBERO-10 Results Summary

This file summarizes lightweight result metadata copied from the workspace. Checkpoints, model weights, datasets and videos are intentionally excluded.

## Colugo Checkpoint Sweep

| Run | Successes | Trials | Success Rate | Notes |
|---|---:|---:|---:|---|
| `colugo_step002000_epoch00_loss00288_libero10_50x10_8gpu_maxsteps700_20260529_122319` | 447 | 500 | 0.8940 | step-002000 loss=0.0288, max_steps=700 |
| `colugo_step002000_epoch00_libero10_50x10_8gpu_20260528_154705` | 446 | 500 | 0.8920 |  |
| `colugo_step002000_epoch00_loss00288_libero10_50x10_8gpu_maxsteps700_ols16_20260529_132316` | 443 | 500 | 0.8860 | step-002000 loss=0.0288, max_steps=700, open_loop_steps=16 |
| `colugo_step004000_epoch01_loss00393_libero10_50x10_8gpu_20260528_212558` | 442 | 500 | 0.8840 |  |
| `colugo_step002000_epoch00_loss00271_libero10_50x10_8gpu_20260529_021100` | 437 | 500 | 0.8740 |  |
| `colugo_step001000_epoch00_loss00274_libero10_50x10_8gpu_20260529_010416` | 436 | 500 | 0.8720 |  |
| `colugo_step005000_epoch01_loss00206_libero10_50x10_8gpu_20260529_114414` | 432 | 500 | 0.8640 |  |
| `colugo_step000100_epoch00_loss00340_libero10_50x10_8gpu_20260528_222707` | 429 | 500 | 0.8580 |  |
| `colugo_step000200_epoch00_loss00273_libero10_50x10_8gpu_20260528_231127` | 420 | 500 | 0.8400 |  |
| `colugo_step003000_epoch00_loss00212_libero10_50x10_8gpu_20260529_032118` | 419 | 500 | 0.8380 |  |
| `colugo_step002000_epoch00_loss00320_libero10_50x10_8gpu_20260528_184647` | 416 | 500 | 0.8320 |  |
| `colugo_step002000_epoch00_loss00288_libero10_50x10_8gpu_maxsteps700_ols4_20260529_125344` | 407 | 500 | 0.8140 | step-002000 loss=0.0288, max_steps=700, open_loop_steps=4 |
| `colugo_step020000_epoch18_libero10_task0x5_sanity_corrected_20260527_205812` | 4 | 5 | 0.8000 |  |
| `colugo_step020000_epoch18_libero10_50x10_multigpu_corrected_20260527_210120` | 396 | 500 | 0.7920 | corrected 8-GPU run |
| `colugo_step010000_epoch25_libero10_50x10_8gpu_20260528_122922` | 387 | 500 | 0.7740 |  |
| `smoke_colugo_libero10_local_20260527_201235` | 0 | 1 | 0.0000 |  |
| `colugo_step020000_epoch18_libero10_smoke_corrected_20260527_205449` | 0 | 0 | 0.0000 |  |
| `smoke_colugo_libero10_local_20260527_201404` | 0 | 1 | 0.0000 |  |
| `smoke_colugo_libero10_local_20260527_200843` | 0 | 1 | 0.0000 |  |
| `colugo_step020000_epoch18_libero10_smoke_corrected_20260527_205633` | 0 | 1 | 0.0000 |  |

## Colugo 10-Seed Stability

- Evaluated checkpoint: `step-002000-epoch-00-loss=0.0288.pt` with `open_loop_steps=8`.
- Seeds: 10 runs, each 500 LIBERO-10 episodes.
- Mean success rate: 0.8832; min: 0.8680; max: 0.9020; sample std: 0.0115.

| Seed | Successes | Trials | Success Rate |
|---:|---:|---:|---:|
| 553091 | 442 | 500 | 0.8840 |
| 533610 | 438 | 500 | 0.8760 |
| 155670 | 446 | 500 | 0.8920 |
| 903185 | 450 | 500 | 0.9000 |
| 543675 | 438 | 500 | 0.8760 |
| 984888 | 436 | 500 | 0.8720 |
| 538167 | 441 | 500 | 0.8820 |
| 971472 | 451 | 500 | 0.9020 |
| 264464 | 434 | 500 | 0.8680 |
| 626000 | 440 | 500 | 0.8800 |

## Verified Multi-Model Baseline Rerun

| Model | Successes | Trials | Success Rate |
|---|---:|---:|---:|
| openvla-oft | 472 |  | 0.9440 |
| worldvla | 458 |  | 0.9160 |

## Interpretation for Interview

- The reliable headline number is not a single lucky rollout: the best Colugo checkpoint stays around 0.88-0.90 across seeds.
- Offline training loss is not monotonic with online rollout success, so checkpoint selection used closed-loop LIBERO success rate.
- Task 8 (`put both moka pots on the stove`) is the main failure bottleneck in the Colugo sweep and is useful for discussing failure analysis.
- OpenVLA-OFT and WorldVLA are included as stronger LIBERO-specialized baselines under the same 500-episode protocol.
