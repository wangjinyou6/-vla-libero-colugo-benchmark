# LIBERO fine-tuning diff

This directory contains the code added or changed to support LIBERO fine-tuning.

## Patches

- `patches/libero_registry.diff`: diff for the OXE registry changes in `configs.py`, `mixtures.py`, and `transforms.py`.
- `patches/finetune_libero.diff`: patch showing the new `finetune_libero.sh` script as an added file.

## Full files after the LIBERO change

- `files/finetune_libero.sh`: training script for LIBERO fine-tuning.
- `files/prismatic/vla/datasets/rlds/oxe/configs.py`: full OXE dataset config file after adding LIBERO configs.
- `files/prismatic/vla/datasets/rlds/oxe/mixtures.py`: full OXE mixtures file after adding the `libero` mix.
- `files/prismatic/vla/datasets/rlds/oxe/transforms.py`: full OXE transforms file after adding the LIBERO transform.
