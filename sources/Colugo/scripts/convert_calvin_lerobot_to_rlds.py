"""
Convert the local CALVIN LeRobot parquet dataset into a TFDS/RLDS prepared dataset.

The Colugo training pipeline reads TFDS prepared datasets through
`tfds.builder(name, data_dir=...)`. This script writes the CALVIN data to the
read-only TFDS layout:

    <output_root>/calvin/0.1.0/{dataset_info.json,features.json,calvin-*.tfrecord-*}

The generated step schema is the minimal contract used by Colugo's existing
`calvin` OXE registration:

    steps.observation.image
    steps.observation.state
    steps.action
    steps.language_instruction
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pyarrow.parquet as pq
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow_datasets.core.utils import gcs_utils


gcs_utils._is_gcs_disabled = True


DEFAULT_INPUT_DIR = Path("/root/autodl-tmp/dataset/calvin-task-ABCD-D-lerobot")
DEFAULT_OUTPUT_ROOT = Path("/root/autodl-tmp/dataset/calvin-rlds")


def parse_episode_slice(slice_text: str) -> Tuple[int, int]:
    start, end = slice_text.split(":", maxsplit=1)
    return int(start), int(end)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CALVIN LeRobot parquet data to TFDS/RLDS.")
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR, help="LeRobot CALVIN dataset root.")
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="TFDS data root to write.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing calvin/0.1.0 dataset.")
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Optional cap across train+val splits for quick smoke conversion.",
    )
    parser.add_argument(
        "--skip_val",
        action="store_true",
        help="Only write the train split. Useful for quick smoke tests; full conversion keeps val.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_episode_tasks(meta_dir: Path) -> Dict[int, str]:
    tasks_by_episode: Dict[int, str] = {}
    episodes_path = meta_dir / "episodes.jsonl"
    if episodes_path.exists():
        for row in read_jsonl(episodes_path):
            tasks = row.get("tasks") or []
            if tasks:
                tasks_by_episode[int(row["episode_index"])] = str(tasks[0])
    return tasks_by_episode


def load_task_index(meta_dir: Path) -> Dict[int, str]:
    tasks_path = meta_dir / "tasks.jsonl"
    if not tasks_path.exists():
        return {}
    return {int(row["task_index"]): str(row["task"]) for row in read_jsonl(tasks_path)}


def episode_path(root: Path, info: dict, episode_index: int) -> Path:
    chunk_size = int(info["chunks_size"])
    chunk = episode_index // chunk_size
    rel = info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    return root / rel


class Calvin(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("0.1.0")
    RELEASE_NOTES = {"0.1.0": "Converted from local CALVIN LeRobot parquet data."}

    def __init__(
        self,
        *,
        lerobot_dir: Path,
        max_episodes: Optional[int] = None,
        skip_val: bool = False,
        **kwargs,
    ) -> None:
        self._lerobot_dir = Path(lerobot_dir)
        self._lerobot_info = json.loads((self._lerobot_dir / "meta" / "info.json").read_text())
        self._episode_tasks = load_episode_tasks(self._lerobot_dir / "meta")
        self._task_index = load_task_index(self._lerobot_dir / "meta")
        self._max_episodes = max_episodes
        self._skip_val = skip_val
        super().__init__(**kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description="CALVIN ABCD-D converted from LeRobot parquet for Colugo fine-tuning.",
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    # PNG bytes. Colugo decodes and resizes frame-wise.
                                    "image": tfds.features.Tensor(shape=(), dtype=tf.string),
                                    "state": tfds.features.Tensor(shape=(15,), dtype=np.float32),
                                }
                            ),
                            "action": tfds.features.Tensor(shape=(7,), dtype=np.float32),
                            "language_instruction": tfds.features.Tensor(shape=(), dtype=tf.string),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                        }
                    )
                }
            ),
            homepage="https://github.com/mees/calvin",
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager) -> List[tfds.core.SplitGenerator]:
        del dl_manager
        train_start, train_end = parse_episode_slice(self._lerobot_info["splits"]["train"])
        val_start, val_end = parse_episode_slice(self._lerobot_info["splits"]["validation"])

        train_indices = list(range(train_start, train_end))
        val_indices = list(range(val_start, val_end))
        if self._max_episodes is not None:
            train_keep = min(self._max_episodes, len(train_indices))
            train_indices = train_indices[:train_keep]
            remaining = max(0, self._max_episodes - train_keep)
            val_indices = val_indices[:remaining]

        splits = [
            tfds.core.SplitGenerator(name="train", gen_kwargs={"episode_indices": train_indices}),
        ]
        if not self._skip_val and val_indices:
            # Colugo checks for a split literally named "val" when train=False.
            splits.append(tfds.core.SplitGenerator(name="val", gen_kwargs={"episode_indices": val_indices}))
        return splits

    def _generate_examples(self, episode_indices: Iterable[int]):
        for episode_index in episode_indices:
            path = episode_path(self._lerobot_dir, self._lerobot_info, episode_index)
            if not path.exists():
                raise FileNotFoundError(f"Missing episode parquet: {path}")
            yield str(episode_index), self._load_episode(path, episode_index)

    def _load_episode(self, path: Path, episode_index: int) -> dict:
        table = pq.read_table(
            path,
            columns=[
                "action",
                "observation.state",
                "observation.images.top",
                "task_index",
            ],
        )
        actions = table["action"].to_pylist()
        states = table["observation.state"].to_pylist()
        images = table["observation.images.top"].to_pylist()
        task_indices = table["task_index"].to_pylist()

        task = self._episode_tasks.get(episode_index)
        if task is None and task_indices:
            task = self._task_index.get(int(task_indices[0]))
        if not task:
            raise ValueError(f"No language task found for episode {episode_index}")

        steps = []
        n_steps = len(actions)
        for i, (action, state, image) in enumerate(zip(actions, states, images)):
            image_bytes = image.get("bytes") if isinstance(image, dict) else None
            if not image_bytes:
                raise ValueError(f"Missing top image bytes in episode {episode_index}, frame {i}")
            steps.append(
                {
                    "observation": {
                        "image": image_bytes,
                        "state": np.asarray(state, dtype=np.float32),
                    },
                    "action": np.asarray(action, dtype=np.float32),
                    "language_instruction": task,
                    "is_first": i == 0,
                    "is_last": i == n_steps - 1,
                    "is_terminal": i == n_steps - 1,
                    "reward": np.float32(1.0 if i == n_steps - 1 else 0.0),
                }
            )
        return {"steps": steps}


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(args.input_dir)

    target_dir = args.output_root / "calvin" / str(Calvin.VERSION)
    if target_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{target_dir} already exists. Pass --overwrite to regenerate it.")

    builder = Calvin(
        lerobot_dir=args.input_dir,
        data_dir=str(args.output_root),
        max_episodes=args.max_episodes,
        skip_val=args.skip_val,
    )
    builder.download_and_prepare(
        download_config=tfds.download.DownloadConfig(
            download_mode="force_redownload",
            try_download_gcs=False,
        )
    )
    print(f"Wrote TFDS/RLDS dataset to {builder.data_dir}")


if __name__ == "__main__":
    main()
