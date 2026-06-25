"""
fast_datasets.py

UniAct-style per-dataset RLDS pipeline for Colugo VLA training.

This keeps the Colugo sample format and action processing, but changes mixture
sampling from one global interleaved TF dataset to one iterator per OXE dataset.
"""

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset

from prismatic.overwatch import initialize_overwatch
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.datasets.datasets import RLDSBatchTransform
from prismatic.vla.datasets.rlds.dataset import (
    apply_frame_transforms,
    apply_per_dataset_frame_transforms,
    apply_trajectory_transforms,
    make_dataset_from_rlds,
)
from prismatic.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType


overwatch = initialize_overwatch(__name__)


@dataclass
class _SingleFastRLDSDataset(IterableDataset):
    dataset: Any
    batch_transform: RLDSBatchTransform

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            yield self.batch_transform(rlds_batch)


class _WeightedBatchIterator:
    def __init__(
        self,
        datasets: List[_SingleFastRLDSDataset],
        dataset_length: int,
        batch_size: int,
        collator: PaddedCollatorForActionPrediction,
        sampler_fn,
        worker_init_fn=None,
    ) -> None:
        self.datasets = datasets
        self.dataset_length = dataset_length
        self.batch_size = batch_size
        self.collator = collator
        self.sampler_fn = sampler_fn
        self.worker_init_fn = worker_init_fn
        self.dataloaders: List[Optional[DataLoader]] = [None] * len(datasets)
        self.iterators: List[Optional[Iterator[Dict[str, torch.Tensor]]]] = [None] * len(datasets)

    def __iter__(self) -> "_WeightedBatchIterator":
        return self

    def __len__(self) -> int:
        return self.dataset_length // self.batch_size

    def __next__(self) -> Dict[str, torch.Tensor]:
        dataset_idx = self.sampler_fn()
        if self.iterators[dataset_idx] is None:
            dataloader = DataLoader(
                self.datasets[dataset_idx],
                batch_size=self.batch_size,
                sampler=None,
                collate_fn=self.collator,
                num_workers=0,
                worker_init_fn=self.worker_init_fn,
                pin_memory=True,
            )
            self.dataloaders[dataset_idx] = dataloader
            self.iterators[dataset_idx] = iter(dataloader)
        return next(self.iterators[dataset_idx])


class FastRLDSDataset(IterableDataset):
    """Per-dataset OXE RLDS iterators with synchronized weighted batch sampling."""

    data_pipeline: str = "fast"

    def __init__(
        self,
        data_root_dir: Path,
        data_mix: str,
        batch_transform: RLDSBatchTransform,
        resize_resolution: Tuple[int, int],
        shuffle_buffer_size: int = 64,
        future_action_window_size: int = 0,
        past_action_window_size: int = 0,
        train: bool = True,
        image_aug: bool = False,
        load_all_data_for_training: bool = True,
        traj_transform_threads: int = 1,
        traj_read_threads: int = 1,
        frame_transform_threads: int = 16,
    ) -> None:
        super().__init__()
        self.data_root_dir = data_root_dir
        self.data_mix = data_mix
        self.batch_transform = batch_transform
        self.shuffle_buffer_size = shuffle_buffer_size
        self.train = train

        if self.data_mix in OXE_NAMED_MIXTURES:
            mixture_spec = OXE_NAMED_MIXTURES[self.data_mix]
        else:
            mixture_spec = [(self.data_mix, 1.0)]

        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            self.data_root_dir,
            mixture_spec,
            load_camera_views=("primary",),
            load_depth=False,
            load_proprio=False,
            load_language=True,
            action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,
        )
        if not per_dataset_kwargs:
            raise ValueError(f"No datasets were resolved for mixture `{self.data_mix}`.")

        self.dataset_names = [kwargs["name"] for kwargs in per_dataset_kwargs]
        self.sample_weights = np.asarray(weights, dtype=np.float64)
        self.sample_weights = self.sample_weights / self.sample_weights.sum()

        traj_transform_kwargs = dict(
            window_size=past_action_window_size + 1,
            future_action_window_size=future_action_window_size,
            skip_unlabeled=True,
        )
        frame_transform_kwargs = dict(
            resize_size=resize_resolution,
            num_parallel_calls=frame_transform_threads,
        )
        if image_aug:
            frame_transform_kwargs.update(
                {
                    "image_augment_kwargs": dict(
                        random_resized_crop=dict(scale=[0.7, 1.0], ratio=[1.0, 1.0]),
                        random_brightness=[0.2],
                        random_contrast=[0.8, 1.2],
                        random_saturation=[0.8, 1.2],
                        random_hue=[0.05],
                        augment_order=[
                            "random_resized_crop",
                            "random_brightness",
                            "random_contrast",
                            "random_saturation",
                            "random_hue",
                        ],
                    )
                }
            )

        self.datasets = []
        self.dataset_statistics = {}
        self.dataset_sizes = []

        overwatch.info(
            f"Building FastRLDSDataset `{self.data_mix}` with per-dataset shuffle buffer "
            f"{self.shuffle_buffer_size}."
        )
        for dataset_kwargs in per_dataset_kwargs:
            dataset_kwargs = copy.deepcopy(dataset_kwargs)
            dataset_frame_transform_kwargs = dataset_kwargs.pop("dataset_frame_transform_kwargs", {})

            dataset, dataset_statistics = make_dataset_from_rlds(
                **dataset_kwargs,
                train=train,
                num_parallel_calls=traj_transform_threads,
                num_parallel_reads=traj_read_threads,
                load_all_data_for_training=load_all_data_for_training,
            )
            dataset_name = dataset_kwargs["name"]
            self.dataset_statistics[dataset_name] = dataset_statistics
            self.dataset_sizes.append(int(dataset_statistics["num_transitions"]))

            dataset = apply_trajectory_transforms(
                dataset,
                **traj_transform_kwargs,
                num_parallel_calls=traj_transform_threads,
                dataset_statistics=dataset_statistics,
                train=train,
            )
            dataset = dataset.flatten(num_parallel_calls=traj_transform_threads).repeat()
            dataset = apply_per_dataset_frame_transforms(dataset, **dataset_frame_transform_kwargs)
            dataset = dataset.shuffle(self.shuffle_buffer_size)
            dataset = apply_frame_transforms(dataset, **frame_transform_kwargs, train=train)
            dataset = dataset.with_ram_budget(1)
            self.datasets.append(_SingleFastRLDSDataset(dataset, self.batch_transform))

        self.dataset_length = int(np.sum(self.dataset_sizes))
        overwatch.info(f"Fast pipeline dataset names: {self.dataset_names}")
        overwatch.info(f"Fast pipeline sample weights: {self.sample_weights}")

    def __len__(self) -> int:
        return self.dataset_length

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        iterators: List[Optional[Iterator[Dict[str, Any]]]] = [None] * len(self.datasets)
        while True:
            dataset_idx = self._sample_dataset_idx()
            if iterators[dataset_idx] is None:
                iterators[dataset_idx] = iter(self.datasets[dataset_idx])
            yield next(iterators[dataset_idx])

    def make_batch_iterator(
        self,
        batch_size: int,
        collator: PaddedCollatorForActionPrediction,
        worker_init_fn=None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        return _WeightedBatchIterator(
            self.datasets,
            self.dataset_length,
            batch_size,
            collator,
            self._sample_dataset_idx,
            worker_init_fn=worker_init_fn,
        )

    def _sample_dataset_idx(self) -> int:
        if dist.is_available() and dist.is_initialized():
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            if dist.get_rank() == 0:
                sampled = int(np.random.choice(len(self.sample_weights), p=self.sample_weights))
                idx = torch.tensor([sampled], dtype=torch.long, device=device)
            else:
                idx = torch.zeros(1, dtype=torch.long, device=device)
            dist.broadcast(idx, src=0)
            return int(idx.item())

        return int(np.random.choice(len(self.sample_weights), p=self.sample_weights))
