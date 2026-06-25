"""
Generate OXE/RLDS per-dataset statistics cache files from an existing
dataset_statistics.json.

Training calls get_dataset_statistics() per dataset and looks for a
dataset_statistics_<hash>.json file under each TFDS dataset version directory.
This script writes those exact cache files without re-scanning TFRecords.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

from prismatic.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType


DEFAULT_SOURCE_STATISTICS = Path("/root/autodl-tmp/Colugo/pretrained/openvla-7b-prismatic/dataset_statistics.json")
DEFAULT_DATA_ROOT = Path("/autodl-fs/data/xu/data/oxe")
STATISTICS_KEY_ALIASES = {
    "bridge": "bridge_orig",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate OXE dataset statistics cache files from existing stats.")
    parser.add_argument(
        "--source_statistics",
        type=Path,
        default=DEFAULT_SOURCE_STATISTICS,
        help="Existing dataset_statistics.json to read.",
    )
    parser.add_argument(
        "--data_root_dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Base directory containing TFDS/RLDS datasets.",
    )
    parser.add_argument(
        "--data_mix",
        type=str,
        default="oxe_magic_soup_local",
        help="Named OXE mixture from OXE_NAMED_MIXTURES, or a single OXE dataset name.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset of dataset names to generate. Defaults to every dataset in --data_mix.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing dataset_statistics_<hash>.json files.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print planned writes without writing files.",
    )
    return parser.parse_args()


def build_dataset_kwargs(data_root_dir: Path, data_mix: str, dataset_subset: Iterable[str] | None) -> List[Dict]:
    mixture_spec = OXE_NAMED_MIXTURES[data_mix] if data_mix in OXE_NAMED_MIXTURES else [(data_mix, 1.0)]
    per_dataset_kwargs, _ = get_oxe_dataset_kwargs_and_weights(
        data_root_dir,
        mixture_spec,
        load_camera_views=("primary",),
        load_depth=False,
        load_proprio=False,
        load_language=True,
        action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,
    )

    if dataset_subset is not None:
        wanted = set(dataset_subset)
        per_dataset_kwargs = [kwargs for kwargs in per_dataset_kwargs if kwargs["name"] in wanted]
        missing = sorted(wanted - {kwargs["name"] for kwargs in per_dataset_kwargs})
        if missing:
            raise ValueError(f"Requested datasets are not in `{data_mix}` or are unsupported: {missing}")

    return per_dataset_kwargs


def get_builder_data_dir(dataset_kwargs: Dict) -> Path:
    builder = tfds_builder(dataset_kwargs["name"], dataset_kwargs["data_dir"])
    return Path(builder.data_dir)


def tfds_builder(name: str, data_dir: str):
    import tensorflow_datasets as tfds

    return tfds.builder(name, data_dir=data_dir)


def get_statistics_cache_path(dataset_kwargs: Dict) -> Path:
    builder = tfds_builder(dataset_kwargs["name"], dataset_kwargs["data_dir"])
    standardize_fn = dataset_kwargs.get("standardize_fn")
    state_obs_keys = dataset_kwargs.get("state_obs_keys", ())
    unique_hash = hashlib.sha256(
        "".join(
            (
                str(builder.info),
                str(state_obs_keys),
                inspect.getsource(standardize_fn) if standardize_fn is not None else "",
            )
        ).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    return Path(builder.data_dir) / f"dataset_statistics_{unique_hash}.json"


def get_source_statistics(source_statistics: Dict, dataset_name: str) -> Dict:
    source_key = STATISTICS_KEY_ALIASES.get(dataset_name, dataset_name)
    if source_key not in source_statistics:
        raise KeyError(
            f"No statistics for `{dataset_name}` in source file. Looked for key `{source_key}`. "
            f"Available keys include: {list(source_statistics)[:10]}"
        )
    return source_statistics[source_key]


def main() -> None:
    args = parse_args()
    source_statistics = json.loads(args.source_statistics.read_text())
    per_dataset_kwargs = build_dataset_kwargs(args.data_root_dir, args.data_mix, args.datasets)

    if not per_dataset_kwargs:
        raise ValueError(f"No datasets selected for data_mix `{args.data_mix}`.")

    written, skipped = [], []
    for dataset_kwargs in per_dataset_kwargs:
        name = dataset_kwargs["name"]
        stats = get_source_statistics(source_statistics, name)
        out_path = get_statistics_cache_path(dataset_kwargs)

        if out_path.exists() and not args.overwrite:
            skipped.append((name, out_path, "exists"))
            print(f"[skip] {name}: {out_path} already exists")
            continue

        print(f"[write] {name}: {out_path}")
        if not args.dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w") as f:
                json.dump(stats, f)
        written.append((name, out_path))

    print(f"\nGenerated {len(written)} statistics cache file(s); skipped {len(skipped)}.")


if __name__ == "__main__":
    main()
