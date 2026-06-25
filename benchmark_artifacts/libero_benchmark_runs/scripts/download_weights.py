#!/usr/bin/env python3
import argparse
import json
import os
import pathlib
import subprocess
import sys
import urllib.parse
import urllib.request

from huggingface_hub import snapshot_download


BENCH_ROOT = pathlib.Path(os.environ.get("BENCH_ROOT", "/root/autodl-tmp/libero_benchmark_runs"))
WEIGHTS_ROOT = BENCH_ROOT / "weights"


HF_SPECS = {
    "openvla": {
        "repo_id": "openvla/openvla-7b-finetuned-libero-10",
        "local_dir": WEIGHTS_ROOT / "openvla" / "openvla-7b-finetuned-libero-10",
    },
    "openvla-oft": {
        "repo_id": "moojink/openvla-7b-oft-finetuned-libero-10",
        "local_dir": WEIGHTS_ROOT / "openvla-oft" / "openvla-7b-oft-finetuned-libero-10",
    },
    "univla": {
        "repo_id": "qwbu/univla-7b-224-sft-libero",
        "local_dir": WEIGHTS_ROOT / "univla" / "univla-7b-224-sft-libero",
        "allow_patterns": ["README.md", "univla-libero-10/*"],
    },
    "worldvla": {
        "repo_id": "Alibaba-DAMO-Academy/WorldVLA",
        "local_dir": WEIGHTS_ROOT / "worldvla" / "WorldVLA",
        "allow_patterns": [
            "README.md",
            "model_256/libero_10/*",
            "chameleon/tokenizer/*",
            "base_model/tokenizer*",
            "base_model/special_tokens_map.json",
        ],
    },
    "rynnvla": {
        "repo_id": "Alibaba-DAMO-Academy/RynnVLA-002",
        "local_dir": WEIGHTS_ROOT / "rynnvla" / "RynnVLA-002",
        "allow_patterns": ["README.md", "VLA_model_256/libero_10/*"],
    },
}


OPENPI_SPECS = {
    "pi0": "pi0_libero",
    "pi0-fast": "pi0_fast_libero",
    "pi0.5": "pi05_libero",
}


def download_hf(model: str) -> pathlib.Path:
    spec = HF_SPECS[model]
    kwargs = {
        "repo_id": spec["repo_id"],
        "repo_type": "model",
        "local_dir": str(spec["local_dir"]),
        "local_dir_use_symlinks": False,
        "resume_download": True,
    }
    if "allow_patterns" in spec:
        kwargs["allow_patterns"] = spec["allow_patterns"]
    path = snapshot_download(**kwargs)
    return pathlib.Path(path)


def list_gcs_prefix(prefix: str) -> list[dict]:
    bucket = "openpi-assets"
    query = urllib.parse.urlencode({"prefix": prefix})
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{query}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data.get("items", [])


def download_openpi(model: str) -> pathlib.Path:
    checkpoint = OPENPI_SPECS[model]
    prefix = f"checkpoints/{checkpoint}/"
    items = list_gcs_prefix(prefix)
    if not items:
        raise RuntimeError(f"No GCS objects found for {prefix}")

    target_root = WEIGHTS_ROOT / "openpi_cache" / "openpi-assets" / "checkpoints" / checkpoint
    target_root.mkdir(parents=True, exist_ok=True)

    for item in items:
        name = item["name"]
        if name.endswith("/"):
            continue
        rel = pathlib.Path(name).relative_to(prefix)
        target = target_root / rel
        if target.exists() and target.stat().st_size == int(item.get("size", -1)):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://storage.googleapis.com/openpi-assets/{urllib.parse.quote(name)}"
        print(f"download {url} -> {target}", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "5", "--connect-timeout", "30", url, "-o", str(target)], check=True)

    return target_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["all"])
    args = parser.parse_args()

    requested = args.models
    if requested == ["all"]:
        requested = ["pi0", "pi0-fast", "pi0.5", "openvla", "openvla-oft", "univla", "worldvla"]

    for model in requested:
        print(f"== downloading {model} ==", flush=True)
        if model == "worldvla":
            # The current official WorldVLA repo evaluates the RynnVLA-002 VLA checkpoint, but still
            # needs the WorldVLA tokenizer/base-model assets.
            download_hf("worldvla")
            path = download_hf("rynnvla")
        elif model in OPENPI_SPECS:
            path = download_openpi(model)
        elif model in HF_SPECS:
            path = download_hf(model)
        else:
            raise ValueError(f"Unknown model: {model}")
        print(f"{model}: {path}", flush=True)


if __name__ == "__main__":
    main()
