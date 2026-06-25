#!/usr/bin/env python3
import argparse
import dataclasses
import logging
import socket
import sys
import types


def install_lerobot_common_stub() -> None:
    """OpenPI inference imports training data modules that expect old LeRobot paths."""
    if "lerobot.common.datasets.lerobot_dataset" in sys.modules:
        return

    common_mod = types.ModuleType("lerobot.common")
    datasets_mod = types.ModuleType("lerobot.common.datasets")
    lerobot_dataset_mod = types.ModuleType("lerobot.common.datasets.lerobot_dataset")

    class _UnavailableLeRobotDataset:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("LeRobot dataset loading is unavailable in this inference-only server")

    lerobot_dataset_mod.LeRobotDataset = _UnavailableLeRobotDataset
    lerobot_dataset_mod.LeRobotDatasetMetadata = _UnavailableLeRobotDataset
    datasets_mod.lerobot_dataset = lerobot_dataset_mod
    common_mod.datasets = datasets_mod
    sys.modules["lerobot.common"] = common_mod
    sys.modules["lerobot.common.datasets"] = datasets_mod
    sys.modules["lerobot.common.datasets.lerobot_dataset"] = lerobot_dataset_mod


install_lerobot_common_stub()

from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
from openpi.training import config as _config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--default-prompt")
    parser.add_argument("--fast-tokenizer-path")
    parser.add_argument("--max-token-len", type=int)
    parser.add_argument("policy_tag", choices=["policy:checkpoint"])
    parser.add_argument("--policy.config", dest="policy_config", required=True)
    parser.add_argument("--policy.dir", dest="policy_dir", required=True)
    return parser.parse_args()


def maybe_patch_fast_config(train_config, fast_tokenizer_path: str | None, max_token_len: int | None):
    model_config = train_config.model
    updates = {}
    if fast_tokenizer_path:
        updates["fast_model_tokenizer_kwargs"] = {"fast_tokenizer_path": fast_tokenizer_path}
    if max_token_len:
        updates["max_token_len"] = max_token_len
    if not updates:
        return train_config

    for key in updates:
        if not hasattr(model_config, key):
            raise ValueError(f"Model config {type(model_config).__name__} has no field {key}")
    model_config = dataclasses.replace(model_config, **updates)
    return dataclasses.replace(train_config, model=model_config)


def main() -> None:
    args = parse_args()
    train_config = _config.get_config(args.policy_config)
    train_config = maybe_patch_fast_config(train_config, args.fast_tokenizer_path, args.max_token_len)
    logging.info("Using train config: %s", train_config)

    policy = _policy_config.create_trained_policy(
        train_config,
        args.policy_dir,
        default_prompt=args.default_prompt,
    )
    policy_metadata = policy.metadata

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
