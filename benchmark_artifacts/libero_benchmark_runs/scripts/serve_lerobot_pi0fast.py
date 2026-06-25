#!/usr/bin/env python3
import argparse
import logging
import os
import socket
from pathlib import Path

import numpy as np
import torch
from openpi_client import base_policy
from openpi.serving import websocket_policy_server
from transformers import AutoProcessor, AutoTokenizer, GemmaTokenizer

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi0_fast.configuration_pi0_fast import PI0FastConfig  # noqa: F401 - registers config type
from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action


BENCH_ROOT = Path(os.environ.get("BENCH_ROOT", "/root/autodl-tmp/libero_benchmark_runs"))
DEFAULT_LOCAL_CHECKPOINT = BENCH_ROOT / "weights" / "lerobot" / "pi0fast-libero"
DEFAULT_LEROBOT_CACHE = BENCH_ROOT / "weights" / "lerobot_cache"
DEFAULT_PALIGEMMA_TOKENIZER = BENCH_ROOT / "weights" / "openpi_cache" / "big_vision" / "paligemma_tokenizer.model"
DEFAULT_ACTION_TOKENIZER_SNAPSHOT = (
    DEFAULT_LEROBOT_CACHE
    / "models--jadechoghari--tokenizer-lib-mean"
    / "snapshots"
    / "79ae83e3cbd8786dcb84b628569f8d076ca8151e"
)


class _PaliGemmaProcessorShim:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def _resolve_checkpoint(checkpoint: str) -> str:
    """Prefer the completed local mirror so evaluation never blocks on HF."""
    path = Path(checkpoint)
    if path.exists():
        return str(path)
    if checkpoint == "lerobot/pi0fast-libero" and DEFAULT_LOCAL_CHECKPOINT.exists():
        return str(DEFAULT_LOCAL_CHECKPOINT)
    return checkpoint


def _make_paligemma_tokenizer(tokenizer_model: Path, *args, **kwargs):
    kwargs = dict(kwargs)
    kwargs.pop("trust_remote_code", None)
    return GemmaTokenizer(vocab_file=str(tokenizer_model), *args, **kwargs)


def patch_tokenizers(cache_dir: str | None = None) -> None:
    """Route gated/remote tokenizers to local files required by pi0-fast."""
    import transformers
    import lerobot.processor.tokenizer_processor as tokenizer_processor
    import lerobot.policies.pi0_fast.modeling_pi0_fast as modeling_pi0_fast

    if getattr(patch_tokenizers, "_done", False):
        return

    tokenizer_model = Path(os.environ.get("PALIGEMMA_TOKENIZER_MODEL", str(DEFAULT_PALIGEMMA_TOKENIZER)))
    if not tokenizer_model.exists():
        raise FileNotFoundError(f"PaliGemma tokenizer model not found: {tokenizer_model}")

    action_tokenizer_snapshot = Path(
        os.environ.get("PI0_FAST_ACTION_TOKENIZER_PATH", str(DEFAULT_ACTION_TOKENIZER_SNAPSHOT))
    )
    if not action_tokenizer_snapshot.exists():
        raise FileNotFoundError(f"FAST action tokenizer snapshot not found: {action_tokenizer_snapshot}")

    orig_transformers_tokenizer = transformers.AutoTokenizer.from_pretrained
    orig_transformers_processor = transformers.AutoProcessor.from_pretrained
    orig_processor_module_tokenizer = tokenizer_processor.AutoTokenizer.from_pretrained
    orig_processor_module_processor = tokenizer_processor.AutoProcessor.from_pretrained
    orig_modeling_tokenizer = modeling_pi0_fast.AutoTokenizer.from_pretrained
    orig_paligemma_init = modeling_pi0_fast.PaliGemmaForConditionalGeneration.__init__

    def tokenizer_from_pretrained(name_or_path, *args, **kwargs):
        if str(name_or_path) == "google/paligemma-3b-pt-224":
            return _make_paligemma_tokenizer(tokenizer_model, *args, **kwargs)
        return orig_transformers_tokenizer(name_or_path, *args, **kwargs)

    def processor_from_pretrained(name_or_path, *args, **kwargs):
        if str(name_or_path) == "google/paligemma-3b-pt-224":
            return _PaliGemmaProcessorShim(_make_paligemma_tokenizer(tokenizer_model, *args, **kwargs))
        if str(name_or_path) == "jadechoghari/tokenizer-lib-mean":
            kwargs = dict(kwargs)
            kwargs.setdefault("trust_remote_code", True)
            kwargs.setdefault("local_files_only", True)
            if cache_dir is not None:
                kwargs.setdefault("cache_dir", cache_dir)
            return orig_transformers_processor(str(action_tokenizer_snapshot), *args, **kwargs)
        return orig_transformers_processor(name_or_path, *args, **kwargs)

    def modeling_tokenizer_from_pretrained(name_or_path, *args, **kwargs):
        if str(name_or_path) == "google/paligemma-3b-pt-224":
            return _make_paligemma_tokenizer(tokenizer_model, *args, **kwargs)
        return orig_modeling_tokenizer(name_or_path, *args, **kwargs)

    def paligemma_init(self, config, *args, **kwargs):
        if not hasattr(config, "ignore_index"):
            config.ignore_index = -100
        return orig_paligemma_init(self, config, *args, **kwargs)

    transformers.AutoTokenizer.from_pretrained = tokenizer_from_pretrained
    transformers.AutoProcessor.from_pretrained = processor_from_pretrained
    AutoTokenizer.from_pretrained = tokenizer_from_pretrained
    AutoProcessor.from_pretrained = processor_from_pretrained
    tokenizer_processor.AutoTokenizer.from_pretrained = tokenizer_from_pretrained
    tokenizer_processor.AutoProcessor.from_pretrained = processor_from_pretrained
    modeling_pi0_fast.AutoTokenizer.from_pretrained = modeling_tokenizer_from_pretrained
    modeling_pi0_fast.PaliGemmaForConditionalGeneration.__init__ = paligemma_init
    patch_tokenizers._done = True


def _load_config(checkpoint: str, device: str):
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=Path(checkpoint).exists())
    config.device = device
    config.compile_model = False
    config.gradient_checkpointing = False
    return config


class LeRobotPi0FastPolicy(base_policy.BasePolicy):
    def __init__(self, checkpoint: str, cache_dir: str | None = None, device: str = "cuda"):
        cache_dir = cache_dir or str(DEFAULT_LEROBOT_CACHE)
        checkpoint = _resolve_checkpoint(checkpoint)
        patch_tokenizers(cache_dir=cache_dir)

        config = _load_config(checkpoint, device=device)
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            checkpoint,
            config_filename="policy_preprocessor.json",
            cache_dir=cache_dir,
            local_files_only=Path(checkpoint).exists(),
        )
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            checkpoint,
            config_filename="policy_postprocessor.json",
            cache_dir=cache_dir,
            local_files_only=Path(checkpoint).exists(),
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        self.policy = PI0FastPolicy.from_pretrained(
            checkpoint,
            config=config,
            cache_dir=cache_dir,
            local_files_only=Path(checkpoint).exists(),
            strict=False,
        )
        self.policy.to(device)
        self.policy.eval()
        self.device = torch.device(device)
        self.checkpoint = checkpoint

    @staticmethod
    def _image(image: np.ndarray) -> torch.Tensor:
        arr = np.asarray(image)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32) / 255.0
        if arr.ndim != 3:
            raise ValueError(f"Expected image with 3 dims, got shape {arr.shape}")
        if arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(arr)).float()

    @staticmethod
    def _state(state: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(state, dtype=np.float32).reshape(-1)).float()

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        image = self._image(obs["observation/image"])
        batch = {
            "observation.images.image": image,
            "observation.images.image2": self._image(obs["observation/wrist_image"]),
            "observation.images.empty_camera_0": torch.zeros_like(image),
            "observation.state": self._state(obs["observation/state"]),
            "task": str(obs.get("prompt", "")),
        }
        processed = self.preprocessor(batch)
        actions = self.policy.predict_action_chunk(processed)
        actions = self.postprocessor(actions)
        return {"actions": actions.detach().cpu().numpy()[0]}

    @property
    def metadata(self) -> dict:
        return {"model": "lerobot/pi0fast-libero", "checkpoint": str(self.checkpoint)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default="lerobot/pi0fast-libero")
    parser.add_argument("--cache-dir", default=str(DEFAULT_LEROBOT_CACHE))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy = LeRobotPi0FastPolicy(args.checkpoint, cache_dir=args.cache_dir, device=args.device)
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s, port: %s)", hostname, local_ip, args.port)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
