"""
qwen2.py

LLM backbone wrapper for Qwen2 causal language models.
"""

from pathlib import Path
from typing import Optional, Sequence, Type

import torch
from torch import nn as nn
from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM
from transformers.modeling_utils import no_init_weights
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from prismatic.models.backbones.llm.base_llm import HFCausalLLMBackbone
from prismatic.models.backbones.llm.prompting import PromptBuilder
from prismatic.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


QWEN2_MODELS = {
    "llava-onevision-qwen2-0.5b": {
        "llm_family": "qwen2",
        "hf_hub_path": "/root/autodl-tmp/Colugo/pretrained/llava-onevision-qwen2-0.5b-ov-hf",
    },
}


class Qwen2PromptBuilder(PromptBuilder):
    def __init__(self, model_family: str, system_prompt: Optional[str] = None) -> None:
        super().__init__(model_family, system_prompt)
        self.turns = []

    def add_turn(self, role: str, message: str) -> str:
        role = "user" if role in {"human", "user"} else "assistant"
        self.turns.append({"role": role, "content": message.replace("<image>", "").strip()})
        return message

    def get_potential_prompt(self, user_msg: str) -> str:
        prompt_copy = list(self.turns)
        prompt_copy.append({"role": "user", "content": user_msg.replace("<image>", "").strip()})
        original_turns, self.turns = self.turns, prompt_copy
        prompt = self.get_prompt()
        self.turns = original_turns
        return prompt

    def get_prompt(self) -> str:
        pieces = []
        for idx, turn in enumerate(self.turns):
            role, content = turn["role"], turn["content"]
            if role == "assistant" and content == "" and idx == len(self.turns) - 1:
                pieces.append("<|im_start|>assistant\n")
            else:
                pieces.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if not self.turns or self.turns[-1]["role"] != "assistant":
            pieces.append("<|im_start|>assistant\n")
        return "".join(pieces).rstrip()


class Qwen2LLMBackbone(HFCausalLLMBackbone):
    def __init__(
        self,
        llm_backbone_id: str,
        llm_max_length: int = 2048,
        hf_token: Optional[str] = None,
        inference_mode: bool = False,
        use_flash_attention_2: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.identifier = llm_backbone_id
        self.llm_family = QWEN2_MODELS[llm_backbone_id]["llm_family"]
        self.llm_max_length = llm_max_length
        self.inference_mode = inference_mode

        hf_hub_path = QWEN2_MODELS[llm_backbone_id]["hf_hub_path"]
        full_config = AutoConfig.from_pretrained(hf_hub_path, token=hf_token, trust_remote_code=True)
        qwen2_config = full_config.text_config if getattr(full_config, "model_type", None) == "llava_onevision" else full_config

        with no_init_weights():
            overwatch.info(f"Building empty [bold]qwen2[/] LLM from [underline]`{hf_hub_path}`[/]", ctx_level=1)
            self.llm = Qwen2ForCausalLM._from_config(qwen2_config)
        self._load_language_model_weights(Path(hf_hub_path))

        self.llm.config.use_cache = bool(inference_mode)
        if not inference_mode:
            self.llm.enable_input_require_grads()

        overwatch.info(f"Loading [bold]qwen2[/] tokenizer from [underline]`{hf_hub_path}`[/]", ctx_level=1)
        self.tokenizer = AutoTokenizer.from_pretrained(
            hf_hub_path,
            model_max_length=self.llm_max_length,
            token=hf_token,
            padding_side="right",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm.config.pad_token_id = self.tokenizer.pad_token_id

    def _load_language_model_weights(self, model_path: Path) -> None:
        model_file = model_path / "model.safetensors"
        if not model_file.exists():
            raise FileNotFoundError(f"Missing Qwen2 language-model weights at `{model_file}`")

        from safetensors.torch import safe_open

        language_state_dict = {}
        with safe_open(model_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("language_model."):
                    language_state_dict[key.removeprefix("language_model.")] = f.get_tensor(key)

        if not language_state_dict:
            raise ValueError(f"No `language_model.*` tensors found in `{model_file}`")

        missing, unexpected = self.llm.load_state_dict(language_state_dict, strict=False)
        if missing == ["lm_head.weight"]:
            self.llm.tie_weights()
            missing = []
        if missing or unexpected:
            raise ValueError(
                "Failed to load Qwen2 language-model weights cleanly: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

    @property
    def prompt_builder_fn(self) -> Type[PromptBuilder]:
        return Qwen2PromptBuilder

    @property
    def transformer_layer_cls(self) -> Type[nn.Module]:
        return Qwen2DecoderLayer

    @property
    def half_precision_dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def last_layer_finetune_modules(self) -> Sequence[nn.Module]:
        return (self.llm.model.embed_tokens, self.llm.model.layers[-1], self.llm.lm_head)
