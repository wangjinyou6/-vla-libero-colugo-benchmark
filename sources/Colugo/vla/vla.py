from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from copy import deepcopy

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.distributed.fsdp.wrap import _module_wrap_policy, _or_policy
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import LlamaTokenizerFast
from .future_guidence import FutureGuidence

from prismatic.models.backbones.llm import LLMBackbone
from prismatic.models.backbones.vision import VisionBackbone
from prismatic.models.vlms.prismatic import PrismaticVLM
from prismatic.overwatch import initialize_overwatch
from prismatic.util.nn_utils import FusedMLPProjector, LinearProjector, MLPProjector

from action_model.action_model import ActionModel
from action_model.models import DiT

overwatch = initialize_overwatch(__name__)
IGNORE_INDEX = -100


class Colugo(nn.Module):
    def __init__(
        self,
        vlm: PrismaticVLM,
        action_model_type: str = "DiT-B",
        token_size: Optional[int] = None,
        action_dim: int = 7,
        Ta: int = 16,
        scale: int = 4,  # for key frames
        use_ema: bool = False,
        pool_size=8,
        norm_stats: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = None,
        obs_loss_weight: float = 0.3,
        **kwargs,
    ) -> None:
        super().__init__()
        if token_size is None:
            token_size = vlm.llm_backbone.embed_dim
        self.action_model = ActionModel(
            model_type=action_model_type,
            token_size=token_size,
            in_channels=action_dim,
            Ta=16,
        )
        self.vlm = vlm
        self.Ta = Ta
        self.scale = scale
        self.pool_size = pool_size
        self.obs_loss_weight = obs_loss_weight

        # === FutureGuidence integration start ===
        # FutureGuidence maps VLM hidden states into DiT-sized slow/fast tokens.
        self.future_guidence = FutureGuidence(
            token_dim=token_size,
            hidden_dim=self.action_model.net.hidden_size,
            num_heads=self.action_model.net.num_heads,
            fast_frames=8,
            slow_frames=2,
        )
        # === FutureGuidence integration end ===

        self.use_ema = use_ema
        if self.use_ema:
            self.ema_diffusion = deepcopy(self.action_model)
            self.ema_diffusion.requires_grad_(False)
            self.all_module_keys = ["action_model", "ema_diffusion", "future_guidence"]
        else:
            self.all_module_keys = ["action_model", "future_guidence"]
        for module_keys in self.vlm.all_module_keys:
            self.all_module_keys.append("vlm." + module_keys)
        self._trainable_module_keys = ["action_model", "future_guidence"]
        self.norm_stats = norm_stats

    @property
    def trainable_module_keys(self) -> List[str]:
        keys = []
        for module_keys in self.vlm.trainable_module_keys:
            keys.append("vlm." + module_keys)
        keys += self._trainable_module_keys
        return keys

    @property
    def llm_backbone(self) -> LLMBackbone:
        return self.vlm.llm_backbone

    @property
    def vision_backbone(self) -> VisionBackbone:
        return self.vlm.vision_backbone

    def freeze_backbones(self, stage):
        self.vlm.freeze_backbones(stage)

    def _num_visual_patches(self) -> int:
        if hasattr(self.vlm.vision_backbone, "num_patches"):
            return self.vlm.vision_backbone.num_patches
        if self.vlm.vision_backbone.featurizer is not None:
            return self.vlm.vision_backbone.featurizer.patch_embed.num_patches
        if (
            hasattr(self.vlm.vision_backbone, "siglip_featurizer")
            and self.vlm.vision_backbone.siglip_featurizer is not None
        ):
            return self.vlm.vision_backbone.siglip_featurizer.patch_embed.num_patches
        raise ValueError("No vision backbone found")

    def _build_hidden_state_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None

        num_patch = self._num_visual_patches()
        # === FutureGuidence hidden-state mask start ===
        # VLM hidden states are [BOS] + visual patch tokens + text tokens after BOS.
        # Insert all-ones visual masks so the mask aligns with output.hidden_states[-1].
        visual_attention_mask = torch.ones(
            attention_mask.shape[0],
            num_patch,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        hidden_state_attention_mask = torch.cat(
            [
                attention_mask[:, :1],
                visual_attention_mask,
                attention_mask[:, 1:],
            ],
            dim=1,
        )
        if hidden_state_attention_mask.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                "Hidden-state mask length does not match VLM hidden states: "
                f"{tuple(hidden_state_attention_mask.shape)} vs {tuple(hidden_states.shape)}."
            )
        # === FutureGuidence hidden-state mask end ===
        return hidden_state_attention_mask

    def _extract_text_hidden_states(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_patch = self._num_visual_patches()
        return torch.cat([hidden_states[:, :1], hidden_states[:, num_patch + 1 :]], dim=1)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        fast_future_pixel_values: Optional[Dict[str, torch.FloatTensor]] = None,
        slow_future_pixel_values: Optional[Dict[str, torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        actions: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        repeated_diffusion_steps: int = 4,
        action_masks=None,
    ) -> Tuple:
        output: CausalLMOutputWithPast = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if output.hidden_states is None:
            raise ValueError("Colugo.forward requires `output_hidden_states=True` to build FutureGuidence tokens.")

        last_hidden = output.hidden_states[-1]
        hidden_state_attention_mask = self._build_hidden_state_attention_mask(attention_mask, last_hidden)

        text_hidden = self._extract_text_hidden_states(last_hidden)
        last_true_indices = attention_mask.long().sum(dim=1) - 1
        expanded_indices = last_true_indices.unsqueeze(-1).expand(-1, text_hidden.size(-1))
        cognition_features = text_hidden.gather(1, expanded_indices.unsqueeze(1))  # [B, 1, D]

        # === FutureGuidence integration start ===
        fast_tokens, slow_tokens, slow_future, fast_future = self.future_guidence(
            output.hidden_states,
            attention_mask=hidden_state_attention_mask,
        )
        # === FutureGuidence integration end ===

        fast_tokens_repeated = fast_tokens.repeat(repeated_diffusion_steps, 1, 1)
        slow_tokens_repeated = slow_tokens.repeat(repeated_diffusion_steps, 1, 1)
        actions_future = actions[:, -self.Ta :, :]
        actions_repeated = actions_future.repeat(repeated_diffusion_steps, 1, 1)
        cognition_features_repeated = cognition_features.repeat(
            repeated_diffusion_steps, 1, 1
        )  # [repeated_diffusion_steps*B, 1, D]
        act_loss = self.action_model.loss(
            actions_repeated,
            cognition_features_repeated,
            fast_tokens=fast_tokens_repeated,
            slow_tokens=slow_tokens_repeated,
        )

        if (
            fast_future_pixel_values is None
            or slow_future_pixel_values is None
            or "rgb" not in fast_future_pixel_values
            or "rgb" not in slow_future_pixel_values
        ):
            raise ValueError("Colugo.forward requires fast/slow future RGB targets from the dataset.")

        target_fast_future = fast_future_pixel_values["rgb"].to(device=fast_future.device, dtype=fast_future.dtype)
        target_slow_future = slow_future_pixel_values["rgb"].to(device=slow_future.device, dtype=slow_future.dtype)
        obs_loss = F.mse_loss(fast_future, target_fast_future) + F.mse_loss(slow_future, target_slow_future)

        loss = act_loss + self.obs_loss_weight * obs_loss
        return loss, output, act_loss, obs_loss

    def get_fsdp_wrapping_policy(self) -> Callable:
        """Return an FSDP _or_policy over the policies returned by each individual backbone (and our VLM policy)."""
        vision_fsdp_wrapping_policy = self.vlm.vision_backbone.get_fsdp_wrapping_policy()
        llm_fsdp_wrapping_policy = self.vlm.llm_backbone.get_fsdp_wrapping_policy()

        # Get Prismatic Wrapping Policy =>> just a module wrapping policy around `self.projector` and DiT
        prismatic_fsdp_wrapping_policy = partial(
            _module_wrap_policy,
            module_classes={LinearProjector, MLPProjector, FusedMLPProjector, DiT, FutureGuidence},
        )

        return partial(
            _or_policy,
            policies=[
                vision_fsdp_wrapping_policy,
                llm_fsdp_wrapping_policy,
                prismatic_fsdp_wrapping_policy,
            ],
        )

    def load_ema_to_weights(self):
        """Load the EMA state dict to the weights."""
        if self.use_ema:
            self.action_model.load_state_dict(self.ema_diffusion.state_dict())
            del self.ema_diffusion

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: Path,
        model_id: str,
        vision_backbone: VisionBackbone,
        llm_backbone: LLMBackbone,
        enable_mixed_precision_training: bool = True,
        arch_specifier: str = "gelu-mlp",
        freeze_weights: bool = True,
        action_dim: int = 7,
        Ta: int = 16,
        action_model_type: str = "DiT-B",
        use_ema: bool = False,
        norm_stats=None,
        obs_loss_weight: float = 0.3,
        **kwargs,
    ) -> Colugo:
        vlm = PrismaticVLM(
            model_id,
            vision_backbone,
            llm_backbone,
            enable_mixed_precision_training=enable_mixed_precision_training,
            arch_specifier=arch_specifier,
            **kwargs,
        )

        model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")["model"]
        assert (
            "projector" in model_state_dict and "llm_backbone" in model_state_dict
        ), "PrismaticVLM `from_pretrained` expects checkpoint with keys for `projector` AND `llm_backbone`!"

        vlm.projector.load_state_dict(model_state_dict["projector"])
        vlm.llm_backbone.load_state_dict(model_state_dict["llm_backbone"])
        if "vision_backbone" in model_state_dict.keys():
            vlm.vision_backbone.load_state_dict(model_state_dict["vision_backbone"])

        # Freeze Weights
        if freeze_weights:
            vlm.requires_grad_(False)
            vlm.eval()

        # Initialize Colugo
        colugo = Colugo(
            vlm,
            token_size=vlm.llm_backbone.llm.lm_head.in_features,
            action_dim=action_dim,
            Ta=Ta,
            action_model_type=action_model_type,
            use_ema=use_ema,
            norm_stats=norm_stats,
            obs_loss_weight=obs_loss_weight,
        )

        # Load ActionModel from Checkpoint
        if "action_model" in model_state_dict:
            print("\033[92mLoading ActionModel from checkpoint.\033[0m")
            colugo.action_model.load_state_dict(model_state_dict["action_model"], strict=False)
            if "ema_diffusion" in model_state_dict and use_ema:
                colugo.ema_diffusion.load_state_dict(model_state_dict["ema_diffusion"], strict=False)
            elif use_ema:
                colugo.ema_diffusion.load_state_dict(model_state_dict["action_model"], strict=False)
        else:
            overwatch.warning("No ActionModel found in the pretrained checkpoint. Initializing a new one.")

        # Load FutureGuidence from Checkpoint
        if "future_guidence" in model_state_dict:
            print("\033[92mLoading FutureGuidence from checkpoint.\033[0m")
            colugo.future_guidence.load_state_dict(model_state_dict["future_guidence"], strict=False)
        else:
            print("\033[93mNo FutureGuidence found in the pretrained checkpoint. Initializing a new one.\033[0m")

        return colugo

    @torch.inference_mode()
    def predict_action(
        self,
        image: Image,
        instruction: str,
        unnorm_key: Optional[str] = None,
        calvin_deploy: bool = False,
        **kwargs: str,
    ) -> np.ndarray:
        """
        Core function for VLA inference; maps input image and task instruction to continuous action.

        @param image: PIL Image as [height, width, 3]
        @param instruction: Task instruction string
        @param unnorm_key: Optional dataset name for retrieving un-normalizing statistics; if None, checks that model
                           was trained only on a single dataset, and retrieves those statistics.

        @return Unnormalized (continuous) action vector --> end-effector deltas.
        """
        image_transform, tokenizer = self.vlm.vision_backbone.image_transform, self.vlm.llm_backbone.tokenizer

        # Build VLA Prompt
        prompt_builder = self.vlm.get_prompt_builder()
        prompt_builder.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
        prompt_text = prompt_builder.get_prompt()
        input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(self.vlm.device)
        if isinstance(tokenizer, LlamaTokenizerFast):
            # Note: We need to add this special empty token ('') after the colon (':') token in "ASSISTANT:"
            #       insert it to match the inputs seen at training time. The empty token is at index 29871.
            #       We also need to add the special cognition token at index 2 (i.e. the EOS token).
            input_ids = torch.cat(
                (input_ids, torch.unsqueeze(torch.Tensor([29871, 2]).long(), dim=0).to(self.vlm.device)), dim=1
            )
        else:
            raise ValueError(f"Unsupported `tokenizer` type = {type(tokenizer)}")
        attention_mask = torch.ones_like(input_ids, device=input_ids.device)

        pixel_values = image_transform(image)
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(self.vlm.device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(self.vlm.device) for k, v in pixel_values.items()}
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.vlm.llm_backbone.half_precision_dtype

        # Generate cognition feature through vlm
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=self.vlm.enable_mixed_precision_training):
            # fmt: off
            output = super(PrismaticVLM, self.vlm).generate(
                input_ids=input_ids,                            # Shape: [1, seq]
                attention_mask=attention_mask,                  # Shape: [1, seq]
                pixel_values=pixel_values,                      # Shape: [1, 3, res, res] or Dict[str, ...]
                max_new_tokens=1,
                output_hidden_states=True, 
                return_dict_in_generate=True,
                **kwargs
            )
            # fmt: on

        # Extract cognition feature
        prefill_hidden_states = output.hidden_states[0]
        prefill_last_hidden = prefill_hidden_states[-1]
        hidden_state_attention_mask = self._build_hidden_state_attention_mask(attention_mask, prefill_last_hidden)
        # === FutureGuidence inference start ===
        # Inference only needs the guidance tokens; decoder video reconstruction is skipped.
        fast_tokens, slow_tokens = self.future_guidence.encode_tokens(
            prefill_hidden_states,
            attention_mask=hidden_state_attention_mask,
        )
        # === FutureGuidence inference end ===

        cognition_features = prefill_last_hidden[:, -1, :]
        assert (cognition_features.shape[0], cognition_features.shape[1]) == (
            1,
            self.vlm.llm_backbone.embed_dim,
        ), "Batch size must be 1 for action prediction"
        model_dtype = next(self.action_model.net.parameters()).dtype
        cognition_features = cognition_features.unsqueeze(1).to(model_dtype)  # [B, 1, D]
        fast_tokens = fast_tokens.to(dtype=model_dtype)
        slow_tokens = slow_tokens.to(dtype=model_dtype)
        samples = self.action_model.inference(cognition_features, fast_tokens=fast_tokens, slow_tokens=slow_tokens)

        normalized_actions = samples[0].cpu().numpy()
        action_norm_stats = self.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        if not calvin_deploy:
            normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
        else:
            normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.0, -1, 1)
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        return actions, normalized_actions

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                "Your model was trained on more than one dataset, "
                "please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            "The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key

    def get_action_dim(self, unnorm_key=None):
        """Dimensionality of the policy's action space."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return len(self.norm_stats[unnorm_key]["action"]["q01"])

    def get_action_stats(self, unnorm_key=None):
        """Dimensionality of the policy's action space."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return self.norm_stats[unnorm_key]["action"]
