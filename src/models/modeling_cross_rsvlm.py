from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    PreTrainedModel,
)
from transformers.modeling_outputs import BaseModelOutputWithPast

from ..configuration.configuration_cross_rsvlm import CrossRSVLMConfig
from ..temporal.temporal_fusion import TemporalFusionEncoder


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class ProjectorMLP(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_layers: int, activation: str):
        super().__init__()
        layers: List[nn.Module] = []
        hidden = out_features
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_features if i == 0 else hidden, hidden))
            layers.append(_get_activation(activation))
        layers.append(nn.Linear(hidden if num_layers > 1 else in_features, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CrossRSVLMPreTrainedModel(PreTrainedModel):
    config_class = CrossRSVLMConfig
    base_model_prefix = "cross_rsvlm"
    supports_gradient_checkpointing = True

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


@dataclass
class CrossRSVLMOutput:
    loss: Optional[Tensor]
    logits: Optional[Tensor]
    generate_ids: Optional[Tensor]
    llm_outputs: Optional[BaseModelOutputWithPast]


class CrossRSVLMModel(CrossRSVLMPreTrainedModel):
    def __init__(self, config: CrossRSVLMConfig):
        super().__init__(config)

        # Vision encoder (DOFA-CLIP or HF AutoModel). Frozen by default
        vision_name = str(config.vision["model_name_or_path"])  # type: ignore[index]
        if "DOFA" in vision_name or "dofa" in vision_name:
            # Load local DOFA implementation
            from importlib import import_module
            dofa_hub = import_module("libs.DOFA.hubconf")
            # Use vit_base_dofa by default; allow override via model_name_or_path suffix
            self.vision_encoder = getattr(dofa_hub, "vit_base_dofa")(pretrained=True, strict=False, img_size=config.image_size)
            self.vision_is_dofa = True
            self.vision_hidden_size = int(config.vision["hidden_size"])  # type: ignore[index]
        else:
            self.vision_encoder = AutoModel.from_pretrained(
                vision_name, trust_remote_code=True
            )
            self.vision_is_dofa = False
            self.vision_hidden_size = int(config.vision["hidden_size"])  # type: ignore[index]
        for p in self.vision_encoder.parameters():
            p.requires_grad = False

        # Temporal fusion for pre/post sequences
        self.temporal_fusion = TemporalFusionEncoder(
            hidden_size=self.vision_hidden_size,
            num_layers=config.temporal_num_layers,
            num_heads=config.temporal_num_heads,
            intermediate_size=config.temporal_intermediate_size,
            fusion_type=config.temporal_fusion_type,
            use_mrope=config.use_mrope,
            rope_theta=config.rope_theta,
        )

        # Projector from vision hidden to LLM hidden
        self.projector = ProjectorMLP(
            in_features=self.vision_hidden_size,
            out_features=self.llm.get_input_embeddings().embedding_dim,
            num_layers=config.connector_num_layers,
            activation=config.connector_activation,
        )

        # Frozen LLM backbone (Qwen3-8B by default)
        self.llm = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name_or_path, trust_remote_code=True
        )
        for p in self.llm.parameters():
            p.requires_grad = False

        self.gradient_checkpointing = False

    def get_vision_features(self, pixel_values_pre: Tensor, pixel_values_post: Tensor) -> Tensor:
        # Expect shapes: [batch, channels, h, w] for each
        if getattr(self, "vision_is_dofa", False):
            # DOFA expects 3-channel input and a wave list; we emulate two-band SAR by repeating to 3
            def _prep(x: Tensor) -> Tensor:
                if x.size(1) == 1:
                    x = x.repeat(1, 3, 1, 1)
                elif x.size(1) == 2:
                    x = torch.cat([x, x[:, :1]], dim=1)
                elif x.size(1) >= 3:
                    x = x[:, :3]
                return x

            waves_rgb = torch.tensor([0.665, 0.56, 0.49], device=pixel_values_pre.device, dtype=torch.float32)
            waves_sar = torch.tensor([3.75, 3.75, 3.75], device=pixel_values_post.device, dtype=torch.float32)

            x_pre = _prep(pixel_values_pre)
            x_post = _prep(pixel_values_post)

            # DOFA forward returns pooled embedding; adapt forward to expose token seq if needed
            feats_pre = self.vision_encoder.forward_features(x_pre, wave_list=waves_rgb)
            feats_post = self.vision_encoder.forward_features(x_post, wave_list=waves_sar)
            # Expand pooled embeddings to length-1 token sequences
            feats_pre = feats_pre.unsqueeze(1)
            feats_post = feats_post.unsqueeze(1)
        else:
            vision_outputs_pre = self.vision_encoder(pixel_values=pixel_values_pre)
            vision_outputs_post = self.vision_encoder(pixel_values=pixel_values_post)
            if hasattr(vision_outputs_pre, "last_hidden_state"):
                feats_pre = vision_outputs_pre.last_hidden_state
                feats_post = vision_outputs_post.last_hidden_state
            else:
                feats_pre = vision_outputs_pre[0]
                feats_post = vision_outputs_post[0]

        # Fuse temporally across pre/post sequences
        fused_tokens = self.temporal_fusion(feats_pre, feats_post)
        return fused_tokens

    def build_llm_inputs(
        self,
        fused_visual_tokens: Tensor,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        past_key_values: Optional[Any] = None,
    ) -> Dict[str, Tensor]:
        # Project to LLM hidden size
        projected = self.projector(fused_visual_tokens)  # [b, v, h]

        # Handle text embeddings via LLM embedding matrix if using inputs_embeds path
        if input_ids is not None:
            text_embeds = self.llm.get_input_embeddings()(input_ids)
            inputs_embeds = torch.cat([projected, text_embeds], dim=1)

            if attention_mask is None:
                attention_mask = input_ids.new_ones(input_ids.shape)
            # Visual tokens are visible to all subsequent tokens; prepend mask of ones
            visual_mask = attention_mask.new_ones((attention_mask.size(0), projected.size(1)))
            attention_mask = torch.cat([visual_mask, attention_mask], dim=1)

            if labels is not None:
                # Ignore loss on visual tokens with -100
                ignore = labels.new_full((labels.size(0), projected.size(1)), -100)
                labels = torch.cat([ignore, labels], dim=1)

            return {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "labels": labels,
                "past_key_values": past_key_values,
            }
        else:
            # Purely visual prompting (rare); pass as inputs_embeds
            visual_mask = fused_visual_tokens.new_ones((fused_visual_tokens.size(0), fused_visual_tokens.size(1)), dtype=torch.long)
            return {
                "inputs_embeds": projected,
                "attention_mask": visual_mask,
                "past_key_values": past_key_values,
            }

    def forward(
        self,
        pixel_values_pre: Tensor,
        pixel_values_post: Tensor,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
    ) -> CrossRSVLMOutput:
        fused_visual_tokens = self.get_vision_features(pixel_values_pre, pixel_values_post)
        llm_inputs = self.build_llm_inputs(
            fused_visual_tokens=fused_visual_tokens,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            past_key_values=past_key_values,
        )

        outputs = self.llm(**llm_inputs, use_cache=use_cache, return_dict=True)
        loss = outputs.loss if hasattr(outputs, "loss") else None
        logits = outputs.logits if hasattr(outputs, "logits") else None
        return CrossRSVLMOutput(loss=loss, logits=logits, generate_ids=None, llm_outputs=outputs)

    @torch.no_grad()
    def generate(
        self,
        pixel_values_pre: Tensor,
        pixel_values_post: Tensor,
        input_ids: Optional[Tensor],
        attention_mask: Optional[Tensor] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> CrossRSVLMOutput:
        generation_kwargs = generation_kwargs or {}
        fused_visual_tokens = self.get_vision_features(pixel_values_pre, pixel_values_post)
        llm_inputs = self.build_llm_inputs(
            fused_visual_tokens=fused_visual_tokens,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
        )
        generate_ids = self.llm.generate(**llm_inputs, **generation_kwargs)
        return CrossRSVLMOutput(loss=None, logits=None, generate_ids=generate_ids, llm_outputs=None)


