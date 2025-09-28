from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import AutoTokenizer

from ..configuration.configuration_cross_rsvlm import CrossRSVLMConfig
from .image_processing_cross_rsvlm import CrossRSVLMImageProcessor


class CrossRSVLMProcessor:
    def __init__(self, config: CrossRSVLMConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name_or_path, use_fast=True, trust_remote_code=True)
        self.image_processor = CrossRSVLMImageProcessor(
            image_size=config.image_size,
            mean_rgb=tuple(config.vision["mean_rgb"]),
            std_rgb=tuple(config.vision["std_rgb"]),
            mean_sar=tuple(config.vision["mean_sar"]),
            std_sar=tuple(config.vision["std_sar"]),
        )

    @classmethod
    def from_pretrained(cls, _: str, config: CrossRSVLMConfig) -> "CrossRSVLMProcessor":
        # Lightweight: rely on provided config and underlying tokenizer from llm
        return cls(config)

    def __call__(
        self,
        rgb_pre_path: str,
        sar_post_path: str,
        prompt: str,
        augment: Optional[Dict] = None,
        max_length: int = 1024,
        padding: bool | str = "longest",
        return_tensors: str = "pt",
    ) -> Dict[str, Any]:
        images = self.image_processor(rgb_pre_path=rgb_pre_path, sar_post_path=sar_post_path, augment=augment)
        tokenized = self.tokenizer(
            prompt,
            max_length=max_length,
            padding=padding,
            truncation=True,
            return_tensors=return_tensors,
        )
        out: Dict[str, Any] = {
            "pixel_values_pre": torch.tensor(images["pixel_values_pre"]).unsqueeze(0),
            "pixel_values_post": torch.tensor(images["pixel_values_post"]).unsqueeze(0),
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        }
        return out


