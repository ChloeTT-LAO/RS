from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from transformers import PretrainedConfig


@dataclass
class VisionConfig:
    """Lightweight vision config holder used inside CrossRSVLMConfig.

    This mirrors the essential pieces needed from the vision backbone.
    """

    model_name_or_path: str = "models/earthflow/DOFA"
    hidden_size: int = 768
    image_size: int = 224
    rgb_channels: int = 3
    sar_channels: int = 2
    mean_rgb: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    std_rgb: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
    mean_sar: tuple[float, float] = (0.5, 0.5)
    std_sar: tuple[float, float] = (0.5, 0.5)


class CrossRSVLMConfig(PretrainedConfig):
    model_type = "cross_rsvlm"

    def __init__(
        self,
        vision: Optional[dict] = None,
        llm_model_name_or_path: str = "models/Qwen/Qwen3-8B",  # frozen LLM (dense)
        llm_hidden_size: int = 4096,
        connector_hidden_size: int = 4096,
        connector_num_layers: int = 2,
        connector_activation: str = "gelu",
        projector_type: str = "mlp",
        temporal_fusion_type: str = "cross_attn",
        temporal_num_layers: int = 2,
        temporal_num_heads: int = 16,
        temporal_intermediate_size: int = 8192,
        use_mrope: bool = True,
        rope_theta: float = 10000.0,
        rope_fraction: float = 1.0,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        vision = vision or {}
        self.vision = VisionConfig(**vision).__dict__

        self.llm_model_name_or_path = llm_model_name_or_path
        self.llm_hidden_size = llm_hidden_size

        self.connector_hidden_size = connector_hidden_size
        self.connector_num_layers = connector_num_layers
        self.connector_activation = connector_activation
        self.projector_type = projector_type

        self.temporal_fusion_type = temporal_fusion_type
        self.temporal_num_layers = temporal_num_layers
        self.temporal_num_heads = temporal_num_heads
        self.temporal_intermediate_size = temporal_intermediate_size

        self.use_mrope = use_mrope
        self.rope_theta = rope_theta
        self.rope_fraction = rope_fraction

    @property
    def vision_hidden_size(self) -> int:
        return int(self.vision["hidden_size"])  # type: ignore[index]

    @property
    def image_size(self) -> int:
        return int(self.vision["image_size"])  # type: ignore[index]


