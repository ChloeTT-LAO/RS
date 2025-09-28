# Example usage (in your training or inference script)
import torch
from src.cross_rsvlm.configuration.configuration_cross_rsvlm import CrossRSVLMConfig
from src.cross_rsvlm.models.modeling_cross_rsvlm import CrossRSVLMModel
from src.cross_rsvlm.processing.processing_cross_rsvlm import CrossRSVLMProcessor

# 1) Configure DOFA-CLIP as vision encoder and Qwen-3-8B as frozen LLM
config = CrossRSVLMConfig(
    vision={
        "model_name_or_path": "earthflow/DOFA",  # triggers local DOFA wrapper in libs/DOFA
        "hidden_size": 768,
        "image_size": 224,
        "mean_rgb": (0.48145466, 0.4578275, 0.40821073),
        "std_rgb": (0.26862954, 0.26130258, 0.27577711),
        "mean_sar": (0.5, 0.5),
        "std_sar": (0.5, 0.5),
    },
    llm_model_name_or_path="Qwen/Qwen3-8B",   # frozen
    connector_num_layers=2,                   # simple MLP connector depth (ablation-ready)
    connector_activation="gelu",
    temporal_fusion_type="cross_attn",
    temporal_num_layers=2,
    temporal_num_heads=16,
    temporal_intermediate_size=8192,
    use_mrope=True,
    rope_theta=10000.0,
)

# 2) Build model and processor
model = CrossRSVLMModel(config)
processor = CrossRSVLMProcessor(config)

# 3) Prepare inputs
batch = processor(
    rgb_pre_path="path/to/optical_pre.png",   # optical image (RGB)
    sar_post_path="path/to/sar_post.png",     # SAR image (1 or 2 channels supported)
    prompt="Describe significant changes between pre and post imagery.",
)

# 4) Forward or generate
with torch.no_grad():
    out = model.generate(
        pixel_values_pre=batch["pixel_values_pre"].to(model.device),
        pixel_values_post=batch["pixel_values_post"].to(model.device),
        input_ids=batch["input_ids"].to(model.device),
        attention_mask=batch["attention_mask"].to(model.device),
        generation_kwargs={"max_new_tokens": 128, "do_sample": False},
    )
    print(out.generate_ids)


