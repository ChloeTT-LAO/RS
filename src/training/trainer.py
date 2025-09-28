from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from ..models import CrossRSVLMModel


@dataclass
class FinetuneBatch:
    pixel_values_pre: torch.Tensor
    pixel_values_post: torch.Tensor
    input_ids: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    labels: Optional[torch.Tensor] = None


class CrossRSVLMTrainer(Trainer):
    model: CrossRSVLMModel

    def compute_loss(self, model: CrossRSVLMModel, inputs: Dict[str, Any], return_outputs: bool = False):
        outputs = model(
            pixel_values_pre=inputs["pixel_values_pre"],
            pixel_values_post=inputs["pixel_values_post"],
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            labels=inputs.get("labels"),
        )
        loss = outputs.loss if outputs.loss is not None else torch.tensor(0.0, device=model.device)
        return (loss, outputs) if return_outputs else loss


def run_finetune(
    model: CrossRSVLMModel,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset] = None,
    output_dir: str = "outputs/cross_rsvlm",
    per_device_train_batch_size: int = 1,
    per_device_eval_batch_size: int = 1,
    num_train_epochs: int = 1,
    learning_rate: float = 5e-5,
    logging_steps: int = 10,
    save_steps: int = 1000,
    fp16: bool = False,
    bf16: bool = False,
) -> CrossRSVLMModel:
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        save_steps=save_steps,
        fp16=fp16,
        bf16=bf16,
        remove_unused_columns=False,
    )

    trainer = CrossRSVLMTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=None,
        data_collator=None,
    )

    trainer.train()
    return model


