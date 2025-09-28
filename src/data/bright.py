from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import json
import os

import torch
from torch.utils.data import Dataset


@dataclass
class BrightExample:
    rgb_pre_path: str
    sar_post_path: str
    prompt: str
    answer: Optional[str] = None


class BrightDataset(Dataset):
    """Minimal BRIGHT-like dataset reader.

    Expects a JSONL or JSON file with entries containing keys:
      - rgb_pre_path
      - sar_post_path
      - prompt
      - answer (optional)
    Paths are treated as relative to the data_dir provided.
    """

    def __init__(self, data_file: str, data_dir: Optional[str] = None) -> None:
        super().__init__()
        self.data: List[BrightExample] = []
        self.data_dir = data_dir

        if data_file.endswith(".jsonl"):
            with open(data_file, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    self.data.append(self._to_example(item))
        else:
            with open(data_file, "r", encoding="utf-8") as f:
                items = json.load(f)
                for item in items:
                    self.data.append(self._to_example(item))

    def _resolve_path(self, p: str) -> str:
        if self.data_dir is not None and not os.path.isabs(p):
            return os.path.join(self.data_dir, p)
        return p

    def _to_example(self, item: Dict) -> BrightExample:
        rgb = self._resolve_path(item["rgb_pre_path"])  # noqa: E501
        sar = self._resolve_path(item["sar_post_path"])  # noqa: E501
        prompt = item.get("prompt", "")
        answer = item.get("answer")
        return BrightExample(rgb_pre_path=rgb, sar_post_path=sar, prompt=prompt, answer=answer)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> BrightExample:
        return self.data[idx]


class BrightCollator:
    def __init__(self, processor, augment: Optional[Dict] = None) -> None:
        self.processor = processor
        self.augment = augment

    def __call__(self, batch: List[BrightExample]):
        # For simplicity, process one by one and stack
        pixel_values_pre = []
        pixel_values_post = []
        input_ids = []
        attention_mask = []
        labels = []
        for ex in batch:
            processed = self.processor(
                rgb_pre_path=ex.rgb_pre_path,
                sar_post_path=ex.sar_post_path,
                prompt=ex.prompt,
                augment=self.augment,
            )
            pixel_values_pre.append(processed["pixel_values_pre"])
            pixel_values_post.append(processed["pixel_values_post"])
            input_ids.append(processed["input_ids"]) 
            attention_mask.append(processed["attention_mask"]) 
            if ex.answer is not None:
                tok = self.processor.tokenizer(ex.answer, return_tensors="pt")
                labels.append(tok["input_ids"]) 

        batch_out = {
            "pixel_values_pre": torch.cat(pixel_values_pre, dim=0),
            "pixel_values_post": torch.cat(pixel_values_post, dim=0),
            "input_ids": torch.cat(input_ids, dim=0),
            "attention_mask": torch.cat(attention_mask, dim=0),
        }
        if len(labels) > 0:
            batch_out["labels"] = torch.cat(labels, dim=0)
        return batch_out


