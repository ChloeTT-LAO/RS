from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from ..data.augment import random_fliplr, random_flipud, random_rot90


class CrossRSVLMImageProcessor:
    """Minimal image processor handling RGB and SAR inputs.

    - Resizes to square `image_size`
    - Normalizes with separate stats for RGB and SAR
    - Returns channel-first float32 arrays
    """

    def __init__(
        self,
        image_size: int,
        mean_rgb: Tuple[float, float, float],
        std_rgb: Tuple[float, float, float],
        mean_sar: Tuple[float, float],
        std_sar: Tuple[float, float],
    ) -> None:
        self.image_size = int(image_size)
        self.mean_rgb = np.array(mean_rgb, dtype=np.float32)
        self.std_rgb = np.array(std_rgb, dtype=np.float32)
        self.mean_sar = np.array(mean_sar, dtype=np.float32)
        self.std_sar = np.array(std_sar, dtype=np.float32)

    def _resize(self, img: Image.Image) -> Image.Image:
        return img.resize((self.image_size, self.image_size), Image.BICUBIC)

    def _load_rgb_raw(self, path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img).astype(np.float32) / 255.0  # HWC, [0,1]
        return arr

    def _load_sar_raw(self, path: str) -> np.ndarray:
        img = Image.open(path)
        if img.mode == "I;16":
            arr = np.array(img, dtype=np.uint16).astype(np.float32) / 65535.0
            arr = np.stack([arr, arr], axis=-1)
        elif img.mode == "L":
            arr = np.asarray(img).astype(np.float32) / 255.0
            arr = np.stack([arr, arr], axis=-1)
        else:
            img = img.convert("LA")
            arr = np.asarray(img)[..., :2].astype(np.float32) / 255.0
        return arr  # HWC with 2 channels

    def _apply_augment(self, rgb_hwc: np.ndarray, sar_hwc: np.ndarray, augment: Optional[Dict]) -> tuple[np.ndarray, np.ndarray]:
        if not augment:
            return rgb_hwc, sar_hwc
        # Operate on copies to avoid in-place surprises
        rgb, sar = rgb_hwc, sar_hwc
        if bool(augment.get("hflip", True)):
            rgb, sar, _ = random_fliplr(rgb, sar, np.zeros(rgb.shape[:2], dtype=np.uint8))
        if bool(augment.get("vflip", True)):
            rgb, sar, _ = random_flipud(rgb, sar, np.zeros(rgb.shape[:2], dtype=np.uint8))
        if bool(augment.get("rot90", True)):
            rgb, sar, _ = random_rot90(rgb, sar, np.zeros(rgb.shape[:2], dtype=np.uint8))
        return rgb, sar

    def _resize_arrays(self, rgb_hwc: np.ndarray, sar_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb_pil = Image.fromarray((np.clip(rgb_hwc, 0.0, 1.0) * 255.0).astype(np.uint8))
        rgb_pil = self._resize(rgb_pil)
        rgb_resized = np.asarray(rgb_pil).astype(np.float32) / 255.0

        # Resize each SAR channel independently
        ch0 = Image.fromarray((np.clip(sar_hwc[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8))
        ch1 = Image.fromarray((np.clip(sar_hwc[..., 1], 0.0, 1.0) * 255.0).astype(np.uint8))
        ch0 = self._resize(ch0)
        ch1 = self._resize(ch1)
        sar_resized = np.stack([
            np.asarray(ch0).astype(np.float32) / 255.0,
            np.asarray(ch1).astype(np.float32) / 255.0,
        ], axis=-1)
        return rgb_resized, sar_resized

    def __call__(self, rgb_pre_path: str, sar_post_path: str, augment: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        # Load raw HWC arrays
        rgb_hwc = self._load_rgb_raw(rgb_pre_path)
        sar_hwc = self._load_sar_raw(sar_post_path)
        # Apply paired augmentations
        rgb_hwc, sar_hwc = self._apply_augment(rgb_hwc, sar_hwc, augment)
        # Resize
        rgb_hwc, sar_hwc = self._resize_arrays(rgb_hwc, sar_hwc)
        # Normalize and convert to CHW
        rgb_chw = ((rgb_hwc - self.mean_rgb) / self.std_rgb).transpose(2, 0, 1)
        sar_chw = (sar_hwc.transpose(2, 0, 1) - self.mean_sar[:, None, None]) / self.std_sar[:, None, None]
        return {"pixel_values_pre": rgb_chw, "pixel_values_post": sar_chw}


