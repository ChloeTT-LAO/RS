from __future__ import annotations

import random
from typing import Tuple

import numpy as np
from PIL import Image


def normalize_img(img: np.ndarray, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)) -> np.ndarray:
    """Normalize HWC RGB image by subtracting mean and dividing by std (Imagenet-style)."""
    img = img.astype(np.float32)
    out = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        out[..., c] = (img[..., c] - float(mean[c])) / float(std[c])
    return out


def random_fliplr(pre_img: np.ndarray, post_img: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if random.random() > 0.5:
        label = np.fliplr(label)
        pre_img = np.fliplr(pre_img)
        post_img = np.fliplr(post_img)
    return pre_img, post_img, label


def random_flipud(pre_img: np.ndarray, post_img: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if random.random() > 0.5:
        label = np.flipud(label)
        pre_img = np.flipud(pre_img)
        post_img = np.flipud(post_img)
    return pre_img, post_img, label


def random_rot90(pre_img: np.ndarray, post_img: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = random.randrange(3) + 1
    pre_img = np.rot90(pre_img, k).copy()
    post_img = np.rot90(post_img, k).copy()
    label = np.rot90(label, k).copy()
    return pre_img, post_img, label


def random_crop(
    pre_img: np.ndarray,
    post_img: np.ndarray,
    label: np.ndarray,
    crop_size: int,
    mean_rgb=(0.0, 0.0, 0.0),
    ignore_index: int = 255,
    attempts: int = 10,
    max_cat_ratio: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = label.shape[:2]
    H = max(crop_size, h)
    W = max(crop_size, w)

    pad_pre = np.zeros((H, W, 3), dtype=np.float32)
    pad_post = np.zeros((H, W, 3), dtype=np.float32)
    pad_lbl = np.ones((H, W), dtype=np.float32) * float(ignore_index)

    pad_pre[:, :, 0] = mean_rgb[0]
    pad_pre[:, :, 1] = mean_rgb[1]
    pad_pre[:, :, 2] = mean_rgb[2]

    pad_post[:, :, 0] = mean_rgb[0]
    pad_post[:, :, 1] = mean_rgb[1]
    pad_post[:, :, 2] = mean_rgb[2]

    H_pad = int(np.random.randint(H - h + 1))
    W_pad = int(np.random.randint(W - w + 1))

    pad_pre[H_pad:H_pad + h, W_pad:W_pad + w, :] = pre_img
    pad_post[H_pad:H_pad + h, W_pad:W_pad + w, :] = post_img
    pad_lbl[H_pad:H_pad + h, W_pad:W_pad + w] = label

    def choose_box() -> Tuple[int, int, int, int]:
        for _ in range(attempts):
            hs = random.randrange(0, H - crop_size + 1, 1)
            ws = random.randrange(0, W - crop_size + 1, 1)
            he, we = hs + crop_size, ws + crop_size
            temp = pad_lbl[hs:he, ws:we]
            index, cnt = np.unique(temp, return_counts=True)
            cnt = cnt[index != ignore_index]
            if len(cnt) > 1 and (np.max(cnt) / np.sum(cnt) < max_cat_ratio):
                return hs, he, ws, we
        # fallback
        hs = (H - crop_size) // 2
        ws = (W - crop_size) // 2
        return hs, hs + crop_size, ws, ws + crop_size

    hs, he, ws, we = choose_box()
    pre_img = pad_pre[hs:he, ws:we, :]
    post_img = pad_post[hs:he, ws:we, :]
    label = pad_lbl[hs:he, ws:we]
    return pre_img, post_img, label


