"""Heatmaps ("internals") of sample images: crop, find peaks, save.

Maps are (C, H, W) arrays on the network's output grid, already passed
through a sigmoid (values in [0, 1]). The network input is usually padded, so
crop_to_image keeps only the cells that cover the image itself.
peaks_3x3 applies CenterNet's rule: a cell is kept if it is at least as high
as its 8 neighbours (the 3x3 max-pool in the decoder), and here also above a
minimum score so the files stay small.
"""
import json
import math
import os

import cv2
import numpy as np


def crop_to_image(maps, x0, y0, width, height, stride):
    """Cells covering the image. (x0, y0) is the image's top-left corner inside
    the network input and width, height its size there, all in input pixels."""
    c0 = int(math.floor(x0 / stride))
    r0 = int(math.floor(y0 / stride))
    c1 = int(math.ceil((x0 + width) / stride))
    r1 = int(math.ceil((y0 + height) / stride))
    return maps[:, r0:r1, c0:c1]


def peaks_3x3(maps, min_score):
    """(N, 4) float32 array of channel, row, col, score."""
    maps = np.asarray(maps, dtype=np.float32)
    c, h, w = maps.shape
    padded = np.full((c, h + 2, w + 2), -np.inf, dtype=np.float32)
    padded[:, 1:-1, 1:-1] = maps
    neighbours = np.max(np.stack([padded[:, dy:dy + h, dx:dx + w]
                                  for dy in range(3) for dx in range(3)]), axis=0)
    ch, rr, cc = np.nonzero((maps >= neighbours) & (maps >= min_score))
    if len(ch) == 0:
        return np.zeros((0, 4), np.float32)
    return np.stack([ch, rr, cc, maps[ch, rr, cc]], axis=1).astype(np.float32)


def save_internals(out_dir, image_id, maps, peaks, meta):
    """Write <image_id>.npz (each map as float16, each peak array as
    <name>_peaks, meta as JSON) and <image_id>_<name>.png (max over channels,
    one pixel per cell, inferno colour map)."""
    os.makedirs(out_dir, exist_ok=True)
    arrays = {"meta": np.array(json.dumps(meta))}
    for name, m in maps.items():
        arrays[name] = np.asarray(m, dtype=np.float16)
        arrays[f"{name}_peaks"] = np.asarray(peaks[name], dtype=np.float32)
        top = np.clip(np.asarray(m, dtype=np.float32).max(axis=0), 0, 1)
        png = cv2.applyColorMap((top * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(os.path.join(out_dir, f"{image_id}_{name}.png"), png)
    np.savez_compressed(os.path.join(out_dir, f"{image_id}.npz"), **arrays)
