"""Depth Anything V2 Small (Yang et al. 2024): relative monocular depth."""

import cv2
import numpy as np

from .runtime import IMAGENET_MEAN, IMAGENET_STD, session


class DepthAnything:
    def __init__(self, short_side: int = 518):
        self.sess = session("onnx-community/depth-anything-v2-small", "onnx/model.onnx")
        self.short_side = short_side

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W) relative inverse depth (larger = closer, arbitrary affine scale)."""
        h, w = rgb.shape[:2]
        s = self.short_side / min(h, w)
        size = (max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14))
        x = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        out = self.sess.run(None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
