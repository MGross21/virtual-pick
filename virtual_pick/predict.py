"""Virtual pick: imagine the RGB-D frame after the masked object is lifted out."""

from dataclasses import dataclass

import cv2
import numpy as np

from .models.inpaint import Inpainter


@dataclass
class Prediction:
    rgb: np.ndarray
    depth: np.ndarray
    hole: np.ndarray  # region that was synthesized: object mask plus its halo


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def align_inverse_depth(rel: np.ndarray, depth: np.ndarray, fit: np.ndarray, trim: float = 0.2) -> np.ndarray:
    """Least-squares affine map of relative inverse depth onto metric 1/depth over `fit`; returns metric depth."""
    x, y = rel[fit], 1.0 / depth[fit]
    keep = np.ones(x.size, bool)
    for _ in range(3):
        a, b = np.polyfit(x[keep], y[keep], 1)
        r = np.abs(a * x + b - y)
        keep = r <= np.quantile(r, 1 - trim)
    return 1.0 / np.maximum(a * rel + b, 1e-6)


def telea_depth(depth: np.ndarray, hole: np.ndarray) -> np.ndarray:
    mm = np.round(depth * 1000).clip(0, 65535).astype(np.uint16)
    return cv2.inpaint(mm, (hole | (depth <= 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA) / 1000.0


class VirtualPicker:
    """Inpaints the RGB hole, then fills depth: monocular depth on the inpainted image aligned to the
    surrounding sensor depth, or classical depth inpainting when no depth model is given."""

    def __init__(self, inpainter: Inpainter, depth_model=None, halo_px: int = 9, ring_px: int = 40):
        self.inpaint, self.depth_model = inpainter, depth_model
        self.halo, self.ring = halo_px, ring_px

    def grow(self, mask: np.ndarray, depth: np.ndarray | None = None) -> np.ndarray:
        """Mask plus a halo for edges and contact shadows, kept off neighbours standing nearer than the object."""
        halo = cv2.dilate(mask.astype(np.uint8), _disk(self.halo)).astype(bool) & ~mask
        if depth is not None and (mask & (depth > 0)).any():
            halo &= (depth <= 0) | (depth >= np.median(depth[mask & (depth > 0)]))
        return mask | halo

    def fill_depth(self, rgb: np.ndarray, depth: np.ndarray, hole: np.ndarray) -> np.ndarray:
        valid = depth > 0
        ring = cv2.dilate(hole.astype(np.uint8), _disk(self.ring)).astype(bool) & ~hole & valid
        fit = ring if ring.sum() > 200 else valid & ~hole
        if self.depth_model is None or fit.sum() < 50:
            filled = telea_depth(depth, hole)
        else:
            filled = align_inverse_depth(self.depth_model(rgb), depth, fit)
        filled = np.clip(filled, depth[fit].min(), depth[fit].max() * 1.2) if fit.any() else filled
        out = depth.copy()
        # whatever the object hid lies behind it
        out[hole] = np.where(valid[hole], np.maximum(filled[hole], depth[hole]), filled[hole])
        return out.astype(np.float32)

    def __call__(self, rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> Prediction:
        hole = self.grow(mask, depth)
        new_rgb = self.inpaint(rgb, hole)
        return Prediction(new_rgb, self.fill_depth(new_rgb, depth, hole), hole)
