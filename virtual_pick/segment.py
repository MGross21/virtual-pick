"""Target segmentation: from the planner's surface patch to the full visible silhouette of the picked object."""

from typing import Protocol

import cv2
import numpy as np

from .planner import Pick, PlannerConfig, object_mask_from_depth
from .scenes import Workspace
from .sim import Frame


class Segmenter(Protocol):
    name: str

    def __call__(self, frame: Frame, pick: Pick, workspace: Workspace) -> np.ndarray: ...


def keep_component(mask: np.ndarray, pixel: tuple[int, int]) -> np.ndarray:
    """The connected component of `mask` containing `pixel`, holes filled; empty if `pixel` is not in `mask`."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    u, v = pixel
    if labels[v, u] == 0:
        return np.zeros_like(mask, dtype=bool)
    comp = (labels == labels[v, u]).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(comp), contours, -1, 1, cv2.FILLED).astype(bool)


class DepthSegmenter:
    """Model-free: the depth-continuous region around the grasp point."""

    name = "depth"

    def __init__(self, cfg: PlannerConfig = PlannerConfig()):
        self.cfg = cfg

    def __call__(self, frame: Frame, pick: Pick, workspace: Workspace) -> np.ndarray:
        mask = object_mask_from_depth(frame.depth, frame.camera, workspace, pick.pixel, self.cfg) | pick.surface
        return keep_component(mask, pick.pixel)


def best_proposal(masks: np.ndarray, patch: np.ndarray, pixel: tuple[int, int], min_iou: float = 0.1) -> int | None:
    """Index of the proposal (its component at `pixel`) that best matches the planner patch; None below `min_iou`."""
    ious = []
    for m in masks:
        m = keep_component(m, pixel)
        union = (m | patch).sum()
        ious.append((m & patch).sum() / union if union else 0.0)
    best = int(np.argmax(ious))
    return best if ious[best] >= min_iou else None


class SamSegmenter:
    """SAM 2.1 prompted with the grasp point; the proposal closest to the planner patch wins, depth as fallback."""

    name = "sam2"

    def __init__(self, cfg: PlannerConfig = PlannerConfig()):
        from .models.sam2 import Sam2

        self.sam = Sam2()
        self.fallback = DepthSegmenter(cfg)
        self.last_fallback = False  # True when no SAM proposal qualified and depth segmentation was used

    def __call__(self, frame: Frame, pick: Pick, workspace: Workspace) -> np.ndarray:
        self.sam.set_image(frame.rgb)
        masks, _ = self.sam.predict([pick.pixel], [1])
        best = best_proposal(masks, pick.surface, pick.pixel)
        self.last_fallback = best is None
        if best is None:
            return self.fallback(frame, pick, workspace)
        return keep_component(masks[best], pick.pixel)


class OracleSegmenter:
    """Simulator ground truth instance mask: upper bound for ablations."""

    name = "oracle"

    def __init__(self, cfg: PlannerConfig | None = None):
        del cfg  # labels come from the simulator

    def __call__(self, frame: Frame, pick: Pick, workspace: Workspace) -> np.ndarray:
        if frame.instance is None:
            raise ValueError("oracle segmentation needs simulator instance labels (closed mode only)")
        u, v = pick.pixel
        part = frame.instance[v, u]
        if part < 0:
            ids, counts = np.unique(frame.instance[pick.surface & (frame.instance >= 0)], return_counts=True)
            if not ids.size:
                return np.zeros_like(pick.surface)
            part = ids[np.argmax(counts)]
        return frame.instance == part


SEGMENTERS = {"sam2": SamSegmenter, "depth": DepthSegmenter, "oracle": OracleSegmenter}
