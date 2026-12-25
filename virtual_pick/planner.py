"""Heuristic suction-pick planner on a single depth image."""

from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from .camera import Camera
from .scenes import Workspace


@dataclass(frozen=True)
class PickWeights:
    height: float = 1.0
    centrality: float = 0.3
    exposure: float = 0.6
    flatness: float = 0.3
    area: float = 0.2


@dataclass(frozen=True)
class PlannerConfig:
    weights: PickWeights = PickWeights()
    depth_jump: float = 0.006  # m between neighboring pixels, plus 1% of range
    crease_deg: float = 35.0
    groove_px: int = 7  # seams narrower than this many pixels...
    groove_depth: float = 0.005  # ...and deeper than this (m) split surfaces
    min_area_px: int = 100
    min_height: float = 0.005  # m above the workspace floor
    cup_radius: float = 0.02  # m; area feature saturates at 4x the cup footprint
    wall_margin: float = 0.01  # m kept clear of the workspace boundary
    top_band: float = 0.05  # m; only surfaces this close to the highest one are picked


@dataclass
class Surface:
    mask: np.ndarray
    features: dict[str, float]
    score: float = 0.0


@dataclass
class Pick:
    surface: np.ndarray  # (H, W) bool, the graspable surface patch the score was computed on
    pixel: tuple[int, int]  # (u, v)
    point: np.ndarray  # (3,) world
    normal: np.ndarray  # (3,) world, unit, pointing out of the surface
    score: float
    features: dict[str, float]
    ranked: list[Surface] = field(default_factory=list, repr=False)

    def summary(self) -> dict:
        return {"pixel": list(self.pixel), "point": self.point.round(4).tolist(),
                "normal": self.normal.round(3).tolist(), "score": round(self.score, 3),
                "features": {k: round(v, 3) for k, v in self.features.items()}}


def _fill_small_holes(depth: np.ndarray) -> np.ndarray:
    """Median-smooth valid depth and close dropouts up to a few pixels wide."""
    valid = depth > 0
    filled = cv2.medianBlur(depth.astype(np.float32), 5)
    filled = np.where(valid, filled, 0)
    near = cv2.dilate(filled, np.ones((5, 5), np.uint8))
    return np.where(filled > 0, filled, np.where(cv2.erode(near, np.ones((5, 5), np.uint8)) > 0, near, 0))


def _masked_blur(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Gaussian blur of a point map that ignores invalid pixels (normalized convolution)."""
    w = cv2.GaussianBlur(valid.astype(np.float32), (5, 5), 0)
    p = cv2.GaussianBlur(np.where(valid[..., None], points, 0).astype(np.float32), (5, 5), 0)
    return p / np.maximum(w, 1e-6)[..., None]


def surface_normals(points: np.ndarray) -> np.ndarray:
    """(H, W, 3) world points -> unit normals oriented toward +z (up)."""
    dx = np.zeros_like(points)
    dy = np.zeros_like(points)
    dx[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dy[1:-1] = points[2:] - points[:-2]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return np.where(n[..., 2:3] < 0, -n, n)


def segment_surfaces(depth: np.ndarray, normals: np.ndarray | None, valid: np.ndarray,
                     cfg: PlannerConfig) -> np.ndarray:
    """Surface patches split at depth steps, narrow grooves (seams) and, given normals, creases.

    Returns int32 labels, 0 = none."""
    thr = cfg.depth_jump + 0.01 * depth
    edge = np.zeros(depth.shape, bool)
    jx = np.abs(np.diff(depth, axis=1)) > thr[:, 1:]
    jy = np.abs(np.diff(depth, axis=0)) > thr[1:]
    if normals is not None:
        cos = np.cos(np.deg2rad(cfg.crease_deg))
        jx |= np.sum(normals[:, 1:] * normals[:, :-1], -1) < cos
        jy |= np.sum(normals[1:] * normals[:-1], -1) < cos
    edge[:, 1:] |= jx
    edge[:, :-1] |= jx
    edge[1:] |= jy
    edge[:-1] |= jy
    k = np.ones((cfg.groove_px, cfg.groove_px), np.uint8)
    edge |= depth - cv2.morphologyEx(depth, cv2.MORPH_OPEN, k) > cfg.groove_depth
    e = edge.astype(np.uint8)
    for line in (np.ones((1, 9), np.uint8), np.ones((9, 1), np.uint8)):
        e |= cv2.morphologyEx(e, cv2.MORPH_CLOSE, line)
    edge = e.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((valid & ~edge).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < cfg.min_area_px)
    labels[np.isin(labels, small)] = 0
    return labels


def _features(mask, heights, points, normals, camera: Camera, ws: Workspace, cfg: PlannerConfig) -> dict[str, float]:
    h = heights[mask]
    top = float(np.percentile(h, 90))
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~mask
    ring_h = heights[ring]
    ring_h = ring_h[np.isfinite(ring_h)]
    occluded = float(np.mean(ring_h > np.median(h) + 0.01)) if ring_h.size else 0.0
    centroid = np.nanmean(points[mask], axis=0)
    half_diag = np.hypot(ws.xmax - ws.xmin, ws.ymax - ws.ymin) / 2
    z = np.nanmedian(points[mask] @ camera.rotation[:, 2] - camera.position @ camera.rotation[:, 2])
    area_m2 = mask.sum() * (z / camera.fx) * (z / camera.fy)
    return {
        "height": top,
        "centrality": float(1 - np.hypot(*(centroid[:2] - ws.center[:2])) / half_diag),
        "exposure": 1.0 - occluded,
        "flatness": float(np.clip(np.mean(normals[mask][:, 2]), 0, 1)),
        "area": float(min(1.0, area_m2 / (4 * np.pi * cfg.cup_radius**2))),
    }


def _grasp_point(mask, points, normals) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    v, u = np.unravel_index(int(np.argmax(dist)), dist.shape)
    r = max(2, int(dist[v, u] * 0.5))
    patch = (slice(max(0, v - r), v + r + 1), slice(max(0, u - r), u + r + 1))
    sel = mask[patch]
    n = np.nanmean(normals[patch][sel], axis=0)
    p = np.nanmedian(points[patch][sel], axis=0)
    return (int(u), int(v)), p, n / np.linalg.norm(n)


def plan(depth: np.ndarray, camera: Camera, workspace: Workspace, cfg: PlannerConfig = PlannerConfig()) -> Pick | None:
    """Rank exposed surface patches in the workspace and return the best suction pick, or None if empty."""
    d = _fill_small_holes(depth)
    points = camera.backproject(d)
    heights = points[..., 2] - workspace.floor
    m = cfg.wall_margin
    inside = ((points[..., 0] > workspace.xmin + m) & (points[..., 0] < workspace.xmax - m)
              & (points[..., 1] > workspace.ymin + m) & (points[..., 1] < workspace.ymax - m))
    valid = (depth > 0) & (d > 0) & inside & (heights > cfg.min_height)
    normals = surface_normals(_masked_blur(points, d > 0))
    labels = segment_surfaces(d, normals, valid, cfg)
    if not labels.any():  # only small parts left: allow patches for a small cup
        labels = segment_surfaces(d, normals, valid, replace(cfg, min_area_px=cfg.min_area_px // 5))

    surfaces = []
    for k in np.unique(labels[labels > 0]):
        mask = labels == k
        surfaces.append(Surface(mask, _features(mask, heights, points, normals, camera, workspace, cfg)))
    if not surfaces:
        return None

    top = max(s.features["height"] for s in surfaces)
    w = asdict(cfg.weights)
    for s in surfaces:
        f = dict(s.features, height=s.features["height"] / top)
        s.score = sum(w[k] * f[k] for k in w) / sum(w.values())
    surfaces.sort(key=lambda s: (s.features["height"] >= top - cfg.top_band, s.score), reverse=True)
    best = surfaces[0]
    pixel, point, normal = _grasp_point(best.mask, points, normals)
    return Pick(best.mask, pixel, point, normal, best.score, best.features, surfaces)


def object_mask_from_depth(depth: np.ndarray, camera: Camera, workspace: Workspace, seed: tuple[int, int],
                           cfg: PlannerConfig = PlannerConfig()) -> np.ndarray:
    """Model-free fallback segmentation: the depth-continuous region (creases allowed) containing `seed`."""
    d = _fill_small_holes(depth)
    heights = camera.backproject(d)[..., 2] - workspace.floor
    labels = segment_surfaces(d, None, (d > 0) & (heights > cfg.min_height), cfg)
    u, v = seed
    return labels == labels[v, u] if labels[v, u] else np.zeros(depth.shape, bool)
