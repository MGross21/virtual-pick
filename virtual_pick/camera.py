"""Pinhole camera model, RGB-D sensor noise and back-projection."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics plus camera-to-world pose. Camera frame: x right, y down, z forward (OpenCV)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rotation: np.ndarray  # (3, 3) camera-to-world
    position: np.ndarray  # (3,) world

    @classmethod
    def from_fovy(cls, fovy_deg: float, width: int, height: int, rotation, position) -> "Camera":
        f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height, np.asarray(rotation), np.asarray(position))

    def backproject(self, depth: np.ndarray) -> np.ndarray:
        """(H, W) depth in meters -> (H, W, 3) world points; invalid (0) depth gives NaN."""
        v, u = np.indices(depth.shape, dtype=np.float32)
        z = np.where(depth > 0, depth, np.nan).astype(np.float32)
        pts = np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], axis=-1)
        return pts @ self.rotation.T.astype(np.float32) + self.position.astype(np.float32)

    def project(self, world: np.ndarray) -> np.ndarray:
        """(..., 3) world points -> (..., 2) pixel (u, v)."""
        c = (np.asarray(world) - self.position) @ self.rotation
        return np.stack([self.fx * c[..., 0] / c[..., 2] + self.cx, self.fy * c[..., 1] / c[..., 2] + self.cy], -1)


@dataclass(frozen=True)
class DepthNoise:
    """Industrial structured-light depth noise: axial sigma = a + b*z^2, dropouts on depth edges, random speckle."""

    sigma_a: float = 0.0003
    sigma_b: float = 0.0004
    edge_dropout: float = 0.5
    speckle: float = 0.002

    def apply(self, depth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        z = depth.astype(np.float32)
        noisy = z + rng.normal(size=z.shape).astype(np.float32) * (self.sigma_a + self.sigma_b * z**2)
        gx, gy = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3)
        edges = np.hypot(gx, gy) > 0.04 * np.maximum(z, 1e-3)
        edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        drop = (edges & (rng.random(z.shape) < self.edge_dropout)) | (rng.random(z.shape) < self.speckle)
        noisy[drop | (z <= 0)] = 0.0
        return noisy
