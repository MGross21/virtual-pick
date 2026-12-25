"""Masked image and depth metrics between a predicted and a simulated post-pick frame."""

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    mse = np.mean((a[mask].astype(np.float64) - b[mask].astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / max(mse, 1e-10)))


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray, inset: int = 5) -> float:
    """Mean SSIM (Wang et al. 2004, Gaussian window sigma 1.5) of grayscale images over `mask` eroded by `inset` px,
    so windows straddling the mask edge do not count unchanged context."""
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * inset + 1,) * 2, np.uint8)).astype(bool)
    return float(s[inner if inner.any() else mask].mean())


def depth_mae_mm(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute depth error over `mask`; callers pick the pixel set, so methods are compared on the same one."""
    return float(np.abs(pred[mask] - truth[mask]).mean() * 1000) if mask.any() else float("nan")


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def compare(pred_rgb, pred_depth, true_rgb, true_depth, region) -> dict[str, float]:
    return {"psnr": psnr(pred_rgb, true_rgb, region), "ssim": ssim(pred_rgb, true_rgb, region),
            "depth_mae_mm": depth_mae_mm(pred_depth, true_depth, region & (pred_depth > 0) & (true_depth > 0))}
