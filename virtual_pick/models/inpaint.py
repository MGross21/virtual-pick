"""Object-removal inpainting backends with one interface: (rgb uint8 HxWx3, hole bool HxW) -> rgb."""

from typing import Protocol

import cv2
import numpy as np

from .runtime import session


class Inpainter(Protocol):
    name: str

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray: ...


def square_window(hole: np.ndarray, context: float, min_side: int) -> tuple[slice, slice]:
    """Square crop around the hole, `context` times its larger side, shifted to stay inside the image."""
    h, w = hole.shape
    ys, xs = np.nonzero(hole)
    side = int(min(max((np.ptp(xs) + 1) * context, (np.ptp(ys) + 1) * context, min_side), h, w))
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def _composite(rgb, pred, hole, feather: int = 3) -> np.ndarray:
    alpha = cv2.GaussianBlur(cv2.dilate(hole.astype(np.float32), np.ones((feather, feather))), (0, 0), feather / 2)
    alpha = np.maximum(alpha, hole)[..., None]
    return (alpha * pred + (1 - alpha) * rgb).round().astype(np.uint8)


class LaMa:
    """Big-LaMa (Suvorov et al. 2022), fixed 512x512 ONNX export run on a context crop around the hole."""

    name = "lama"
    size = 512

    def __init__(self, context: float = 2.5, min_side: int = 256):
        self.sess = session("Carve/LaMa-ONNX", "lama_fp32.onnx")
        self.context, self.min_side = context, min_side

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not hole.any():
            return rgb.copy()
        ys, xs = square_window(hole, self.context, self.min_side)
        if hole[ys, xs].sum() < hole.sum():  # hole wider than any square window: run on the whole frame
            ys, xs = slice(0, rgb.shape[0]), slice(0, rgb.shape[1])
        crop, crop_hole = rgb[ys, xs], hole[ys, xs]
        h, w = crop.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > self.size else cv2.INTER_CUBIC
        img = cv2.resize(crop, (self.size, self.size), interpolation=interp).astype(np.float32) / 255
        m = cv2.resize(crop_hole.astype(np.uint8), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        out = self.sess.run(None, {"image": img.transpose(2, 0, 1)[None],
                                   "mask": m.astype(np.float32)[None, None]})[0][0]
        out = cv2.resize(out.transpose(1, 2, 0).clip(0, 255), (w, h), interpolation=cv2.INTER_CUBIC)
        result = rgb.copy()
        result[ys, xs] = _composite(crop, out, crop_hole)
        return result


class MiGan:
    """MI-GAN (Sargsyan et al. 2023): ~7x smaller and faster than LaMa, softer fills. Handles any size itself."""

    name = "migan"

    def __init__(self):
        self.sess = session("andraniksargsyan/migan", "migan_pipeline_v2.onnx")

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not hole.any():
            return rgb.copy()
        keep = np.where(hole, 0, 255).astype(np.uint8)
        out = self.sess.run(None, {"image": rgb.transpose(2, 0, 1)[None], "mask": keep[None, None]})[0][0]
        return _composite(rgb, np.ascontiguousarray(out.transpose(1, 2, 0), np.float32), hole)


class Telea:
    """Classical fast-marching inpainting (Telea 2004): the no-learning baseline."""

    name = "telea"

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        return cv2.inpaint(rgb, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)


def _objectclear():
    from .objectclear import ObjectClear

    return ObjectClear()


INPAINTERS = {"lama": LaMa, "migan": MiGan, "telea": Telea, "objectclear": _objectclear}
