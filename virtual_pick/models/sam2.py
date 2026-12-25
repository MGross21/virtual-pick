"""SAM 2.1 Hiera (Ravi et al. 2024) promptable segmentation, image mode."""

import cv2
import numpy as np

from .runtime import IMAGENET_MEAN, IMAGENET_STD, session


class Sam2:
    size = 1024

    def __init__(self, variant: str = "base-plus"):
        """`variant`: tiny, small, base-plus or large."""
        repo = f"onnx-community/sam2.1-hiera-{variant}-ONNX"
        self.encoder = session(repo, "onnx/vision_encoder.onnx", external_data=True)
        self.decoder = session(repo, "onnx/prompt_encoder_mask_decoder.onnx", external_data=True)
        self._embeddings: dict[str, np.ndarray] | None = None
        self._shape = (0, 0)

    def set_image(self, rgb: np.ndarray) -> None:
        x = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        out = self.encoder.run(None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)})
        self._embeddings = {f"image_embeddings.{i}": e for i, e in enumerate(out)}
        self._shape = rgb.shape[:2]

    def predict(self, points, labels, box=None) -> tuple[np.ndarray, np.ndarray]:
        """Pixel (u, v) points with labels 1 = object / 0 = background, optional (x0, y0, x1, y1) box.

        Returns 3 candidate masks (3, H, W) bool, small-to-large granularity, and their predicted IoUs (3,).
        """
        if self._embeddings is None:
            raise RuntimeError("call set_image first")
        h, w = self._shape
        scale = np.array([self.size / w, self.size / h], np.float32)
        pts = (np.asarray(points, np.float32).reshape(-1, 2) * scale)[None, None]
        lbl = np.asarray(labels, np.int64).reshape(1, 1, -1)
        boxes = (np.zeros((1, 0, 4), np.float32) if box is None
                 else (np.asarray(box, np.float32).reshape(2, 2) * scale).reshape(1, 1, 4))
        iou, logits, _ = self.decoder.run(None, {"input_points": pts, "input_labels": lbl, "input_boxes": boxes,
                                                 **self._embeddings})
        masks = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0 for m in logits[0, 0]])
        return masks, iou[0, 0]
