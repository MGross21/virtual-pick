"""Panels, strips and GIFs of virtual-pick episodes."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .episode import Episode, Mode, Step
from .planner import Pick
from .sim import Frame

ACCENT = (255, 90, 51)
HEADER_BG = (22, 27, 34)
HEADER_FG = (230, 237, 243)
HEADER_DIM = (139, 150, 163)


@cache
def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def header(img: np.ndarray, title: str, note: str = "", height: int = 24) -> np.ndarray:
    w = img.shape[1]
    bar = Image.new("RGB", (w, height), HEADER_BG)
    d = ImageDraw.Draw(bar)
    f = _font(round(height * 0.58))
    d.text((8, height / 2), title, fill=HEADER_FG, font=f, anchor="lm")
    if note:
        d.text((w - 8, height / 2), note, fill=HEADER_DIM, font=f, anchor="rm")
    return np.vstack([np.asarray(bar), img])


def highlight(rgb: np.ndarray, mask: np.ndarray, pick: Pick | None = None, frame: Frame | None = None,
              strength: float = 1.0) -> np.ndarray:
    """Tint the pick mask, outline it, and draw the grasp point with its approach normal."""
    out = rgb.astype(np.float32)
    a = 0.45 * strength
    out[mask] = (1 - a) * out[mask] + a * np.array(ACCENT, np.float32)
    out = np.ascontiguousarray(out, np.uint8)
    if strength <= 0:
        return out
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2, cv2.LINE_AA)
    if pick is not None:
        u, v = pick.pixel
        if frame is not None:
            tip = frame.camera.project(pick.point + 0.06 * pick.normal)
            cv2.arrowedLine(out, (u, v), tuple(int(round(t)) for t in tip), (255, 255, 255), 2, cv2.LINE_AA,
                            tipLength=0.3)
        cv2.circle(out, (u, v), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (u, v), 4, ACCENT, -1, cv2.LINE_AA)
    return out


def depth_vis(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.clip((hi - depth) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    img[depth <= 0] = 0
    return img


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t).astype(np.uint8)


def _before(ep: Episode, step: Step) -> np.ndarray:
    return ep.steps[step.index - 1].settled.rgb if step.index else ep.initial.rgb


def episode_frames(ep: Episode, tile: tuple[int, int] = (400, 300), fade: int = 3, hold: int = 3) -> list[np.ndarray]:
    """GIF frames: [virtual pick | ground truth]. Each pick is highlighted, then lifted out: the left side
    imagines the result, the right side is the simulator executing the same pick."""
    frames: list[np.ndarray] = []
    n = len(ep.steps)

    def emit(left, right, k):
        a = header(_fit(left, tile), "virtual pick", f"pick {k}/{n}")
        b = header(_fit(right, tile), "ground truth")
        frames.append(np.hstack([a, np.full((a.shape[0], 4, 3), 255, np.uint8), b]))

    for step in ep.steps:
        k, src, before = step.index + 1, step.source.rgb, _before(ep, step)
        for i in range(fade):
            t = (i + 1) / fade
            emit(highlight(src, step.mask, step.pick, step.source, t), highlight(before, step.target, strength=t), k)
        lit, lit_truth = highlight(src, step.mask, step.pick, step.source), highlight(before, step.target)
        for _ in range(hold - 1):
            emit(lit, lit_truth, k)
        for i in range(fade):
            t = (i + 1) / fade
            emit(_blend(lit, step.predicted.rgb, t), _blend(lit_truth, step.revealed.rgb, t), k)
        for f in step.settle_rgb[::4][:6]:
            emit(step.predicted.rgb, f, k)
        for _ in range(hold):
            emit(step.predicted.rgb, step.settled.rgb, k)
    return frames


def strip(ep: Episode, tile: tuple[int, int] = (256, 192)) -> np.ndarray:
    """Static grid: one column per pick; rows = virtual pick result, ground truth after the same pick."""
    rows = {"virtual pick": [s.predicted.rgb for s in ep.steps],
            "ground truth": [s.revealed.rgb if ep.mode is Mode.CLOSED else s.settled.rgb for s in ep.steps]}
    out = []
    for r, (name, imgs) in enumerate(rows.items()):
        cells = [header(_fit(x, tile), f"pick {i + 1}" if r == 0 else "") for i, x in enumerate(imgs)]
        out.append(np.hstack([_side_label(name, tile[1] + 24), *cells]))
    return np.vstack(out)


def _side_label(text: str, height: int, width: int = 30) -> np.ndarray:
    img = Image.new("RGB", (height, width), HEADER_BG)
    ImageDraw.Draw(img).text((height / 2, width / 2), text, fill=HEADER_FG, font=_font(15), anchor="mm")
    return np.asarray(img.rotate(90, expand=True))


def save_gif(frames: list[np.ndarray], path: Path, fps: int = 12, width: int | None = None) -> None:
    """GIF with one shared palette over the clip (no flicker)."""
    if width:
        frames = [_fit(f, (width, round(f.shape[0] * width / f.shape[1]))) for f in frames]
    ims = [Image.fromarray(f) for f in frames]
    picks = ims[:: max(1, len(ims) // 16)]
    sheet = Image.new("RGB", (ims[0].width, ims[0].height * len(picks)))
    for i, im in enumerate(picks):
        sheet.paste(im, (0, i * im.height))
    palette = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in ims]
    q[0].save(path, save_all=True, append_images=q[1:], duration=round(1000 / fps), loop=0, optimize=True)


def save_episode(ep: Episode, out_dir: Path, gif: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def png(name, img):
        cv2.imwrite(str(out_dir / name), np.ascontiguousarray(img[..., ::-1]))

    png("initial.png", ep.initial.rgb)
    for s in ep.steps:
        k = s.index + 1
        lo, hi = float(np.percentile(s.revealed.depth[s.revealed.depth > 0], 1)), float(s.revealed.depth.max())
        png(f"pick{k}_target.png", highlight(s.source.rgb, s.mask, s.pick, s.source))
        png(f"pick{k}_virtual.png", s.predicted.rgb)
        png(f"pick{k}_truth.png", s.revealed.rgb)
        png(f"pick{k}_truth_settled.png", s.settled.rgb)
        png(f"pick{k}_depth.png", np.hstack([depth_vis(d, lo, hi) for d in (s.predicted.depth, s.revealed.depth)]))
    png("strip.png", strip(ep))
    if gif:
        save_gif(episode_frames(ep), out_dir / "episode.gif")
