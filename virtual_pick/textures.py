"""Procedural textures (uint8 HxWx3) for warehouse and workshop materials."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np

Rng = np.random.Generator
ASSETS = Path(__file__).parent / "assets"


@cache
def _photo_luma(name: str) -> np.ndarray:
    """Luminance of a bundled photo texture, normalized to mean 1."""
    gray = cv2.imread(str(ASSETS / name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return gray / gray.mean()


def _noise(rng: Rng, size: int, scale: float) -> np.ndarray:
    """Smooth value noise in [-1, 1] with features about `scale` pixels wide."""
    n = max(2, round(size / scale))
    coarse = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC).clip(-1, 1)


def _fbm(rng: Rng, size: int, scale: float, octaves: int = 4) -> np.ndarray:
    """Fractal value noise, roughly in [-1, 1]."""
    out = np.zeros((size, size), np.float32)
    amp = 1.0
    for _ in range(octaves):
        out += amp * _noise(rng, size, max(scale, 2))
        scale, amp = scale / 2, amp / 2
    return out / 1.875


def _streaks(rng: Rng, size: int, length: float, axis: int = 1) -> np.ndarray:
    """Unit-variance noise smeared `length` pixels along `axis` (1 = horizontal)."""
    k = max(3, int(length) | 1)
    kernel = (1, k) if axis == 1 else (k, 1)
    s = cv2.blur(rng.normal(0, 1, (size, size)).astype(np.float32), kernel)
    return s / (s.std() + 1e-6)


def _shade(base, field) -> np.ndarray:
    base = np.asarray(base, np.float32)
    return (base[None, None] * (1 + field[..., None])).clip(0, 255).astype(np.uint8)


def _mix(img: np.ndarray, color, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha, 0, 1)[..., None]
    return (img * (1 - a) + np.asarray(color, np.float32) * a).clip(0, 255).astype(np.uint8)


def _scratches(img: np.ndarray, rng: Rng, n: int, gain: float, length=(0.05, 0.3), angle=None) -> np.ndarray:
    """Thin straight scratches that brighten (`gain` > 0) or darken the image."""
    size = img.shape[0]
    layer = np.zeros(img.shape[:2], np.float32)
    for _ in range(n):
        p = rng.uniform(0, size, 2)
        a = rng.uniform(0, np.pi) if angle is None else angle + rng.normal(0, 0.15)
        d = rng.uniform(*length) * size * np.array([np.cos(a), np.sin(a)])
        cv2.line(layer, tuple(int(v) for v in p), tuple(int(v) for v in p + d), rng.uniform(0.3, 1.0), 1, cv2.LINE_AA)
    return (img * (1 + gain * layer[..., None])).clip(0, 255).astype(np.uint8)


def _speckle(rng: Rng, size: int, density: float, radius: float = 1.0) -> np.ndarray:
    """Sparse blurred dots in [0, 1]."""
    dots = (rng.random((size, size)) < density).astype(np.float32)
    if radius > 1:
        dots = cv2.GaussianBlur(dots, (0, 0), radius)
        dots /= dots.max() + 1e-6
    return dots


def _bevel(img: np.ndarray, width: int = 6, strength: float = 0.25) -> np.ndarray:
    """Darken toward texture borders, a cheap ambient-occlusion cue on box faces."""
    size = img.shape[0]
    r = np.minimum(np.arange(size), np.arange(size)[::-1]).astype(np.float32)
    edge = np.clip(1 - np.minimum(r[:, None], r[None, :]) / width, 0, 1)
    return (img * (1 - strength * edge[..., None])).clip(0, 255).astype(np.uint8)


def _barcode(img: np.ndarray, rng: Rng, x: int, y: int, w: int, h: int) -> None:
    k = x
    while k < x + w:
        bw = int(rng.integers(1, 4))
        if rng.random() < 0.55:
            img[y : y + h, k : min(k + bw, x + w)] = 25
        k += bw


def _label(img: np.ndarray, rng: Rng, x: int, y: int, w: int, h: int, paper=(238, 236, 228)) -> None:
    """Shipping label: paper, text lines, barcode."""
    img[y : y + h, x : x + w] = _shade(paper, 0.03 * _noise(rng, max(w, h), 8)[:h, :w])
    for k in range(3):
        ly = y + int(h * (0.1 + 0.12 * k))
        img[ly : ly + max(1, h // 18), x + int(w * 0.08) : x + int(w * rng.uniform(0.4, 0.9))] = 60
    _barcode(img, rng, x + int(w * 0.08), y + int(h * 0.5), int(w * 0.84), int(h * 0.38))


def cardboard(rng: Rng, size: int = 256, tape: bool = True, label: bool = True, tone: float = 1.0,
              printed: bool = False) -> np.ndarray:
    base = np.array([178, 138, 94]) * rng.uniform(0.85, 1.08) * tone
    fibers = _streaks(rng, size, size / 6, axis=0)
    field = 0.08 * _fbm(rng, size, size / 2) + 0.01 * fibers
    stains = np.clip(_fbm(rng, size, size / 4) - 0.45, 0, 1) * 0.6
    img = _shade(base, field - stains)
    if printed:
        color = [(30, 60, 140), (150, 30, 30), (20, 90, 50), (40, 40, 40)][rng.integers(4)]
        y0 = int(size * rng.uniform(0.08, 0.2))
        img[y0 : y0 + size // 14] = (0.3 * img[y0 : y0 + size // 14] + 0.7 * np.array(color)).astype(np.uint8)
        cv2.putText(img, ["FRAGILE", "THIS SIDE UP", "KEEP DRY", "HANDLE WITH CARE"][rng.integers(4)],
                    (int(size * 0.08), int(size * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, size / 520, color, 2, cv2.LINE_AA)
    if tape:
        w = int(size * rng.uniform(0.14, 0.2))
        x0 = size // 2 - w // 2 + int(rng.integers(-size // 20, size // 20))
        tape_rgb = [(205, 180, 140), (215, 210, 200), (190, 150, 95)][rng.integers(3)]
        sheen = 0.06 * _streaks(rng, size, size / 3, axis=0)[:, x0 : x0 + w]
        img[:, x0 : x0 + w] = (0.45 * img[:, x0 : x0 + w] + 0.55 * _shade(tape_rgb, sheen)).astype(np.uint8)
        img[:, [x0, x0 + w - 1]] = (img[:, [x0, x0 + w - 1]] * 0.8).astype(np.uint8)
    if label:
        lw, lh = int(size * rng.uniform(0.24, 0.34)), int(size * rng.uniform(0.16, 0.22))
        x, y = int(size * rng.uniform(0.05, 0.12)), int(size * rng.uniform(0.55, 0.76))
        _label(img, rng, x, y, lw, lh)
    return _bevel(img, size // 40, 0.25)


def kraft_mailer(rng: Rng, size: int = 256) -> np.ndarray:
    """Padded kraft envelope with bubble quilting and a label."""
    base = np.array([196, 160, 104]) * rng.uniform(0.9, 1.05)
    x = np.arange(size, dtype=np.float32)
    bubbles = np.sin(x[:, None] * 0.35) * np.sin(x[None, :] * 0.35)
    img = _shade(base, 0.05 * bubbles + 0.06 * _fbm(rng, size, size / 3) + 0.02 * _streaks(rng, size, 30, 0))
    _label(img, rng, int(size * 0.3), int(size * 0.35), int(size * 0.45), int(size * 0.3))
    return _bevel(img, size // 30, 0.3)


def polybag(rng: Rng, rgb, size: int = 256) -> np.ndarray:
    """Glossy courier bag: soft wrinkles, crease highlights, label."""
    wrinkles = _fbm(rng, size, size / 3) + 0.4 * np.abs(_streaks(rng, size, size / 5, axis=int(rng.integers(2))))
    img = _shade(rgb, 0.12 * wrinkles)
    img = _scratches(img, rng, 6, 0.25, (0.2, 0.6))
    if rng.random() < 0.8:
        _label(img, rng, int(size * 0.25), int(size * 0.3), int(size * 0.5), int(size * 0.34))
    return img


def plastic(rng: Rng, rgb, size: int = 128, wear: float = 0.5) -> np.ndarray:
    """Injection-moulded plastic: fine stipple, slight flow marks and scuffs."""
    stipple = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 0.7)
    field = 0.04 * _fbm(rng, size, size / 2) + 0.03 * stipple
    img = _shade(rgb, field)
    return _scratches(img, rng, int(12 * wear), 0.18 if np.mean(rgb) < 90 else -0.12, (0.05, 0.25))


def rubber(rng: Rng, rgb=(34, 34, 36), size: int = 128) -> np.ndarray:
    pores = _speckle(rng, size, 0.04) * -0.35
    return _shade(rgb, 0.08 * _fbm(rng, size, size / 3) + pores + 0.05 * rng.normal(0, 1, (size, size)))


def foam(rng: Rng, rgb=(38, 38, 40), size: int = 256) -> np.ndarray:
    """Open-cell foam liner: dense dark pores with lighter cell walls."""
    cells = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.2)
    pores = _speckle(rng, size, 0.08, 1.0)
    return _shade(rgb, 0.12 * cells - 0.35 * pores + 0.05 * _fbm(rng, size, size / 3))


def brushed_metal(rng: Rng, size: int = 128, tint=(170, 174, 180), scratches: int = 10) -> np.ndarray:
    img = _shade(tint, 0.06 * _streaks(rng, size, size / 2) + 0.03 * _fbm(rng, size, size / 3))
    return _scratches(img, rng, scratches, 0.35)


def anodized(rng: Rng, rgb, size: int = 128) -> np.ndarray:
    img = _shade(rgb, 0.04 * _streaks(rng, size, size / 3) + 0.04 * _fbm(rng, size, size / 3))
    return _scratches(img, rng, 4, 0.5, (0.03, 0.12))


def zinc(rng: Rng, size: int = 128, yellow: bool = False, spangle: float = 0.04) -> np.ndarray:
    """Zinc plating: bright bluish spangle, or iridescent yellow chromate."""
    a, b = _fbm(rng, size, size / 3), _fbm(rng, size, size / 5)
    if yellow:
        hue = np.stack([210 + 30 * a, 185 + 25 * b, 90 + 40 * (a - b)], -1)
    else:
        hue = np.stack([180 + 14 * a, 186 + 14 * a, 196 + 16 * b], -1)
    flakes = cv2.resize(rng.uniform(-1, 1, (size // 6, size // 6)).astype(np.float32), (size, size),
                         interpolation=cv2.INTER_NEAREST)
    flakes = cv2.GaussianBlur(flakes, (0, 0), 1.5)
    return (hue * (1 + spangle * flakes[..., None])).clip(0, 255).astype(np.uint8)


def black_oxide(rng: Rng, size: int = 128, tint=(58, 58, 62)) -> np.ndarray:
    img = _shade(tint, 0.12 * _fbm(rng, size, size / 3) + 0.05 * _streaks(rng, size, size / 4))
    return _scratches(img, rng, 8, 0.8, (0.03, 0.15))


def chrome(rng: Rng, size: int = 128) -> np.ndarray:
    """Polished chrome tool steel: bright with faint reflection bands."""
    bands = np.sin(np.linspace(0, rng.uniform(4, 8) * np.pi, size, dtype=np.float32))[None, :] * 0.08
    img = _shade((196, 200, 206), bands + 0.03 * _fbm(rng, size, size / 2))
    return _scratches(img, rng, 6, -0.15, (0.02, 0.1))


def cast_iron(rng: Rng, size: int = 128, tint=(84, 86, 88)) -> np.ndarray:
    grain = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 0.8)
    return _shade(tint, 0.08 * _fbm(rng, size, size / 3) + 0.08 * grain)


def machined(rng: Rng, size: int = 128, tint=(168, 170, 172)) -> np.ndarray:
    """Turned steel face: concentric tool marks around the texture centre."""
    y, x = np.indices((size, size), dtype=np.float32) - size / 2
    r = np.hypot(x, y)
    rings = np.sin(r * rng.uniform(1.2, 2.0)) * 0.04 + np.sin(r * 0.21) * 0.04
    return _shade(tint, rings + 0.03 * _fbm(rng, size, size / 3))


def painted_steel(rng: Rng, rgb, size: int = 256, chips: float = 1.0) -> np.ndarray:
    """Powder-coated steel with orange peel, chipped edges and scratches showing bare metal."""
    peel = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.5)
    img = _shade(rgb, 0.05 * peel + 0.05 * _fbm(rng, size, size / 2))
    chip = np.clip(_fbm(rng, size, size / 10) * 1.6 - 1.05, 0, 1) * chips
    img = _mix(img, (120, 120, 124), chip * 3)
    img = _scratches(img, rng, int(25 * chips), 0.6, (0.03, 0.2))
    return _bevel(img, size // 50, 0.2)


def wood(rng: Rng, size: int = 256, tone=(168, 128, 84), planks: int = 1) -> np.ndarray:
    """Sawn softwood: warped grain, knots, per-plank tone, dirt."""
    y, x = np.indices((size, size), dtype=np.float32) / size
    warp = 0.06 * _fbm(rng, size, size / 2)
    for _ in range(rng.integers(0, 3)):
        kx, ky = rng.uniform(0.1, 0.9, 2)
        warp += 0.02 * np.exp(-(((x - kx) * 6) ** 2 + ((y - ky) * 18) ** 2)) * rng.choice([-1, 1])
    grain = np.sin((y + warp) * rng.uniform(40, 70) * np.pi)
    grain = np.sign(grain) * np.abs(grain) ** 0.4
    plank = np.floor(y * planks)
    tones = rng.uniform(-0.12, 0.12, planks + 1)[plank.astype(int)]
    gaps = (np.abs(y * planks - np.round(y * planks)) < 0.012).astype(np.float32) if planks > 1 else 0
    field = 0.08 * grain + 0.07 * _fbm(rng, size, size / 4) + 0.03 * _streaks(rng, size, size / 3) + tones
    dirt = np.clip(_fbm(rng, size, size / 3) - 0.3, 0, 1) * 0.5
    return _shade(tone, field - dirt - 0.6 * gaps)


def concrete(rng: Rng, size: int = 512, tint=(128, 128, 124), joints: bool = False) -> np.ndarray:
    """Trowelled concrete (photo base, randomly flipped/rotated) with stains, scratches and optional slab joints."""
    photo = cv2.resize(np.rot90(_photo_luma("concrete034.jpg"), int(rng.integers(4))), (size, size))
    if rng.random() < 0.5:
        photo = photo[::-1]
    field = 1.4 * (photo - 1) + 0.05 * _fbm(rng, size, size / 2, 3)
    field -= np.clip(_fbm(rng, size, size / 3) - 0.35, 0, 1) * 0.5
    img = _shade(tint, field)
    img = _scratches(img, rng, 6, -0.3, (0.05, 0.25))
    if joints:
        img[: size // 160 + 1] = (img[: size // 160 + 1] * 0.45).astype(np.uint8)
        img[:, : size // 160 + 1] = (img[:, : size // 160 + 1] * 0.45).astype(np.uint8)
    return img


def epoxy(rng: Rng, rgb=(96, 108, 104), size: int = 512) -> np.ndarray:
    """Epoxy flake workshop floor."""
    img = _shade(rgb, 0.04 * _fbm(rng, size, size / 2))
    for color, d in (((40, 42, 44), 0.03), ((170, 172, 170), 0.012), ((130, 118, 96), 0.01)):
        img = _mix(img, color, _speckle(rng, size, d) * 0.35)
    img = _mix(img, (60, 62, 60), np.clip(_fbm(rng, size, size / 3) - 0.3, 0, 1) * 0.5)
    return _scratches(img, rng, 20, 0.2, (0.02, 0.15))


def diamond_plate(rng: Rng, size: int = 256, tint=(128, 132, 136), lugs: int = 8) -> np.ndarray:
    """Checker plate: raised lugs alternating at +-45 degrees, with baked highlight/shadow."""
    height = np.zeros((size, size), np.float32)
    c = size / lugs
    for i in range(lugs):
        for j in range(lugs):
            angle = 45 if (i + j) % 2 else -45
            centre = (int((i + 0.5) * c), int((j + 0.5) * c))
            cv2.ellipse(height, centre, (int(c * 0.38), int(c * 0.09)), angle, 0, 360, 1.0, -1, cv2.LINE_AA)
    height = cv2.GaussianBlur(height, (0, 0), c * 0.04)
    light = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
    img = brushed_metal(rng, size, tint, scratches=15).astype(np.float32)
    img *= (1 - 0.18 * light / (np.abs(light).max() + 1e-6) + 0.08 * height)[..., None]
    grime = np.clip(_fbm(rng, size, size / 2) - 0.2, 0, 1) * 0.3
    return (img * (1 - grime[..., None])).clip(0, 255).astype(np.uint8)


def can_label(rng: Rng, rgb, size: int = 256) -> np.ndarray:
    """Beverage can wrap: brand colour, accent band, logo text, aluminium shoulders."""
    img = _shade(rgb, 0.04 * _fbm(rng, size, size / 3))
    accent = np.array([(240, 240, 240), (20, 20, 25), (240, 200, 40), (200, 30, 30)][rng.integers(4)])
    a0 = int(size * rng.uniform(0.3, 0.45))
    img[a0 : a0 + size // 7] = (0.25 * img[a0 : a0 + size // 7] + 0.75 * accent).astype(np.uint8)
    text = ["VP", "FIZZ", "COLA", "LIME", "GO", "ZERO"][rng.integers(6)]
    ink = (20, 20, 20) if accent.mean() > 120 else (240, 240, 240)
    cv2.putText(img, text, (int(size * 0.15), a0 + size // 9), cv2.FONT_HERSHEY_DUPLEX, size / 240, ink, 2,
                cv2.LINE_AA)
    rim = brushed_metal(rng, size, (190, 192, 196), 0)
    for band in (slice(0, size // 12), slice(size - size // 12, size)):
        img[band] = rim[band]
    return img


def bottle_glass(rng: Rng, rgb, size: int = 128) -> np.ndarray:
    """Tinted glass with a paper label band."""
    img = _shade(rgb, 0.06 * _fbm(rng, size, size / 2))
    y0 = int(size * 0.4)
    img[y0 : y0 + size // 4] = _shade((230, 222, 200), 0.04 * _fbm(rng, size, 8)[: size // 4])
    return img


def fruit(rng: Rng, kind: str, size: int = 128) -> np.ndarray:
    """Skins for produce: apple, orange, lemon, potato, onion."""
    f = _fbm(rng, size, size / 3)
    if kind == "apple":
        red = np.array([(170, 30, 30), (120, 160, 40), (200, 60, 40)][rng.integers(3)], np.float32)
        streak = _streaks(rng, size, size / 3, axis=0)
        img = _shade(red, 0.15 * f + 0.06 * streak)
        img = _mix(img, (210, 190, 90), np.clip(f, 0, 1) * 0.5)
        return _mix(img, (235, 220, 160), _speckle(rng, size, 0.01) * 0.5)
    if kind in ("orange", "lemon"):
        rgb = (232, 128, 24) if kind == "orange" else (230, 205, 40)
        dimples = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.0)
        return _shade(rgb, 0.06 * f + 0.08 * dimples)
    if kind == "potato":
        img = _shade((176, 136, 90), 0.12 * f + 0.05 * rng.normal(0, 1, (size, size)).astype(np.float32))
        img = _mix(img, (90, 66, 40), _speckle(rng, size, 0.003, 1.5) * 0.7)
        return _mix(img, (110, 85, 55), np.clip(_fbm(rng, size, size / 4) - 0.2, 0, 1))
    streak = _streaks(rng, size, size / 2, axis=0)
    return _shade((186, 120, 60), 0.12 * streak + 0.1 * f)
