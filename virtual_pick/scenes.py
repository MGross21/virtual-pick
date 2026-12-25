"""Procedural material-handling cells built with MjSpec: bins, totes, drawers and pallets filled with parts."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from . import textures

GEOM = mujoco.mjtGeom
PART_PREFIX = "part"
CAMERA = "overhead"
HIDDEN_COLLIDER = 3

WARM = (1.0, 0.86, 0.68)
NEUTRAL = (1.0, 0.98, 0.95)
COOL = (0.86, 0.93, 1.0)
SUN = (1.0, 0.94, 0.82)
SKY = (0.7, 0.8, 1.0)


@dataclass(frozen=True)
class Workspace:
    """Axis-aligned pick region in world coordinates (meters)."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    floor: float

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2, self.floor])


@dataclass
class Scene:
    spec: mujoco.MjSpec
    parts: list[str]
    workspace: Workspace
    title: str


def look_at(pos, target, up=(0.0, 1.0, 0.0)) -> list[float]:
    """MuJoCo camera xyaxes for a camera at `pos` looking at `target`."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return [*x, *y]


def orbit(target, dist: float, tilt_deg: float, azimuth_deg: float = 0.0) -> np.ndarray:
    """Camera position `dist` from `target`, `tilt_deg` off vertical, leaning toward -y rotated by `azimuth_deg`."""
    t, a = np.deg2rad(tilt_deg), np.deg2rad(azimuth_deg)
    return np.asarray(target, float) + dist * np.array([np.sin(t) * np.sin(a), -np.sin(t) * np.cos(a), np.cos(t)])


def _quat_random(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def _quat_yaw(yaw: float) -> list[float]:
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def _quat_mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _quat_axis(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


def _quat_flat(rng: np.random.Generator, tilt: float = 0.15) -> np.ndarray:
    """Random yaw with a small random tilt, for parts that lie flat."""
    return _quat_mul(_quat_yaw(rng.uniform(0, 2 * np.pi)), _quat_axis(rng.normal(size=3), rng.normal(0, tilt)))


def _quat_side(rng: np.random.Generator) -> np.ndarray:
    """Body z axis horizontal with random yaw, for cylinders lying on their side."""
    return _quat_mul(_quat_yaw(rng.uniform(0, 2 * np.pi)), _quat_axis((1, 0, 0), np.pi / 2))


def _mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


VISUAL = dict(contype=0, conaffinity=0, density=0)


def _box(half, pos=(0, 0, 0), yaw: float = 0.0, **kw) -> dict:
    return dict(type=GEOM.mjGEOM_BOX, size=list(half), pos=list(pos), quat=_quat_yaw(yaw), **kw)


def _cyl(r: float, hz: float, pos=(0, 0, 0), **kw) -> dict:
    return dict(type=GEOM.mjGEOM_CYLINDER, size=[r, hz, 0], pos=list(pos), **kw)


def _rod(p0, p1, r: float, capsule: bool = True, **kw) -> dict:
    kind = GEOM.mjGEOM_CAPSULE if capsule else GEOM.mjGEOM_CYLINDER
    return dict(type=kind, size=[r, 0, 0], fromto=[*p0, *p1], **kw)


def _vis(g: dict) -> dict:
    return g | VISUAL


def _prism(r: float, hz: float, sides: int = 6) -> np.ndarray:
    a = np.arange(sides) * 2 * np.pi / sides
    return np.array([(r * np.cos(t), r * np.sin(t), s * hz) for t in a for s in (-1, 1)])


def _extrude(outline, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed prism over a CCW outline that is star-shaped about the origin; flat-shaded sides."""
    p = np.asarray(outline, float)
    n = len(p)
    top, bot = np.c_[p, np.full(n, hz)], np.c_[p, np.full(n, -hz)]
    verts = [np.array([[0, 0, hz], [0, 0, -hz]]), top, bot]
    i = np.arange(n)
    j = (i + 1) % n
    faces = [np.c_[np.zeros(n), 2 + i, 2 + j], np.c_[np.ones(n), 2 + n + j, 2 + n + i]]
    side = 2 + 2 * n + 4 * i
    verts.append(np.stack([top, top[j], bot[j], bot], 1).reshape(-1, 3))
    faces += [np.c_[side + 3, side + 2, side + 1], np.c_[side + 3, side + 1, side]]
    return np.concatenate(verts), np.concatenate(faces)


_CUBE_FACES = np.array([[0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                        [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6]])


def _bars(segments, w: float) -> tuple[np.ndarray, np.ndarray]:
    """One mesh of square bars of half-width `w` along (p0, p1) segments."""
    verts, faces = [], []
    for p0, p1 in segments:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        faces.append(_CUBE_FACES + len(verts))
        verts += [(p1 if x else p0) + (2 * y - 1) * w * u + (2 * z - 1) * w * v
                  for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    return np.array(verts), np.concatenate(faces)


Item = tuple[list[dict], np.ndarray, np.ndarray]  # (geoms, body-frame half extents, spawn quat)


class CellBuilder:
    """Thin MjSpec wrapper: floor, lights and camera, plus helpers for materials, containers and parts."""

    def __init__(self, rng: np.random.Generator, floor: tuple[np.ndarray, float] | None = None,
                 ambient: float = 0.28, headlight: float = 0.25, floor_reflectance: float = 0.02):
        self.rng = rng
        self.spec = spec = mujoco.MjSpec()
        self.parts: list[str] = []
        self._meshes = 0
        spec.option.timestep = 0.002
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        vis = spec.visual
        vis.quality.shadowsize = 4096
        vis.quality.offsamples = 8
        vis.global_.offwidth, vis.global_.offheight = 1280, 960
        vis.headlight.ambient = [ambient] * 3
        vis.headlight.diffuse = [headlight] * 3
        vis.headlight.specular = [0.05] * 3
        vis.map.znear = 0.01
        vis.map.zfar = 20.0
        image, repeat = floor if floor is not None else (textures.concrete(rng), 1.5)
        self.material("floor", image, texrepeat=(repeat, repeat), specular=0.1, reflectance=floor_reflectance)
        spec.worldbody.add_geom(name="floor", type=GEOM.mjGEOM_PLANE, size=[4, 4, 0.05], material="floor")

    def light(self, pos, target=(0, 0, 0), shadow=True, diffuse=0.55, color=NEUTRAL, directional=False, cutoff=60):
        d = np.asarray(target, float) - np.asarray(pos, float)
        c = np.asarray(color) * diffuse
        kind = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL if directional else mujoco.mjtLightType.mjLIGHT_SPOT
        self.spec.worldbody.add_light(pos=list(pos), dir=list(d / np.linalg.norm(d)), castshadow=shadow, type=kind,
                                      diffuse=list(c), specular=list(0.3 * c), cutoff=cutoff)

    def camera(self, pos, workspace: Workspace, rim: float, margin: float = 0.05, aspect: float = 4 / 3, target=None):
        """Camera at `pos` aimed at `target` (default workspace centre); fovy fits the workspace up to `rim`."""
        target = workspace.center if target is None else np.asarray(target, float)
        pos = np.asarray(pos, float)
        xyaxes = look_at(pos, target)
        x, y = np.reshape(xyaxes, (2, 3))
        back = np.cross(x, y)
        corners = np.array([(cx, cy, cz) for cx in (workspace.xmin - margin, workspace.xmax + margin)
                            for cy in (workspace.ymin - margin, workspace.ymax + margin)
                            for cz in (workspace.floor, rim)]) - pos
        depth = -corners @ back
        tan = max(np.max(np.abs(corners @ y) / depth), np.max(np.abs(corners @ x) / depth) / aspect)
        fovy = float(np.rad2deg(2 * np.arctan(tan)))
        self.spec.worldbody.add_camera(name=CAMERA, pos=list(pos), xyaxes=xyaxes, fovy=fovy)

    def material(self, name, image=None, rgba=(1, 1, 1, 1), texrepeat=(1, 1), specular=0.2, shininess=0.3,
                 reflectance=0.0):
        mat = self.spec.add_material(name=name, rgba=list(rgba), specular=specular, shininess=shininess,
                                     reflectance=reflectance, texrepeat=list(texrepeat))
        if image is not None:
            h, w = image.shape[:2]
            tex = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=w, height=h,
                                        nchannel=3)
            tex.data = np.ascontiguousarray(image).tobytes()
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
            mat.texuniform = texrepeat != (1, 1)
        return name

    def mesh(self, verts, faces=None) -> str:
        """Add a mesh; without `faces` it is the convex hull of `verts`. Collisions always use the hull."""
        name = f"mesh{self._meshes}"
        self._meshes += 1
        mesh = self.spec.add_mesh(name=name, uservert=np.ravel(verts).tolist())
        if faces is not None:
            mesh.userface = np.ravel(faces).astype(int).tolist()
        return name

    def static_box(self, center, half, material=None, quat=(1, 0, 0, 0), **kw):
        self.spec.worldbody.add_geom(type=GEOM.mjGEOM_BOX, pos=list(center), size=list(half), quat=list(quat),
                                     **({"material": material} if material else {}), **kw)

    def static(self, geom: dict):
        self.spec.worldbody.add_geom(**geom)

    def walls(self, polygon, z0: float, height: float, wall: float, material=None, draft: float = 0.0,
              lip: float = 0.0, **kw):
        """Walls standing on the edges of a CCW `polygon` (inner outline), leaning out by `draft` radians."""
        pts = np.asarray(polygon, float)
        for p0, p1 in zip(pts, np.roll(pts, -1, 0), strict=True):
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.array([d[1], -d[0]])
            length = np.linalg.norm(p1 - p0) / 2 + wall + height * np.sin(draft)
            yaw = _quat_yaw(np.arctan2(d[1], d[0]))
            q = _quat_mul(yaw, _quat_axis((1, 0, 0), draft))
            up = _mat(q)[:, 2]
            base = np.array([*((p0 + p1) / 2 + n * wall / 2), z0])
            self.static_box(base + up * height / 2, (length, wall / 2, height / 2), material, q, **kw)
            if lip:
                top = base + up * height + np.array([*(n * lip / 2), 0])
                self.static_box(top, (length + lip, wall / 2 + lip / 2, 0.006), material, yaw, **kw)

    def open_box(self, center, inner, wall, height, material, draft: float = 0.0, lip: float = 0.0):
        """Bin/tote: floor slab plus four walls. `inner` = interior (lx, ly); returns interior floor height."""
        cx, cy, z0 = center
        lx, ly = inner
        t = wall
        self.static_box((cx, cy, z0 + t / 2), (lx / 2 + t, ly / 2 + t, t / 2), material)
        rect = [(cx - lx / 2, cy - ly / 2), (cx + lx / 2, cy - ly / 2), (cx + lx / 2, cy + ly / 2),
                (cx - lx / 2, cy + ly / 2)]
        self.walls(rect, z0 + t, height, t, material, draft, lip)
        return z0 + t

    def part(self, pos, quat, geoms: list[dict]) -> str:
        name = f"{PART_PREFIX}{len(self.parts)}"
        body = self.spec.worldbody.add_body(name=name, pos=list(pos), quat=list(quat))
        body.add_freejoint()
        for g in geoms:
            body.add_geom(**{"condim": 6, "friction": [0.8, 0.02, 0.005], "solref": [0.004, 1], **g})
        self.parts.append(name)
        return name

    def drop(self, workspace: Workspace, items: list[Item], z0: float, gap: float = 0.006):
        """Spawn items bottom-up in layers, re-yawed at random until their world bounding boxes fit without overlap."""
        lo = np.array([workspace.xmin, workspace.ymin])
        hi = np.array([workspace.xmax, workspace.ymax])
        base = top = z0
        placed: list[tuple[np.ndarray, np.ndarray]] = []

        def sample(half, quat):
            q = _quat_mul(_quat_yaw(self.rng.uniform(0, 2 * np.pi)), quat)
            ext = np.abs(_mat(q)) @ half
            a, b = lo + ext[:2] + 0.004, hi - ext[:2] - 0.004
            return np.where(b > a, self.rng.uniform(a, np.maximum(a, b)), (lo + hi) / 2), ext, q

        for geoms, half, quat in items:
            for _ in range(80):
                xy, ext, q = sample(half, quat)
                if all(np.any(np.abs(xy - p) >= ext[:2] + e + gap) for p, e in placed):
                    break
            else:
                base, placed = top + gap, []
                xy, ext, q = sample(half, quat)
            placed.append((xy, ext[:2]))
            top = max(top, base + 2 * ext[2])
            self.part((*xy, base + ext[2]), q, geoms)

    def build(self, workspace: Workspace, title: str) -> Scene:
        return Scene(self.spec, self.parts, workspace, title)


def _inset(ws: Workspace, d: float) -> Workspace:
    return Workspace(ws.xmin + d, ws.xmax - d, ws.ymin + d, ws.ymax - d, ws.floor)


def _carton(half, material) -> list[dict]:
    return [dict(type=GEOM.mjGEOM_BOX, size=list(half), material=material, density=150)]


def _carton_materials(b: CellBuilder, n: int) -> list[str]:
    rng = b.rng
    return [b.material(f"carton{i}", textures.cardboard(rng, tape=rng.random() < 0.75, label=rng.random() < 0.6,
                                                       tone=rng.uniform(0.9, 1.1), printed=rng.random() < 0.3),
                       specular=0.05, shininess=0.1) for i in range(n)]


def _pick_kinds(rng: np.random.Generator, catalog: dict, k: tuple[int, int]) -> list[str]:
    return list(rng.choice(list(catalog), size=min(len(catalog), rng.integers(*k)), replace=False))


def _fill(rng: np.random.Generator, catalog: dict[str, Callable[[], Item]], kinds: list[str], n: int) -> list[Item]:
    """`n` items covering every kind at least once, the rest drawn at random, shuffled."""
    names = [*kinds, *rng.choice(kinds, size=max(0, n - len(kinds)))][:n]
    rng.shuffle(names)
    return [catalog[k]() for k in names]


CAN_COLORS = [(196, 40, 40), (40, 120, 200), (40, 160, 80), (230, 180, 30), (235, 235, 235), (120, 60, 160),
              (20, 20, 24), (240, 120, 30)]
PLASTIC_COLORS = [(40, 92, 170), (230, 180, 30), (190, 40, 36), (50, 130, 70), (70, 74, 80), (230, 110, 30)]


def bin_mixed(rng: np.random.Generator) -> Scene:
    """Mixed SKUs in a tapered plastic bin: cartons, cans, rollers, brackets, hex stock, fittings and tape."""
    b = CellBuilder(rng, floor=(textures.epoxy(rng, (88, 98, 96)), 1.2), ambient=0.25, headlight=0.2)
    bin_rgb = PLASTIC_COLORS[rng.integers(4)]
    b.material("bin", textures.plastic(rng, bin_rgb, 256, wear=1.0), specular=0.25, shininess=0.35)
    b.material("zinc", textures.zinc(rng, yellow=rng.random() < 0.5), specular=0.6, shininess=0.7)
    b.material("alu", textures.brushed_metal(rng, tint=(200, 202, 206)), specular=0.7, shininess=0.8)
    b.material("rubber", textures.rubber(rng), specular=0.05)
    b.material("pvc", textures.plastic(rng, (215, 215, 210) if rng.random() < 0.5 else (90, 92, 96)), specular=0.3)
    b.material("core", textures.cardboard(rng, 64, False, False), specular=0.05)
    pucks = [b.material(f"puck{i}", textures.plastic(rng, c), specular=0.35, shininess=0.5)
             for i, c in enumerate(rng.permutation(PLASTIC_COLORS)[:3])]
    tapes = [b.material(f"tape{i}", textures.plastic(rng, c, wear=0), specular=0.4, shininess=0.5)
             for i, c in enumerate([(160, 160, 164), (220, 200, 150), (30, 30, 34), (220, 190, 30)])]
    cans = [b.material(f"can{i}", textures.can_label(rng, c), specular=0.5, shininess=0.6)
            for i, c in enumerate(rng.permutation(CAN_COLORS)[:4])]
    cartons = _carton_materials(b, 4)

    def carton():
        half = rng.uniform([0.035, 0.025, 0.02], [0.07, 0.05, 0.04])
        return _carton(half, rng.choice(cartons)), half, _quat_random(rng)

    def can():
        return [_cyl(0.033, 0.06, material=rng.choice(cans), density=400)], np.array([.033, .033, .06]), _quat_side(rng)

    def roller():
        r, hl = rng.uniform(0.018, 0.026), rng.uniform(0.04, 0.07)
        return ([dict(type=GEOM.mjGEOM_CAPSULE, size=[r, hl, 0], material="rubber", density=900)],
                np.array([r, r, hl + r]), _quat_side(rng))

    def bracket():
        t, a, length = 0.004, rng.uniform(0.04, 0.06), rng.uniform(0.05, 0.09)
        return ([_box([length, a / 2, t], material="zinc", density=7800),
                 _box([length, t, a / 2], pos=[0, a / 2 - t, a / 2], material="zinc", density=7800)],
                np.array([length, a / 2, a / 2 + t]), _quat_flat(rng, 0.4))

    def hex_bar():
        r, hz = rng.uniform(0.018, 0.03), rng.uniform(0.04, 0.07)
        return ([dict(type=GEOM.mjGEOM_MESH, meshname=b.mesh(_prism(r, hz)), material="alu", density=2700)],
                np.array([r, r, hz]), _quat_side(rng))

    def puck():
        r, hz = rng.uniform(0.03, 0.045), rng.uniform(0.012, 0.02)
        return [_cyl(r, hz, material=rng.choice(pucks), density=1100)], np.array([r, r, hz]), _quat_flat(rng)

    def elbow():
        r, arm = rng.uniform(0.016, 0.022), rng.uniform(0.04, 0.06)
        g = [_rod((0, 0, 0), (arm, 0, 0), r, False, material="pvc", density=1400),
             _rod((0, 0, 0), (0, arm, 0), r, False, material="pvc", density=1400),
             dict(type=GEOM.mjGEOM_SPHERE, size=[r * 1.05, 0, 0], material="pvc", density=1400),
             _vis(_cyl(r * 0.75, 0.0015, pos=(arm + 0.001, 0, 0), quat=_quat_axis((0, 1, 0), np.pi / 2),
                       rgba=(0.08, 0.08, 0.08, 1))),
             _vis(_cyl(r * 0.75, 0.0015, pos=(0, arm + 0.001, 0), quat=_quat_axis((1, 0, 0), np.pi / 2),
                       rgba=(0.08, 0.08, 0.08, 1)))]
        return g, np.array([arm + r, arm + r, r]), _quat_flat(rng, 0.3)

    def tape():
        r, hz = rng.uniform(0.042, 0.052), rng.uniform(0.012, 0.025)
        g = [_cyl(r, hz, material=rng.choice(tapes), density=900),
             _vis(_cyl(r * 0.68, hz + 0.0008, material="core")),
             _vis(_cyl(r * 0.6, hz + 0.0012, rgba=(0.12, 0.1, 0.08, 1)))]
        return g, np.array([r, r, hz]), _quat_flat(rng, 0.2)

    catalog = dict(carton=carton, can=can, roller=roller, bracket=bracket, hex=hex_bar, puck=puck, elbow=elbow,
                   tape=tape)
    lx, ly = rng.uniform(0.5, 0.6), rng.uniform(0.34, 0.4)
    height = rng.uniform(0.16, 0.22)
    floor = b.open_box((0, 0, 0), (lx, ly), 0.012, height, "bin", draft=np.deg2rad(5), lip=0.012)
    ws = Workspace(-lx / 2, lx / 2, -ly / 2, ly / 2, floor)
    b.drop(ws, _fill(rng, catalog, _pick_kinds(rng, catalog, (4, 7)), int(rng.integers(14, 21))), floor + 0.01)

    b.light((0.5, -0.6, 1.8), color=NEUTRAL, diffuse=0.5)
    b.light((-0.6, 0.4, 1.6), shadow=False, diffuse=0.25, color=COOL)
    b.camera(orbit((0, 0, floor), 1.05, rng.uniform(14, 22), rng.uniform(-35, 35)), ws, rim=floor + height)
    return b.build(ws, "Mixed-SKU bin")


def tote_cans(rng: np.random.Generator) -> Scene:
    """A ribbed crate of cans and glass bottles in several sizes, heavy mutual occlusion."""
    b = CellBuilder(rng, floor=(textures.concrete(rng, tint=(150, 146, 138)), 1.5), ambient=0.3, headlight=0.22)
    tote_rgb = [(92, 96, 102), (34, 70, 120), (40, 100, 60), (170, 40, 34)][rng.integers(4)]
    b.material("tote", textures.plastic(rng, tote_rgb, 256, wear=1.5), specular=0.2)
    b.material("alu", textures.brushed_metal(rng, tint=(196, 198, 202), scratches=0), specular=0.7, shininess=0.8)
    cans = [b.material(f"can{i}", textures.can_label(rng, c), specular=0.6, shininess=0.75)
            for i, c in enumerate(CAN_COLORS)]
    glass = [b.material(f"glass{i}", textures.bottle_glass(rng, c), specular=0.9, shininess=0.95, reflectance=0.08)
             for i, c in enumerate([(70, 120, 60), (110, 70, 30), (170, 190, 180)])]
    caps = [b.material(f"cap{i}", textures.anodized(rng, c), specular=0.6, shininess=0.7)
            for i, c in enumerate([(200, 170, 50), (190, 40, 40), (200, 200, 205)])]
    sizes = {"slim": (0.029, 0.073), "std": (0.033, 0.061), "tall": (0.033, 0.084), "stubby": (0.033, 0.045)}

    def can(kind):
        r, hz = sizes[kind]
        g = [_cyl(r, hz, material=rng.choice(cans), density=450),
             _vis(_cyl(r * 0.85, 0.001, pos=(0, 0, hz), material="alu")),
             _vis(_cyl(r * 0.85, 0.001, pos=(0, 0, -hz), material="alu"))]
        quat = _quat_yaw(rng.uniform(0, 6.3)) if rng.random() < 0.35 else _quat_side(rng)
        return g, np.array([r, r, hz]), quat

    def bottle():
        r, hz = rng.uniform(0.028, 0.034), rng.uniform(0.06, 0.075)
        neck = rng.uniform(0.04, 0.06)
        g = [_cyl(r, hz, material=rng.choice(glass), density=900),
             _rod((0, 0, hz - 0.01), (0, 0, hz + neck * 0.4), r * 0.75, False, material=glass[0], density=900),
             _rod((0, 0, hz), (0, 0, hz + neck), r * 0.42, False, material=rng.choice(glass), density=900),
             _cyl(r * 0.46, 0.006, pos=(0, 0, hz + neck), material=rng.choice(caps), density=900)]
        return g, np.array([r, r, hz + neck + 0.006]), _quat_side(rng)

    catalog = {k: (lambda k=k: can(k)) for k in sizes} | {"bottle": bottle}
    lx, ly = rng.uniform(0.46, 0.54), rng.uniform(0.32, 0.36)
    height = rng.uniform(0.18, 0.22)
    floor = b.open_box((0, 0, 0), (lx, ly), 0.012, height, "tote", draft=np.deg2rad(3), lip=0.008)
    ws = Workspace(-lx / 2, lx / 2, -ly / 2, ly / 2, floor)
    items = _fill(rng, catalog, _pick_kinds(rng, catalog, (2, 5)), int(rng.integers(16, 22)))
    b.drop(_inset(ws, 0.02), items, floor + 0.005, gap=0.003)

    b.light((0.3, -0.4, 1.6), color=WARM, diffuse=0.55)
    b.light((-0.5, 0.6, 1.4), shadow=False, diffuse=0.2, color=WARM)
    b.camera(orbit((0, 0, floor), 1.0, rng.uniform(0, 8), rng.uniform(0, 360)), ws, rim=floor + height)
    return b.build(ws, "Tote of cans and bottles")


def depal(rng: np.random.Generator) -> Scene:
    """Mixed-height carton layers on a wooden pallet at a sunlit dock (depalletizing)."""
    b = CellBuilder(rng, floor=(textures.concrete(rng, 512, (138, 136, 130), joints=True), 0.5), ambient=0.3,
                    headlight=0.15)
    b.material("wood", textures.wood(rng, tone=(176, 140, 96) if rng.random() < 0.6 else (140, 110, 80)),
               specular=0.05)
    b.material("stripe", textures.painted_steel(rng, (230, 190, 20), chips=1.5), specular=0.2)
    cartons = _carton_materials(b, 6)
    px, py = 1.2, 0.8
    for x in (-0.55, 0.0, 0.55):
        b.static_box((x, 0, 0.039), (0.05, py / 2, 0.039), "wood")
    for y in (-0.35, 0.0, 0.35):
        b.static_box((0, y, 0.088), (px / 2, 0.05, 0.011), "wood")
    deck = 0.122
    for y in np.linspace(-0.36, 0.36, 7):
        b.static_box((0, y, deck - 0.011), (px / 2, 0.045, 0.011), "wood")
    b.static_box((0, -py / 2 - 0.5, 0.0005), (2.0, 0.05, 0.0005), "stripe")
    ws = Workspace(-px / 2, px / 2, -py / 2, py / 2, deck)

    z = deck
    for layer in range(int(rng.integers(2, 4))):
        sx, sy = [(0.3, 0.2), (0.4, 0.2666), (0.3, 0.2666), (0.24, 0.2), (0.4, 0.4)][rng.integers(5)]
        sz = rng.choice([0.14, 0.18, 0.2, 0.24])
        nx, ny = round(px / sx), round(py / sy)
        keep = 1.0 if layer == 0 else rng.uniform(0.55, 1.0)
        for i in range(nx):
            for j in range(ny):
                if rng.random() > keep:
                    continue
                cx = -px / 2 + sx * (i + 0.5) + rng.uniform(-0.004, 0.004)
                cy = -py / 2 + sy * (j + 0.5) + rng.uniform(-0.004, 0.004)
                half = np.array([sx, sy, sz]) / 2 - [0.007, 0.007, 0.0]
                b.part((cx, cy, z + sz / 2 + 0.002), _quat_yaw(rng.uniform(-0.02, 0.02)),
                       _carton(half, rng.choice(cartons)))
        z += sz + 0.004

    sun = np.array([rng.uniform(-2, 2), -2.5, 2.4])
    b.light(sun, directional=True, color=SUN, diffuse=0.6)
    b.light((1.2, 1.4, 3.0), shadow=False, diffuse=0.25, color=SKY)
    b.camera(orbit((0, 0, deck), 2.2, rng.uniform(20, 28), rng.uniform(-30, 30)), ws, rim=z, margin=0.08)
    return b.build(ws, "Depalletizing")


def parcels(rng: np.random.Generator) -> Scene:
    """Cartons, polybags, padded mailers and tubes jumbled in an octagonal gaylord under warehouse LEDs."""
    b = CellBuilder(rng, floor=(textures.concrete(rng, 512, (110, 112, 114)), 1.0), ambient=0.24, headlight=0.18)
    b.material("gaylord", textures.cardboard(rng, 512, tape=False, label=False, tone=0.95), specular=0.05)
    cartons = _carton_materials(b, 5)
    bags = [b.material(f"bag{i}", textures.polybag(rng, c), specular=0.6, shininess=0.8)
            for i, c in enumerate([(225, 225, 228), (40, 40, 45), (200, 190, 170), (60, 80, 140)])]
    mailers = [b.material(f"mailer{i}", textures.kraft_mailer(rng), specular=0.15) for i in range(2)]
    b.material("tube", textures.cardboard(rng, 128, False, False, tone=0.9), specular=0.05)
    b.material("tubecap", textures.plastic(rng, (230, 230, 230)), specular=0.3)

    def carton():
        half = rng.uniform([0.05, 0.04, 0.03], [0.11, 0.08, 0.07])
        return _carton(half, rng.choice(cartons)), half, _quat_random(rng)

    def bag():
        r = rng.uniform([0.08, 0.06, 0.018], [0.13, 0.09, 0.03])
        g = [dict(type=GEOM.mjGEOM_ELLIPSOID, size=list(r), material=rng.choice(bags), density=300,
                  friction=[0.9, 0.05, 0.02])]
        return g, r, _quat_flat(rng, 0.3)

    def mailer():
        half = np.array([rng.uniform(0.08, 0.12), rng.uniform(0.06, 0.08), 0.009])
        return _carton(half, rng.choice(mailers)), half, _quat_flat(rng, 0.3)

    def tube():
        r, hz = rng.uniform(0.03, 0.04), rng.uniform(0.12, 0.18)
        g = [_cyl(r, hz, material="tube", density=250),
             _cyl(r * 1.05, 0.008, pos=(0, 0, hz), material="tubecap", density=250),
             _cyl(r * 1.05, 0.008, pos=(0, 0, -hz), material="tubecap", density=250)]
        return g, np.array([r, r, hz + 0.008]), _quat_side(rng)

    catalog = dict(carton=carton, bag=bag, mailer=mailer, tube=tube)
    half, chamfer, height = rng.uniform(0.38, 0.44), rng.uniform(0.08, 0.12), 0.34
    s, c = half, half - chamfer
    octagon = [(-c, -s), (c, -s), (s, -c), (s, c), (c, s), (-c, s), (-s, c), (-s, -c)]
    b.static_box((0, 0, 0.0075), (s + 0.015, s + 0.015, 0.0075), "gaylord")
    b.walls(octagon, 0.015, height, 0.012, "gaylord")
    floor = 0.015
    ws = Workspace(-s, s, -s, s, floor)
    kinds = ["carton", *_pick_kinds(rng, {k: 0 for k in catalog if k != "carton"}, (1, 4))]
    b.drop(_inset(ws, chamfer), _fill(rng, catalog, kinds, int(rng.integers(12, 19))), floor + 0.01)

    for x in (-0.6, 0.6):
        b.light((x, -0.3, 2.4), color=COOL, diffuse=0.38, shadow=x < 0)
    b.camera(orbit((0, 0, floor), 1.5, rng.uniform(4, 12), rng.uniform(0, 360)), ws, rim=floor + height * 0.6)
    return b.build(ws, "Parcel induction")


def tool_drawer(rng: np.random.Generator) -> Scene:
    """An open tool-chest drawer on a foam liner: wrenches, sockets, screwdrivers, pliers, hammers, tape measures."""
    b = CellBuilder(rng, floor=(textures.epoxy(rng, (72, 76, 80)), 1.0), ambient=0.2, headlight=0.16)
    chest = [(176, 26, 24), (30, 62, 140), (30, 30, 34), (200, 120, 20)][rng.integers(4)]
    b.material("chest", textures.painted_steel(rng, chest), specular=0.45, shininess=0.55)
    b.material("liner", textures.foam(rng, [(36, 36, 38), (60, 62, 64), (150, 30, 28)][rng.integers(3)]),
               specular=0.02, shininess=0.05)
    b.material("chrome", textures.chrome(rng), specular=0.9, shininess=0.9, reflectance=0.05)
    b.material("oxide", textures.black_oxide(rng), specular=0.5, shininess=0.5)
    b.material("dark", rgba=(0.05, 0.05, 0.05, 1), specular=0.1)
    b.material("hickory", textures.wood(rng, 128, (196, 150, 100)), specular=0.3, shininess=0.4)
    b.material("tape", textures.plastic(rng, (236, 190, 20), wear=1.0), specular=0.4, shininess=0.5)
    grips = [b.material(f"grip{i}", textures.rubber(rng, c), specular=0.15, shininess=0.3)
             for i, c in enumerate([(180, 30, 28), (30, 70, 170), (230, 180, 20), (30, 30, 32), (220, 100, 20)])]
    steel = dict(material="chrome", density=7800)

    def wrench():
        L = rng.uniform(0.14, 0.24)
        w, t = 0.1 * L, rng.uniform(0.0045, 0.006)
        r = 0.11 * L
        x = L / 2
        g = [_box([0.36 * L, w / 2, t], **steel),
             _cyl(r, t * 1.15, pos=(x, 0, 0), **steel),
             _vis(_cyl(r * 0.55, t * 1.15 + 0.0006, pos=(x, 0, 0), material="dark")),
             _cyl(r * 0.85, t, pos=(-x + 0.2 * r, 0, 0), **steel)]
        for s in (-1, 1):
            g.append(_box([r * 0.55, r * 0.28, t], pos=(-x - 0.5 * r, s * r * 0.62, 0), yaw=s * 0.25, **steel))
        return g, np.array([x + r * 1.1, r * 1.05, t * 1.2]), _quat_flat(rng, 0.05)

    def socket():
        r, hz = rng.uniform(0.011, 0.018), rng.uniform(0.016, 0.03)
        mat = rng.choice(["chrome", "oxide"])
        g = [_cyl(r, hz, material=mat, density=7800),
             _vis(_cyl(r * 0.62, hz + 0.0006, material="dark"))]
        quat = _quat_yaw(rng.uniform(0, 6.3)) if rng.random() < 0.4 else _quat_side(rng)
        return g, np.array([r, r, hz]), quat

    def screwdriver():
        hl, rh = rng.uniform(0.04, 0.055), rng.uniform(0.012, 0.016)
        sl, rs = rng.uniform(0.05, 0.1), rng.uniform(0.0028, 0.004)
        grip = rng.choice(grips)
        g = [_rod((-hl, 0, 0), (hl, 0, 0), rh, material=grip, density=1100),
             _vis(_rod((-hl * 0.6, 0, 0), (hl * 0.3, 0, 0), rh * 1.03, False, material=rng.choice(grips))),
             _rod((hl, 0, 0), (hl + sl, 0, 0), rs, False, **steel),
             _box([0.006, rs * 1.3, rs * 0.45], pos=(hl + sl + 0.004, 0, 0), **steel)]
        return g, np.array([hl + sl + 0.01, rh, rh]), _quat_flat(rng, 0.05)

    def pliers():
        L, spread = rng.uniform(0.1, 0.14), rng.uniform(0.012, 0.022)
        grip = rng.choice(grips)
        g = [_cyl(0.011, 0.0065, material="oxide", density=7800),
             _vis(_cyl(0.004, 0.0072, material="chrome"))]
        for s in (-1, 1):
            g.append(_rod((-0.005, 0, 0), (-L, s * spread, 0), 0.0055, material="oxide", density=7800))
            g.append(_rod((-0.03, s * spread * 0.3, 0), (-L, s * spread, 0), 0.0072, material=grip, density=1100))
            g.append(_box([0.022, 0.0055, 0.0055], pos=(0.02, s * 0.003, 0), yaw=-s * 0.12, material="oxide",
                          density=7800))
        return g, np.array([L + 0.008, spread + 0.008, 0.0075]), _quat_flat(rng, 0.05)

    def hammer():
        L, rh = rng.uniform(0.22, 0.3), rng.uniform(0.012, 0.015)
        hw, hh = rng.uniform(0.045, 0.06), 0.013
        fiberglass = rng.random() < 0.5
        g = [_rod((-L / 2, 0, 0), (L / 2 - hh, 0, 0), rh, material=rng.choice(grips) if fiberglass else "hickory",
                  density=700),
             _box([hh, hw, hh], pos=(L / 2, 0, 0), material="oxide", density=7800),
             _rod((L / 2, -hw, 0), (L / 2, -hw - 0.012, 0), hh * 0.85, False, material="chrome", density=7800)]
        if fiberglass:
            g.append(_vis(_rod((-L / 2, 0, 0), (-L / 6, 0, 0), rh * 1.05, material="grip3")))
        return g, np.array([L / 2 + hh, hw + 0.012, hh]), _quat_flat(rng, 0.05)

    def tape_measure():
        h = rng.uniform(0.03, 0.04)
        g = [_box([h, h, 0.02], material="tape", density=600),
             _vis(_box([h * 0.55, h * 0.55, 0.0205], material="grip3")),
             _box([0.004, 0.012, 0.004], pos=(h + 0.003, 0, -0.012), material="chrome", density=7800)]
        return g, np.array([h + 0.008, h, 0.02]), _quat_flat(rng, 0.05)

    def ratchet():
        L = rng.uniform(0.14, 0.2)
        g = [_box([L * 0.4, 0.008, 0.006], pos=(-L * 0.1, 0, 0), **steel),
             _cyl(0.02, 0.009, pos=(L * 0.32, 0, 0), **steel),
             _vis(_cyl(0.009, 0.0096, pos=(L * 0.32, 0, 0), material="oxide")),
             _rod((-L * 0.48, 0, 0), (-L * 0.15, 0, 0), 0.009, material=rng.choice(grips), density=1100)]
        return g, np.array([L * 0.52 + 0.02, 0.02, 0.0095]), _quat_flat(rng, 0.05)

    catalog = dict(wrench=wrench, socket=socket, screwdriver=screwdriver, pliers=pliers, hammer=hammer,
                   tape_measure=tape_measure, ratchet=ratchet)
    lx, ly = rng.uniform(0.54, 0.64), rng.uniform(0.36, 0.44)
    depth, t, z0 = rng.uniform(0.06, 0.08), 0.01, 0.8
    back = ly / 2 + t
    b.static_box((0, 0.25, z0 / 2), (lx / 2 + 0.04, back + 0.25, z0 / 2), "chest")
    b.static_box((0, back + 0.25, z0 + 0.14), (lx / 2 + 0.04, 0.25, 0.14), "chest")
    floor = b.open_box((0, 0, z0), (lx, ly), t, depth, "chest")
    b.static_box((0, -ly / 2 - t / 2, z0 + depth * 0.65), (lx / 2 + t, t / 2, depth * 0.65 + 0.01), "chest")
    b.static(_rod((-lx * 0.35, -ly / 2 - t - 0.02, z0 + depth * 0.7), (lx * 0.35, -ly / 2 - t - 0.02, z0 + depth * 0.7),
                  0.008, False, material="chrome"))
    b.static_box((0, 0, floor + 0.003), (lx / 2, ly / 2, 0.003), "liner")
    floor += 0.006
    ws = Workspace(-lx / 2, lx / 2, -ly / 2, ly / 2, floor)
    b.drop(ws, _fill(rng, catalog, _pick_kinds(rng, catalog, (4, 8)), int(rng.integers(11, 17))), floor + 0.003,
           gap=0.004)

    b.light((0.4, -0.5, z0 + 1.3), color=WARM, diffuse=0.6, cutoff=45)
    b.light((-0.6, 0.2, z0 + 1.1), shadow=False, diffuse=0.2, color=WARM)
    b.camera(orbit((0, 0, floor), 0.95, rng.uniform(18, 28), rng.uniform(-15, 15)), ws, rim=floor + depth)
    return b.build(ws, "Tool-chest drawer")


def machine_parts(rng: np.random.Generator) -> Scene:
    """A wire basket or galvanised tray of machined parts: chucks, gears, bearings, flanges, pulleys, bolts, shafts."""
    b = CellBuilder(rng, floor=(textures.diamond_plate(rng), 4.0), ambient=0.3, headlight=0.22, floor_reflectance=0.04)
    b.material("wire", textures.zinc(rng, 64), specular=0.7, shininess=0.7)
    b.material("galv", textures.zinc(rng, 256, spangle=0.05), rgba=(0.75, 0.75, 0.75, 1), specular=0.4, shininess=0.5)
    b.material("iron", textures.cast_iron(rng), specular=0.25, shininess=0.3)
    b.material("machined", textures.machined(rng), specular=0.7, shininess=0.8)
    b.material("steel", textures.brushed_metal(rng, tint=(176, 178, 182)), specular=0.7, shininess=0.8)
    b.material("chrome", textures.chrome(rng), specular=0.9, shininess=0.9)
    b.material("oxide", textures.black_oxide(rng), specular=0.5, shininess=0.5)
    b.material("zinc", textures.zinc(rng, yellow=True), specular=0.6, shininess=0.7)
    b.material("brass", textures.brushed_metal(rng, tint=(196, 160, 80)), specular=0.7, shininess=0.8)
    b.material("nylon", textures.plastic(rng, (232, 228, 214), wear=0.3), specular=0.2)
    b.material("seal", textures.rubber(rng, (30, 30, 32)), specular=0.1)
    b.material("blue", textures.painted_steel(rng, (40, 80, 150), 128, 0.6), specular=0.4, shininess=0.5)
    b.material("dark", rgba=(0.04, 0.04, 0.04, 1), specular=0.1)

    def chuck():
        R, hz = rng.uniform(0.05, 0.075), rng.uniform(0.018, 0.026)
        jaws = 3 if rng.random() < 0.7 else 4
        g = [_cyl(R, hz, material=rng.choice(["iron", "steel", "blue"]), density=7200),
             _vis(_cyl(R * 0.97, hz + 0.0006, material="machined")),
             _cyl(R * 0.72, 0.008, pos=(0, 0, -hz - 0.008), material="iron", density=7200),
             _vis(_cyl(R * 0.22, hz + 0.0012, material="dark"))]
        for k in range(jaws):
            a = 2 * np.pi * k / jaws
            d = np.array([np.cos(a), np.sin(a)])
            for step, (rr, jl, jh) in enumerate([(0.62, 0.32, 0.009), (0.72, 0.2, 0.017)]):
                g.append(_box([jl * R / 2, 0.1 * R, jh / 2], pos=(*(d * rr * R), hz + jh / 2), yaw=a,
                              material="oxide" if step else "steel", density=7800))
        return g, np.array([R, R, hz + 0.017]), _quat_flat(rng, 0.3) if rng.random() < 0.7 else _quat_side(rng)

    def gear():
        R, hz = rng.uniform(0.03, 0.065), rng.uniform(0.007, 0.013)
        n = int(np.clip(round(2 * np.pi * R / 0.011), 12, 24))
        th = 0.012 if n == 24 else 0.008
        mat = rng.choice(["steel", "oxide", "brass", "nylon"])
        dens = 1150 if mat == "nylon" else 7800
        a = (np.arange(n)[:, None] + [0.0, 0.2, 0.45, 0.65]) * 2 * np.pi / n
        r = np.array([R, R + th, R + th, R])
        outline = np.stack([r * np.cos(a), r * np.sin(a)], -1).reshape(-1, 2)
        g = [dict(type=GEOM.mjGEOM_MESH, meshname=b.mesh(*_extrude(outline, hz)), material=mat, density=dens),
             _cyl(R * 0.35, hz * 1.6, material=mat, density=dens),
             _vis(_cyl(R * 0.16, hz * 1.6 + 0.0006, material="dark"))]
        return g, np.array([R + th, R + th, hz * 1.6]), _quat_flat(rng, 0.2)

    def bearing():
        R, hz = rng.uniform(0.02, 0.042), rng.uniform(0.007, 0.013)
        g = [_cyl(R, hz, material="chrome", density=7800),
             _vis(_cyl(R * 0.84, hz + 0.0004, material="seal")),
             _vis(_cyl(R * 0.5, hz + 0.0008, material="chrome")),
             _vis(_cyl(R * 0.36, hz + 0.0012, material="dark"))]
        return g, np.array([R, R, hz]), _quat_flat(rng, 0.3) if rng.random() < 0.6 else _quat_side(rng)

    def flange():
        R, hz = rng.uniform(0.04, 0.065), rng.uniform(0.005, 0.008)
        mat = rng.choice(["machined", "zinc", "galv"])
        g = [_cyl(R, hz, material=mat, density=7800),
             _cyl(R * 0.48, 0.018, pos=(0, 0, hz + 0.018), material=mat, density=7800),
             _vis(_cyl(R * 0.3, hz + 0.0366, material="dark"))]
        holes = int(rng.choice([4, 6, 8]))
        for k in range(holes):
            a = 2 * np.pi * k / holes
            g.append(_vis(_cyl(R * 0.09, hz + 0.0006, pos=(np.cos(a) * R * 0.75, np.sin(a) * R * 0.75, 0),
                               material="dark")))
        return g, np.array([R, R, hz + 0.036]), _quat_flat(rng, 0.3)

    def pulley():
        R, w = rng.uniform(0.035, 0.06), rng.uniform(0.015, 0.025)
        mat = rng.choice(["iron", "blue", "steel"])
        g = [_cyl(R, 0.004, pos=(0, 0, w), material=mat, density=7200),
             _cyl(R, 0.004, pos=(0, 0, -w), material=mat, density=7200),
             _cyl(R * 0.7, w, material=mat, density=7200),
             _vis(_cyl(R * 0.22, w + 0.0046, material="dark"))]
        return g, np.array([R, R, w + 0.004]), _quat_flat(rng, 0.3) if rng.random() < 0.5 else _quat_side(rng)

    def bolt():
        r, L = rng.uniform(0.006, 0.01), rng.uniform(0.05, 0.11)
        mat = rng.choice(["zinc", "oxide", "steel"])
        g = [dict(type=GEOM.mjGEOM_MESH, meshname=b.mesh(_prism(r * 1.8, r * 0.7)), pos=[0, 0, L / 2 + r * 0.7],
                  material=mat, density=7800),
             _cyl(r, L / 2, material=mat, density=7800)]
        return g, np.array([r * 1.8, r * 1.8, L / 2 + r * 0.7]) + [0, 0, r * 0.7], _quat_side(rng)

    def nut():
        r, hz = rng.uniform(0.012, 0.02), rng.uniform(0.006, 0.01)
        mat = rng.choice(["zinc", "oxide", "steel"])
        g = [dict(type=GEOM.mjGEOM_MESH, meshname=b.mesh(_prism(r, hz)), material=mat, density=7800),
             _vis(_cyl(r * 0.5, hz + 0.0006, material="dark"))]
        return g, np.array([r, r, hz]), _quat_flat(rng, 0.2)

    def shaft():
        r, L = rng.uniform(0.01, 0.02), rng.uniform(0.07, 0.12)
        r2, L2 = r * rng.uniform(0.6, 0.8), rng.uniform(0.02, 0.05)
        g = [_cyl(r, L, material="machined", density=7800),
             _cyl(r2, L2 / 2, pos=(0, 0, L + L2 / 2), material="machined", density=7800),
             _vis(_box([r * 0.25, 0.0012, L * 0.4], pos=(0, r - 0.001, 0), material="dark"))]
        return g, np.array([r, r, (2 * L + L2) / 2]) + [0, 0, L2 / 2], _quat_side(rng)

    catalog = dict(chuck=chuck, gear=gear, bearing=bearing, flange=flange, pulley=pulley, bolt=bolt, nut=nut,
                   shaft=shaft)
    lx, ly = rng.uniform(0.5, 0.6), rng.uniform(0.36, 0.42)
    height = rng.uniform(0.14, 0.2)
    if rng.random() < 0.6:
        z0 = 0.03
        wire, pitch = 0.0025, 0.025
        hide = dict(contype=1, conaffinity=1, group=HIDDEN_COLLIDER, rgba=[0, 0, 0, 0])
        b.static_box((0, 0, z0 + 2 * wire), (lx / 2 + wire, ly / 2 + wire, 2 * wire), **hide)
        rect = [(-lx / 2, -ly / 2), (lx / 2, -ly / 2), (lx / 2, ly / 2), (-lx / 2, ly / 2)]
        b.walls(rect, z0, height, 0.02, **hide)
        bars = [((x, -ly / 2, z0 + wire), (x, ly / 2, z0 + wire)) for x in np.arange(-lx / 2, lx / 2 + 1e-6, pitch)]
        bars += [((-lx / 2, y, z0 + 3 * wire), (lx / 2, y, z0 + 3 * wire))
                 for y in np.arange(-ly / 2, ly / 2 + 1e-6, pitch)]
        outline = np.array([*rect, rect[0]])
        perimeter = np.concatenate([np.linspace(p, q, max(2, round(np.linalg.norm(q - p) / pitch)), endpoint=False)
                                    for p, q in zip(outline[:-1], outline[1:], strict=True)])
        bars += [((x, y, z0), (x, y, z0 + height)) for x, y in perimeter]
        bars += [((*p, z), (*q, z)) for z in np.linspace(z0 + 0.04, z0 + height, 4)
                 for p, q in zip(outline[:-1], outline[1:], strict=True)]
        b.static(dict(type=GEOM.mjGEOM_MESH, meshname=b.mesh(*_bars(bars, wire)), material="wire", contype=0,
                      conaffinity=0))
        for x in (-lx / 2 + 0.03, lx / 2 - 0.03):
            for y in (-ly / 2 + 0.03, ly / 2 - 0.03):
                b.static(_rod((x, y, 0), (x, y, z0), 0.006, False, material="wire"))
        floor = z0 + 4 * wire
    else:
        floor = b.open_box((0, 0, 0), (lx, ly), 0.004, height, "galv", lip=0.01)
    ws = Workspace(-lx / 2, lx / 2, -ly / 2, ly / 2, floor)
    b.drop(ws, _fill(rng, catalog, _pick_kinds(rng, catalog, (4, 8)), int(rng.integers(16, 24))), floor + 0.004)

    for x, y in ((-0.35, -0.3), (0.35, 0.3)):
        b.light((x, y, 1.9), color=COOL, diffuse=0.38, shadow=x < 0, cutoff=50)
    b.camera(orbit((0, 0, floor), 1.0, rng.uniform(10, 24), rng.uniform(-60, 60)), ws, rim=floor + height)
    return b.build(ws, "Machine-parts basket")


def produce_crate(rng: np.random.Generator) -> Scene:
    """A slatted wooden crate of fruit and vegetables on a conveyor in daylight."""
    b = CellBuilder(rng, floor=(textures.rubber(rng, (40, 40, 42), 256), 2.0), ambient=0.34, headlight=0.25)
    b.material("crate", textures.wood(rng, 256, (200, 170, 120), planks=1), specular=0.05)
    skins: dict[str, list[str]] = {}
    for kind in ("apple", "orange", "lemon", "potato", "onion"):
        skins[kind] = [b.material(f"{kind}{i}", textures.fruit(rng, kind), specular=0.4 if kind == "apple" else 0.15,
                                  shininess=0.6 if kind == "apple" else 0.3) for i in range(2)]
    b.material("stem", rgba=(0.3, 0.22, 0.12, 1), specular=0.05)
    b.material("rail", textures.brushed_metal(rng, tint=(160, 164, 170)), specular=0.6, shininess=0.7)

    def round_fruit(kind, r, squash=(1.0, 1.0, 1.0), stem=False):
        size = np.array(squash) * r * rng.uniform([0.94, 0.94, 0.9], [1.06, 1.06, 1.0])
        g = [dict(type=GEOM.mjGEOM_ELLIPSOID, size=list(size), material=rng.choice(skins[kind]), density=850,
                  friction=[0.9, 0.03, 0.02])]
        if stem:
            g.append(_vis(_rod((0, 0, size[2] * 0.85), (0.003, 0, size[2] * 1.15), 0.0025, material="stem")))
        return g, size + [0, 0, 0.005 if stem else 0], _quat_random(rng)

    catalog = {
        "apple": lambda: round_fruit("apple", rng.uniform(0.034, 0.042), (1, 1, 0.9), True),
        "orange": lambda: round_fruit("orange", rng.uniform(0.036, 0.044)),
        "lemon": lambda: round_fruit("lemon", rng.uniform(0.028, 0.032), (1, 1, 1.35)),
        "potato": lambda: round_fruit("potato", rng.uniform(0.03, 0.04), (1.5, 1.05, 0.85)),
        "onion": lambda: round_fruit("onion", rng.uniform(0.032, 0.04), (1, 1, 0.92), True),
    }
    lx, ly, height = rng.uniform(0.46, 0.54), rng.uniform(0.3, 0.36), rng.uniform(0.14, 0.18)
    z0, t = 0.0, 0.012
    hide = dict(contype=1, conaffinity=1, group=HIDDEN_COLLIDER, rgba=[0, 0, 0, 0])
    b.static_box((0, 0, z0 + t / 2), (lx / 2 + t, ly / 2 + t, t / 2), **hide)
    rect = [(-lx / 2, -ly / 2), (lx / 2, -ly / 2), (lx / 2, ly / 2), (-lx / 2, ly / 2)]
    b.walls(rect, z0 + t, height, t, **hide)
    slat = dict(contype=0, conaffinity=0, material="crate")
    for y in np.linspace(-ly / 2 + 0.03, ly / 2 - 0.03, 5):
        b.static_box((0, y, z0 + t / 2), (lx / 2 + t, 0.026, t / 2), **slat)
    for k in range(3):
        z = z0 + t + height * (0.17 + 0.33 * k)
        for s in (-1, 1):
            b.static_box((0, s * (ly / 2 + t / 2), z), (lx / 2 + t, t / 2, height * 0.13), **slat)
            b.static_box((s * (lx / 2 + t / 2), 0, z), (t / 2, ly / 2, height * 0.13), **slat)
    for sx in (-1, 1):
        for sy in (-1, 1):
            post = (t + height) / 2
            b.static_box((sx * (lx / 2 + t), sy * (ly / 2 + t), z0 + post), (0.014, 0.014, post), **slat)
    for y in (-0.42, 0.42):
        b.static_box((0, y, 0.04), (2.0, 0.02, 0.04), "rail")
    floor = z0 + t
    ws = Workspace(-lx / 2, lx / 2, -ly / 2, ly / 2, floor)
    b.drop(ws, _fill(rng, catalog, _pick_kinds(rng, catalog, (1, 4)), int(rng.integers(16, 24))), floor + 0.004)

    b.light((rng.uniform(-1, 1), -0.6, 2.8), color=SUN, diffuse=0.55, cutoff=30)
    b.light((0.0, 1.2, 2.0), shadow=False, diffuse=0.3, color=SKY)
    b.camera(orbit((0, 0, floor), 1.0, rng.uniform(0, 14), rng.uniform(-40, 40)), ws, rim=floor + height)
    return b.build(ws, "Produce crate")


SCENARIOS: dict[str, Callable[[np.random.Generator], Scene]] = {
    "bin-mixed": bin_mixed,
    "tote-cans": tote_cans,
    "depal": depal,
    "parcels": parcels,
    "tool-drawer": tool_drawer,
    "machine-parts": machine_parts,
    "produce-crate": produce_crate,
}


def build(name: str, seed: int = 0) -> Scene:
    return SCENARIOS[name](np.random.default_rng(seed))
