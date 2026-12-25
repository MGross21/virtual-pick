"""MuJoCo pick cell: settle parts, render RGB-D with instance ids, remove a picked part."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from .camera import Camera, DepthNoise
from .scenes import CAMERA, Scene

HIDDEN_GROUP = 5
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass
class Frame:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 meters along the optical axis, 0 = no return
    camera: Camera
    instance: np.ndarray | None = None  # (H, W) int32 part index, -1 = background; None for imagined frames


class Cell:
    def __init__(self, scene: Scene, width: int = 640, height: int = 480, noise: DepthNoise | None = DepthNoise(),
                 seed: int = 0):
        self.scene = scene
        self.model = scene.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        samples, self.model.vis.quality.offsamples = self.model.vis.quality.offsamples, 0
        self.labeler = mujoco.Renderer(self.model, height, width)  # no multisampling: ids are never blended
        self.model.vis.quality.offsamples = samples
        self.option = mujoco.MjvOption()
        self.option.geomgroup[HIDDEN_GROUP] = 0
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.part_body = np.array([m.body(n).id for n in scene.parts])
        self.part_dofs = m.jnt_dofadr[m.body_jntadr[self.part_body]][:, None] + np.arange(6)
        body_to_part = np.full(m.nbody, -1, np.int32)
        body_to_part[self.part_body] = np.arange(len(self.part_body))
        self.geom_to_part = np.append(body_to_part[m.geom_bodyid], -1)
        self.present = np.ones(len(self.part_body), bool)
        mujoco.mj_forward(m, self.data)

    def close(self):
        self.renderer.close()
        self.labeler.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def max_speed(self) -> float:
        live = self.part_dofs[self.present].ravel()
        return float(np.abs(self.data.qvel[live]).max()) if live.size else 0.0

    def settle(self, max_time: float = 6.0, tol: float = 0.05, hold: float = 0.25,
               on_frame: Callable[[], None] | None = None, frame_dt: float = 1 / 30) -> bool:
        """Step until all parts stay slower than `tol` (m/s, rad/s) for `hold` seconds; False if `max_time` ran out."""
        m, d = self.model, self.data
        t0, calm, next_frame = d.time, 0.0, d.time
        while d.time - t0 < max_time:
            mujoco.mj_step(m, d)
            calm = calm + m.opt.timestep if self.max_speed() < tol else 0.0
            if on_frame is not None and d.time >= next_frame:
                on_frame()
                next_frame += frame_dt
            if calm >= hold:
                return True
        return False

    def camera(self) -> Camera:
        cam = self.model.camera(CAMERA)
        rot = self.data.cam_xmat[cam.id].reshape(3, 3) @ _MJ_TO_CV
        return Camera.from_fovy(float(cam.fovy[0]), self.renderer.width, self.renderer.height, rot,
                                self.data.cam_xpos[cam.id].copy())

    def render_rgb(self) -> np.ndarray:
        r = self.renderer
        r.update_scene(self.data, CAMERA, self.option)
        return r.render().copy()

    def observe(self, noisy: bool = True) -> Frame:
        r = self.renderer
        rgb = self.render_rgb()
        r.enable_depth_rendering()
        r.update_scene(self.data, CAMERA, self.option)
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        lab = self.labeler
        lab.enable_segmentation_rendering()
        lab.update_scene(self.data, CAMERA, self.option)
        seg = lab.render()
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        instance = self.geom_to_part[geom]
        if noisy and self.noise is not None:
            depth = self.noise.apply(depth, self.rng)
        return Frame(rgb, depth, self.camera(), instance)

    def remove(self, part: int):
        """Take a part out of the cell: hidden, collision-free, parked far away and frozen by heavy joint damping."""
        m, d = self.model, self.data
        body = self.part_body[part]
        geoms = np.flatnonzero(m.geom_bodyid == body)
        m.geom_contype[geoms] = 0
        m.geom_conaffinity[geoms] = 0
        m.geom_group[geoms] = HIDDEN_GROUP
        m.dof_damping[self.part_dofs[part]] = 1e6
        qadr = m.jnt_qposadr[m.body_jntadr[body]]
        d.qpos[qadr : qadr + 3] = [50.0 + 2 * part, 50.0, 1.0]
        d.qvel[self.part_dofs[part]] = 0.0
        self.present[part] = False
        mujoco.mj_forward(m, d)

    def part_positions(self) -> np.ndarray:
        return self.data.xpos[self.part_body].copy()
