import numpy as np
import pytest

from virtual_pick.camera import Camera, DepthNoise
from virtual_pick.planner import PlannerConfig, plan, segment_surfaces, surface_normals
from virtual_pick.predict import align_inverse_depth
from virtual_pick.scenes import Workspace, look_at

DOWN = np.diag([1.0, -1.0, -1.0])  # OpenCV camera looking straight down, image x = world x, image y = world -y


def overhead(height=1.0, w=160, h=120) -> Camera:
    return Camera.from_fovy(60, w, h, DOWN, np.array([0.0, 0.0, height]))


def render_boxes(cam: Camera, boxes) -> np.ndarray:
    """Ray-cast depth of a floor at z=0 plus axis-aligned boxes (x0, x1, y0, y1, top)."""
    v, u = np.indices((cam.height, cam.width), dtype=float)
    rays = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones_like(u)], -1) @ cam.rotation.T
    t = (0 - cam.position[2]) / rays[..., 2]
    for x0, x1, y0, y1, top in boxes:
        tb = (top - cam.position[2]) / rays[..., 2]
        p = cam.position + rays * tb[..., None]
        hit = (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1)
        t = np.where(hit, np.minimum(t, tb), t)
    return t.astype(np.float32)  # rays have unit z in the camera frame, so t is depth along the optical axis


def test_project_inverts_backproject():
    cam = overhead()
    depth = np.full((cam.height, cam.width), 0.8, np.float32)
    pts = cam.backproject(depth)
    uv = cam.project(pts)
    v, u = np.indices(depth.shape)
    assert np.allclose(uv[..., 0], u, atol=1e-3) and np.allclose(uv[..., 1], v, atol=1e-3)
    assert np.allclose(pts[..., 2], 0.2, atol=1e-5)


def test_look_at_points_camera_at_target():
    xy = np.array(look_at((0.3, -0.2, 1.0), (0, 0, 0))).reshape(2, 3)
    fwd = -np.cross(xy[0], xy[1])  # MuJoCo cameras look along -z
    expected = -np.array([0.3, -0.2, 1.0]) / np.linalg.norm([0.3, -0.2, 1.0])
    assert np.allclose(fwd, expected)


def test_noise_drops_edges_and_keeps_scale():
    cam = overhead()
    depth = render_boxes(cam, [(-0.1, 0.1, -0.1, 0.1, 0.2)])
    noisy = DepthNoise().apply(depth, np.random.default_rng(0))
    valid = noisy > 0
    assert 0.9 < valid.mean() < 1.0
    assert abs(float(np.median(noisy[valid] - depth[valid]))) < 1e-3


def test_planner_picks_the_tallest_box():
    cam = overhead()
    ws = Workspace(-0.5, 0.5, -0.4, 0.4, 0.0)
    depth = render_boxes(cam, [(-0.3, -0.12, -0.1, 0.1, 0.1), (0.05, 0.25, -0.1, 0.1, 0.2)])
    pick = plan(depth, cam, ws)
    assert pick is not None
    assert 0.05 < pick.point[0] < 0.25 and pick.point[2] == pytest.approx(0.2, abs=5e-3)
    assert pick.normal[2] > 0.95


def test_seam_splits_touching_boxes():
    cam = overhead(w=320, h=240)
    gap = 0.01
    depth = render_boxes(cam, [(-0.2, -gap / 2, -0.1, 0.1, 0.2), (gap / 2, 0.2, -0.1, 0.1, 0.2)])
    pts = cam.backproject(depth)
    labels = segment_surfaces(depth, surface_normals(pts), pts[..., 2] > 0.1, PlannerConfig())
    u_left, u_right = cam.project(np.array([[-0.1, 0, 0.2], [0.1, 0, 0.2]])).astype(int)
    a, b = labels[u_left[1], u_left[0]], labels[u_right[1], u_right[0]]
    assert a > 0 and b > 0 and a != b


def test_align_inverse_depth_recovers_metric_depth():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.6, 1.2, (40, 40)).astype(np.float32)
    rel = 3.0 / depth - 0.5  # unknown affine of inverse depth
    est = align_inverse_depth(rel, depth, np.ones_like(depth, bool))
    assert np.allclose(est, depth, rtol=1e-4)


def test_planner_stays_on_the_top_layer():
    cam = overhead(w=320, h=240)
    ws = Workspace(-0.5, 0.5, -0.4, 0.4, 0.0)
    depth = render_boxes(cam, [(-0.2, 0.2, -0.15, 0.15, 0.15), (0.3, 0.38, 0.2, 0.28, 0.21)])
    assert plan(depth, cam, ws, PlannerConfig(top_band=1.0)).point[2] == pytest.approx(0.15, abs=5e-3)
    assert plan(depth, cam, ws).point[2] == pytest.approx(0.21, abs=5e-3)


def test_planner_falls_back_to_a_small_cup_for_small_parts():
    cam = overhead(w=320, h=240)
    ws = Workspace(-0.5, 0.5, -0.4, 0.4, 0.0)
    depth = render_boxes(cam, [(-0.04, 0.04, -0.04, 0.04, 0.03)])  # ~480 px top face
    assert plan(depth, cam, ws, PlannerConfig(min_area_px=1000)) is not None
