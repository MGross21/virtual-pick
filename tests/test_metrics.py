import numpy as np

from virtual_pick import metrics
from virtual_pick.models.inpaint import Telea, square_window


def test_identical_images_score_perfectly():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    assert metrics.psnr(img, img, mask) > 90
    assert metrics.ssim(img, img, mask) == 1.0


def test_masked_metrics_ignore_outside():
    a = np.zeros((32, 32, 3), np.uint8)
    b = a.copy()
    b[:, :16] = 255
    mask = np.zeros((32, 32), bool)
    mask[:, 20:] = True
    assert metrics.psnr(a, b, mask) > 90


def test_depth_mae_on_given_pixels():
    p = np.full((4, 4), 1.0, np.float32)
    t = np.full((4, 4), 1.01, np.float32)
    t[0] = 0
    assert np.isclose(metrics.depth_mae_mm(p, t, t > 0), 10.0, atol=1e-3)
    assert np.isnan(metrics.depth_mae_mm(p, t, np.zeros((4, 4), bool)))


def test_iou():
    a = np.zeros((10, 10), bool)
    b = a.copy()
    a[:5] = True
    b[:, :5] = True
    assert np.isclose(metrics.iou(a, b), 25 / 75)


def test_square_window_stays_inside():
    hole = np.zeros((100, 200), bool)
    hole[90:99, 190:199] = True
    ys, xs = square_window(hole, 3.0, 64)
    assert ys.stop <= 100 and xs.stop <= 200 and ys.stop - ys.start == xs.stop - xs.start >= 64
    assert hole[ys, xs].sum() == hole.sum()


def test_telea_fills_only_the_hole():
    img = np.full((48, 48, 3), 120, np.uint8)
    img[20:28, 20:28] = 0
    hole = img[..., 0] == 0
    out = Telea()(img, hole)
    assert np.array_equal(out[~hole], img[~hole]) and out[hole].min() > 100


def test_halo_spares_nearer_neighbours():
    from virtual_pick.predict import VirtualPicker

    depth = np.full((60, 60), 1.0, np.float32)  # floor
    depth[20:40, 20:30] = 0.9  # picked object
    depth[20:40, 30:40] = 0.8  # taller neighbour touching it
    mask = depth == np.float32(0.9)
    hole = VirtualPicker(Telea(), halo_px=5).grow(mask, depth)
    assert hole[mask].all()
    assert not hole[depth == np.float32(0.8)].any()
    assert hole[30, 17]  # floor beside the object is in the halo
