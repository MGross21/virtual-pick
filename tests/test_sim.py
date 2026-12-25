import numpy as np
import pytest

from virtual_pick import scenes


@pytest.mark.parametrize("name", list(scenes.SCENARIOS))
def test_scenarios_compile(name):
    scene = scenes.build(name, seed=3)
    model = scene.spec.compile()
    assert len(scene.parts) > 5
    assert all(model.body(p).id > 0 for p in scene.parts)


@pytest.fixture(scope="module")
def cell():
    from virtual_pick.sim import Cell

    try:
        c = Cell(scenes.build("tote-cans", seed=0))
    except Exception as e:  # no OpenGL context on this machine
        pytest.skip(f"rendering unavailable: {e}")
    c.settle(max_time=2.0)
    yield c
    c.close()


def test_observe_is_consistent(cell):
    f = cell.observe(noisy=False)
    assert f.rgb.shape == (480, 640, 3) and f.depth.shape == (480, 640)
    visible = set(np.unique(f.instance)) - {-1}
    assert visible and max(visible) < len(cell.scene.parts)
    # depth of visible parts back-projects inside the tote
    pts = f.camera.backproject(f.depth)[f.instance >= 0]
    ws = cell.scene.workspace
    assert np.all((pts[:, 0] > ws.xmin - 0.05) & (pts[:, 0] < ws.xmax + 0.05))


def test_remove_hides_part(cell):
    f = cell.observe(noisy=False)
    ids, counts = np.unique(f.instance[f.instance >= 0], return_counts=True)
    part = int(ids[np.argmax(counts)])
    cell.remove(part)
    g = cell.observe(noisy=False)
    assert not (g.instance == part).any()
    assert not cell.present[part]
