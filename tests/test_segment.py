import numpy as np

from virtual_pick.segment import best_proposal, keep_component


def box(y0, y1, x0, x1, shape=(100, 100)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_whole_object_beats_label_and_background():
    patch = box(20, 60, 20, 60)
    masks = np.stack([box(30, 36, 25, 45), box(18, 64, 18, 62), box(0, 100, 0, 100)])
    assert best_proposal(masks, patch, (30, 32)) == 1


def test_proposals_scored_on_the_component_at_the_pixel():
    patch = box(20, 60, 20, 60)
    split = box(20, 60, 20, 60) | box(80, 95, 80, 95)
    masks = np.stack([box(20, 40, 20, 60), split, box(0, 100, 0, 100)])
    assert best_proposal(masks, patch, (30, 30)) == 1


def test_no_overlap_means_fallback():
    patch = box(20, 60, 20, 60)
    masks = np.stack([box(70, 80, 70, 80)] * 3)
    assert best_proposal(masks, patch, (30, 30)) is None


def test_keep_component_drops_other_blobs():
    m = box(10, 20, 10, 20) | box(50, 60, 50, 60)
    assert keep_component(m, (15, 15)).sum() == 100
    assert not keep_component(m, (90, 90)).any()
