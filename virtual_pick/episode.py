"""Multi-step virtual picking episodes, each pick executed in simulation as ground truth."""

import warnings
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from . import metrics, scenes
from .planner import Pick, PlannerConfig, plan
from .predict import Prediction, VirtualPicker
from .scenes import Workspace
from .segment import Segmenter
from .sim import Cell, Frame


class Mode(StrEnum):
    OPEN = "open"  # plan on imagined frames only; scored against the simulator after physics settles
    CLOSED = "closed"  # plan on every new simulated frame; scored against the instant reveal


@dataclass
class Step:
    index: int
    source: Frame  # what the planner looked at
    pick: Pick
    mask: np.ndarray
    part: int  # simulated part removed, -1 = the pick missed every part
    target: np.ndarray  # (H, W) bool, visible pixels of that part before removal (simulator truth)
    predicted: Prediction
    revealed: Frame  # simulator right after removal, before anything moves (noise-free)
    settled: Frame  # simulator after physics settles (noise-free); equals `revealed` when the pick missed
    metrics: dict[str, float]
    settle_rgb: list[np.ndarray] = field(default_factory=list, repr=False)


@dataclass
class Episode:
    scenario: str
    seed: int
    mode: Mode
    title: str
    workspace: Workspace
    initial: Frame
    steps: list[Step]

    def summary(self) -> dict:
        return {"scenario": self.scenario, "seed": self.seed, "mode": str(self.mode), "title": self.title,
                "steps": [{"index": s.index, "part": s.part, "pick": s.pick.summary(),
                           **{k: round(v, 4) for k, v in s.metrics.items()}} for s in self.steps]}


@dataclass
class Pipeline:
    segmenter: Segmenter
    picker: VirtualPicker
    planner: PlannerConfig = field(default_factory=PlannerConfig)

    @classmethod
    def create(cls, segmenter: str = "sam2", inpainter: str = "lama", depth: str = "anything",
               planner: PlannerConfig = PlannerConfig()) -> "Pipeline":
        from .models.depth import DepthAnything
        from .models.inpaint import INPAINTERS
        from .segment import SEGMENTERS

        depth_model = DepthAnything() if depth == "anything" else None
        return cls(SEGMENTERS[segmenter](planner), VirtualPicker(INPAINTERS[inpainter](), depth_model), planner)


def _target_part(instance: np.ndarray, pick: Pick, mask: np.ndarray) -> int:
    """Part under the suction cup; else the part covering most of the mask; -1 if none."""
    u, v = pick.pixel
    if instance[v, u] >= 0:
        return int(instance[v, u])
    ids, counts = np.unique(instance[mask & (instance >= 0)], return_counts=True)
    return int(ids[np.argmax(counts)]) if ids.size else -1


def _settle(cell: Cell, max_time: float, frames: list[np.ndarray] | None = None) -> None:
    on_frame = (lambda: frames.append(cell.render_rgb())) if frames is not None else None
    if not cell.settle(max_time=max_time, on_frame=on_frame) and (speed := cell.max_speed()) > 0.5:
        warnings.warn(f"parts still moving at {speed:.1f} m/s after {max_time:.1f} s", stacklevel=3)


def _execute(cell: Cell, part: int, record: bool, settle_time: float):
    """Remove `part` and let physics act: (revealed, settled, settle frames, max displacement of the rest in mm)."""
    cell.remove(part)
    revealed = cell.observe(noisy=False)
    before = cell.part_positions()
    frames: list[np.ndarray] = []
    _settle(cell, settle_time, frames if record else None)
    moved = np.linalg.norm(cell.part_positions() - before, axis=1)[cell.present]
    return revealed, cell.observe(noisy=False), frames, float(moved.max() * 1000) if moved.size else 0.0


def _next_pick_agrees(pipeline: Pipeline, ws: Workspace, nxt: Frame, settled: Frame, pred: Prediction,
                      revealed: Frame) -> float:
    """1 if the planner picks the same part from the imagined frame as from the next real frame."""
    a = plan(nxt.depth, nxt.camera, ws, pipeline.planner)
    b = plan(pred.depth, nxt.camera, ws, pipeline.planner)
    if a is None or b is None:
        return float("nan")
    pa, pb = settled.instance[a.pixel[1], a.pixel[0]], revealed.instance[b.pixel[1], b.pixel[0]]
    return float(pa == pb and pa >= 0)


def run_episode(scenario: str, seed: int, pipeline: Pipeline, steps: int | None = None, mode: Mode = Mode.CLOSED,
                record: bool = True, settle_time: float = 3.0, max_misses: int = 3) -> Episode:
    """Pick `steps` times, or until the cell is empty when `steps` is None.

    Open: the planner sees one real snapshot, then only its own imagined frames; each step
    is scored on everything imagined so far against the settled simulator. Closed: the planner re-observes the
    simulator every pick; each step is scored on its hole against the simulator right after removal."""
    scene = scenes.build(scenario, seed)
    ws = scene.workspace
    with Cell(scene, seed=seed) as cell:
        _settle(cell, 6.0)
        initial = source = cell.observe()
        imagined_hole = np.zeros(initial.depth.shape, bool)
        out: list[Step] = []
        misses = 0
        limit = steps if steps is not None else int(1.5 * len(scene.parts))
        for k in range(limit):
            if not cell.present.any() or misses >= max_misses:
                break
            seen = source
            pick = plan(seen.depth, seen.camera, ws, pipeline.planner)
            if pick is None:
                break
            mask = pipeline.segmenter(seen, pick, ws)
            pred = pipeline.picker(seen.rgb, seen.depth, mask)
            truth = cell.observe(noisy=False)
            part = _target_part(truth.instance, pick, mask)
            target = truth.instance == part if part >= 0 else np.zeros_like(mask)
            misses = misses + 1 if part < 0 else 0
            m: dict[str, float] = {"seg_fallback": float(getattr(pipeline.segmenter, "last_fallback", False))}
            if part >= 0:
                m["seg_iou"] = metrics.iou(mask, target)
                revealed, settled, frames, m["disturbance_mm"] = _execute(cell, part, record, settle_time)
            else:
                revealed = settled = truth
                frames = []

            if mode is Mode.CLOSED:
                if part < 0:
                    out.append(Step(k, seen, pick, mask, part, target, pred, revealed, settled, m, frames))
                    break  # nothing changed in the cell, the same pick would repeat
                m |= metrics.compare(pred.rgb, pred.depth, revealed.rgb, revealed.depth, pred.hole)
                nxt = cell.observe()
                m["next_pick_agree"] = _next_pick_agrees(pipeline, ws, nxt, settled, pred, revealed)
                source = nxt
            else:
                imagined_hole |= pred.hole
                m |= metrics.compare(pred.rgb, pred.depth, settled.rgb, settled.depth, imagined_hole)
                source = Frame(pred.rgb, pred.depth, seen.camera)
            out.append(Step(k, seen, pick, mask, part, target, pred, revealed, settled, m, frames))
    return Episode(scenario, seed, mode, scene.title, ws, initial, out)
