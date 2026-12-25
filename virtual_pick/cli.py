"""virtual-pick command line."""

import argparse
import json
import time
from pathlib import Path

from .scenes import SCENARIOS


def _scenario(name: str) -> str:
    if name not in SCENARIOS:
        raise argparse.ArgumentTypeError(f"unknown scenario {name!r} (choose from {', '.join(SCENARIOS)})")
    return name


def _pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--segmenter", default="sam2", choices=["sam2", "depth", "oracle"],
                   help="target mask: SAM 2.1 prompted at the grasp point, depth region growing, or sim ground truth")
    p.add_argument("--inpainter", default="lama", choices=["objectclear", "lama", "migan", "telea"])
    p.add_argument("--depth", default="anything", choices=["anything", "telea"],
                   help="depth behind the object: Depth Anything V2 aligned to the sensor, or classical fill")


def _run(a) -> None:
    from . import viz
    from .episode import Mode, Pipeline, run_episode

    if a.segmenter == "oracle" and a.mode == "open":
        raise SystemExit("--segmenter oracle needs simulator labels, which imagined frames lack: use -m closed")
    pipeline = Pipeline.create(a.segmenter, a.inpainter, a.depth)
    for name in a.scenario or list(SCENARIOS):
        t = time.time()
        ep = run_episode(name, a.seed, pipeline, steps=a.steps, mode=Mode(a.mode))
        out = Path(a.out) / f"{name}-{a.mode}-s{a.seed}"
        viz.save_episode(ep, out, gif=not a.no_gif)
        (out / "episode.json").write_text(json.dumps(ep.summary(), indent=2))
        print(f"{name}: {len(ep.steps)} picks in {time.time() - t:.1f}s -> {out}")
        for s in ep.steps:
            print("  " + "  ".join(f"{k}={v:.3g}" for k, v in s.metrics.items()))


def _bench(a) -> None:
    from .bench import run_bench

    run_bench(a.scenario or list(SCENARIOS), seeds=range(a.first_seed, a.first_seed + a.seeds), steps=a.steps,
              out=Path(a.out))


def _view(a) -> None:
    import mujoco.viewer

    from . import scenes
    from .sim import Cell

    with Cell(scenes.build(a.scenario, a.seed)) as cell:
        cell.settle()
        mujoco.viewer.launch(cell.model, cell.data)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="vpick", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run picking episodes and write images, a GIF and metrics")
    r.add_argument("scenario", nargs="*", type=_scenario, help=f"{', '.join(SCENARIOS)} (default: all)")
    r.add_argument("-s", "--seed", type=int, default=0)
    r.add_argument("-n", "--steps", type=int, help="picks per episode (default: until the cell is empty)")
    r.add_argument("-m", "--mode", default="closed", choices=["closed", "open"],
                   help="closed: re-observe every pick; open: plan on imagined frames only, sim replays the picks")
    r.add_argument("-o", "--out", default="out")
    r.add_argument("--no-gif", action="store_true")
    _pipeline_args(r)
    r.set_defaults(func=_run)

    b = sub.add_parser("bench", help="compare segmenters and inpainters against simulation over many seeds")
    b.add_argument("scenario", nargs="*", type=_scenario, help=f"{', '.join(SCENARIOS)} (default: all)")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--first-seed", type=int, default=100, help="seeds 0-11 were used during development (default: 100)")
    b.add_argument("-n", "--steps", type=int, default=3)
    b.add_argument("-o", "--out", default="out/bench")
    b.set_defaults(func=_bench)

    v = sub.add_parser("view", help="open a settled scene in the MuJoCo viewer")
    v.add_argument("scenario", choices=list(SCENARIOS))
    v.add_argument("-s", "--seed", type=int, default=0)
    v.set_defaults(func=_view)

    sub.add_parser("scenarios", help="list scenarios").set_defaults(
        func=lambda a: print("\n".join(f"{k:14s} {f.__doc__}" for k, f in SCENARIOS.items())))

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
