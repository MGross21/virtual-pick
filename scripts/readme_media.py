"""Build the README gallery: one closed-loop episode per scenario, picked empty -> docs/media/<scenario>.gif.

Run:  VPICK_DEVICE=cpu uv run --extra diffusion python scripts/readme_media.py [scenario ...]
"""

import sys
from pathlib import Path

from virtual_pick import viz
from virtual_pick.episode import Mode, Pipeline, run_episode
from virtual_pick.scenes import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
SEEDS = {name: 0 for name in SCENARIOS} | {"tool-drawer": 5, "machine-parts": 3}


def main(names: list[str]):
    MEDIA.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline.create(inpainter="objectclear")
    for name in names or SEEDS:
        seed = SEEDS[name]
        ep = run_episode(name, seed, pipeline, mode=Mode.CLOSED)
        viz.save_gif(viz.episode_frames(ep), MEDIA / f"{name}.gif", width=720)
        print(f"{name}: {len(ep.steps)} picks, {(MEDIA / f'{name}.gif').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
