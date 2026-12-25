<div align="center">

<img src="docs/media/logo.svg" alt="Virtual Pick" width="450">

Pick from a bin, imagine the scene after the pick, check it against physics.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-56708a?style=flat-square&labelColor=3d434a&color=56708a&logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/sim-MuJoCo-56708a?style=flat-square&labelColor=3d434a&color=56708a)
![GPU optional](https://img.shields.io/badge/GPU-optional-56708a?style=flat-square&labelColor=3d434a&color=56708a&logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-56708a?style=flat-square&labelColor=3d434a&color=56708a)

</div>

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    A[MuJoCo scene] --> B[RGB-D snapshot]
    B --> C[pick + SAM 2.1 mask]
    C --> D[virtual pick<br><sub>ObjectClear + Depth Anything</sub>]
    C --> E[ground truth<br><sub>simulator removes the part</sub>]
    D -.-> F((compare))
    E -.-> F
    E -->|next pick| B
```

| Scenario | Virtual pick · ground truth |
|:---:|:---:|
| Mixed-SKU bin | <img src="docs/media/bin-mixed.gif" width="640"> |
| Tote of cans | <img src="docs/media/tote-cans.gif" width="640"> |
| Depalletizing | <img src="docs/media/depal.gif" width="640"> |
| Parcel induction | <img src="docs/media/parcels.gif" width="640"> |
| Tool drawer | <img src="docs/media/tool-drawer.gif" width="640"> |
| Machine parts | <img src="docs/media/machine-parts.gif" width="640"> |
| Produce crate | <img src="docs/media/produce-crate.gif" width="640"> |

## Quick start

```bash
uv sync                      # add --extra gpu for CUDA
uv run vpick run bin-mixed   # pick the bin empty -> out/
```

```bash
uv run vpick run             # every scenario
uv run vpick bench           # score against the simulator
uv run vpick view parcels    # open a scene in the MuJoCo viewer
```

The GIFs use ObjectClear, which needs PyTorch and an NVIDIA GPU with ~6 GB:

```bash
uv sync --extra gpu --extra diffusion
VPICK_DEVICE=cpu uv run vpick run --inpainter objectclear   # SAM + depth on CPU, GPU left to ObjectClear
```

Models download on first use and run locally. ObjectClear's weights and code are non-commercial (S-Lab License 1.0).
