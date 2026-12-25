"""Virtual bin picking: pick from RGB-D, imagine the scene after the pick, check it against physics."""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
