"""OpenUSD compilation, Newton simulation and replay verification."""

import os

VERSION = "1.1.0"
IMAGE = os.environ.get("R2S_NEWTON_IMAGE", "real2sim-newton:6.0.1")
