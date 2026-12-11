"""Quality contract shared by the SpatialRT baker and observation consumers."""
from pathlib import Path

import numpy as np

PROBE_SPACING_M = 0.025


def capsule_issue(path, compiled_key):
    if not Path(path).is_file():
        return "missing RGB-D capsule"
    with np.load(path, allow_pickle=False) as capsule:
        if str(capsule["compiled_key"]) != compiled_key:
            return "capsule belongs to another compiled scene"
        spacing = float(capsule.get("probe_spacing_m", np.nan))
        if not 0 < spacing <= PROBE_SPACING_M:
            return "unknown or coarse probe spacing; rebake using the current default"
    return None


def recording_key(evidence):
    from .contract import read_json
    recording = evidence / "recording.json"
    if recording.is_file():
        return read_json(recording)["scene_key"]
    return read_json(evidence / "solver-metrics.json")["compiled_key"]


def recording_stage(evidence):
    return evidence / ("source/scene.usda" if (evidence / "recording.json").is_file() else "assembly.usda")
