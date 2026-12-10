"""Blindly remeasure a simulated target if a contact-sheet label misses its visible USD surface."""
from copy import deepcopy
import json

import cv2
import numpy as np

from r2s_newton.contract import digest
from . import provider
from .native_silhouette import triangles, visible_pixels


def inside(observation, extent, size):
    if observation is None:
        return False
    x, y = np.asarray(observation) * size
    x0, y0, x1, y1 = extent
    return x0-2 <= x <= x1+2 and y0-2 <= y <= y1+2


def check(folder, output, questions, measured, source, usage_root, number):
    receipt = output / "source/surface-print.json"
    if not receipt.is_file():
        return measured, []
    target = json.loads(receipt.read_text())["asset"]
    log = folder / "blind-native-locations.json"
    if not log.exists() and (folder / "comparison.json").exists():
        return measured, []
    key = digest([json.loads((output/"physics.json").read_text())["compiled_key"], questions, measured])
    record = json.loads(log.read_text()) if log.is_file() else {}
    if record.get("input") != key:
        record = {"input":key, "checked":{}}
    size = np.array([source["width"], source["height"]])
    result = deepcopy(measured)
    challenges = []
    for question, row in zip(questions, result["rows"], strict=True):
        if row["body"] != target:
            continue
        frame = row["frame"]
        meshes = None
        for view in question["views"]:
            name = view["view"]
            if name not in ("exterior_1_left", "exterior_2_left"):
                continue
            identifier = f"{frame}/{name}"
            entry = record["checked"].get(identifier)
            if entry is None:
                if meshes is None:
                    meshes = triangles(output, target, frame)
                visible = visible_pixels(*meshes, name, *size)
                entry = {"visible":visible}
                original = row["views"][name]
                if (visible and visible["pixels"] >= 16 and
                        not inside(original["center"], visible["bounds_xyxy"], size)):
                    capture = cv2.VideoCapture(str(output/(name+".mp4")))
                    try:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        ok, pixels = capture.read()
                    finally:
                        capture.release()
                    if not ok:
                        raise ValueError("Cannot decode the native localization frame")
                    encoded, data = cv2.imencode(".png", pixels)
                    if not encoded:
                        raise ValueError("Cannot encode the native localization frame")
                    prompt = (f"Inspect this single unmarked simulated image at frame {frame}, view {name}. "
                              f"Locate the visible silhouette centroid of {target} and the "
                              f"{view['pinch_side']} gripper pinch if requested and visible. Use normalized coordinates "
                              "in the whole image, x from left, y from top. Return {center:[u,v]|null, "
                              "pinch:[u,v]|null}. Use null for a hidden or unidentified point.")
                    corrected = provider.request(usage_root, "oracle", prompt, {name:data.tobytes()}, round_index=number)
                    for field in ("center", "pinch"):
                        if corrected[field] is not None:
                            pt = np.asarray(corrected[field], dtype=float)
                            if pt.shape != (2,) or not np.isfinite(pt).all() or np.any((pt<0)|(pt>1)):
                                raise ValueError("Invalid single-frame native localization")
                    entry.update(original=original.copy(), independent_observation=corrected)
                record["checked"][identifier] = entry
                provider.save(log, record)
            if "independent_observation" in entry:
                second = entry["independent_observation"]
                confirmed = inside(second["center"], entry["visible"]["bounds_xyxy"], size)
                row["views"][name] = {"center":second["center"] if confirmed else None,
                                      "pinch":second["pinch"] if confirmed and view["pinch_side"] else None}
                challenges.append(dict(frame=frame, view=name, asset=target, confirmed=bool(confirmed), **entry))
    return result, challenges
