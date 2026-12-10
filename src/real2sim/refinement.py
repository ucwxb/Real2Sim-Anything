"""Refine caller-selected USD properties against synchronized reference and replay videos."""
import json
import math
from pathlib import Path
import shutil

import numpy as np
from pxr import Usd

from r2s_newton.workflows import provider
from r2s_newton.workflows.pipeline import sha
from r2s_newton.workflows.sources import sheet, video_info
from r2s_newton.contract import read_json


def parameter(stage, spec):
    attr = stage.GetAttributeAtPath(spec["attribute"])
    if not attr or attr.GetTimeSamples():
        raise ValueError(f"Expected an authored, static USD attribute at {spec['attribute']}")
    value = attr.Get()
    if value is None:
        raise ValueError(f"Missing value at {spec['attribute']}")
    values = np.atleast_1d(np.asarray(value, dtype=float))
    lo, hi = (np.asarray(spec[k], dtype=float) for k in ("min", "max"))
    if (values.ndim != 1 or values.size not in (1, 2, 3, 4) or lo.shape != values.shape
            or hi.shape != values.shape or not np.isfinite([lo, hi, values]).all()
            or np.any(lo > values) or np.any(values > hi)):
        raise ValueError("Supply a finite lower and upper bound for each scalar or vector component")
    return attr, values.tolist(), lo, hi


def layers(stage_dir, schema):
    stages, inventory = {}, {}
    for name, spec in schema.items():
        path = (stage_dir / spec["layer"]).resolve(strict=True)
        if not path.is_relative_to(stage_dir) or path.suffix not in (".usd", ".usda", ".usdc"):
            raise ValueError("An editable USD layer must be inside the supplied delivery")
        if path not in stages:
            stages[path] = Usd.Stage.Open(str(path))
        attr, values, lo, hi = parameter(stages[path], spec)
        inventory[name] = (attr, values, lo, hi)
    return stages, inventory


def validate_change(params, key, requested):
    if not isinstance(key, str) or key not in params:
        raise ValueError("The proposed parameter is outside the declared search space")
    attr, current, lo, hi = params[key]
    if not isinstance(requested, list) or any(type(n) not in (float, int) or not math.isfinite(n) for n in requested):
        raise ValueError("A proposal must contain finite numeric components")
    v = np.asarray(requested)
    if v.shape != lo.shape or np.any(v < lo) or np.any(v > hi) or np.array_equal(current, v):
        raise ValueError("The change must be distinct and inside the physical bounds")
    return attr, v


def change(stage_dir, schema, key, requested):
    stages, params = layers(stage_dir, schema)
    attr, v = validate_change(params, key, requested)
    original = attr.Get()
    value = float(v[0]) if isinstance(original, float) else type(original)(*requested)
    if not attr.Set(value) or not attr.GetStage().GetRootLayer().Save():
        raise ValueError("Cannot author the proposed USD change")


def refine(pipe, config, rounds):
    from .api import Pipeline, program
    if not 1 <= rounds <= 10:
        raise ValueError("Use a budget of one to ten evaluated scenes, including the baseline")
    config = Path(config).resolve(strict=True)
    spec = read_json(config)
    base = config.parent
    source = program(base / spec["delivery"])
    verifier = (base / spec["verifier"]).resolve(strict=True)
    refs = {name: (base / path).resolve(strict=True) for name, path in spec["videos"].items()}
    schema = spec["parameters"]
    if not schema or not refs or not spec["instruction"].strip():
        raise ValueError("Supply an instruction, reference videos and editable USD parameters")
    workspace = pipe.directory / "refinement"
    workspace.mkdir(exist_ok=True)
    if (workspace / "round-01").exists():
        raise FileExistsError("Select a fresh directory for each bounded delivery refinement")
    history, previous = [], source
    proposal = None
    for index in range(1, rounds + 1):
        folder = workspace / f"round-{index:02}"
        folder.mkdir()
        current = folder / "delivery"
        shutil.copytree(previous, current)
        if proposal:
            change(current, schema, proposal["parameter"], proposal["value"])
        stages, params = layers(current, schema)
        values = {key: value for key, (_, value, _, _) in params.items()}
        candidate = Pipeline(folder, renderer=pipe.renderer, spatialrt_dir=pipe.spatialrt_dir)
        record = candidate.run(current, verifier=verifier)
        pictures = {}
        for name, ref in refs.items():
            if Path(name).name != name:
                raise ValueError("Camera names must be simple filenames")
            replay = folder / "replay" / (name + ".mp4")
            n, rate = video_info(ref)[:2]
            m, sim_rate = video_info(replay)[:2]
            ids = np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int))
            times = np.rint(ids * sim_rate / rate).astype(int)
            if times[-1] >= m or abs((n-1)/rate-(m-1)/sim_rate) > max(1/rate, 1/sim_rate):
                raise ValueError(f"Align the source and replay event clocks for {name}")
            pictures['source '+name], pictures['replay '+name] = sheet(ref, ids), sheet(replay, times)
        prompt = ("Compare matched source and replay views. Identify the first visible difference in contact, pose, "
                  "material or motion. Return JSON {matches:boolean,evidence:string,parameter:string,value:[numbers]}. "
                  "If a correction is needed, choose exactly one named parameter and absolute value inside its bounds. "
                  "Use the independent task result and previous measurements.\n" +
                  json.dumps(dict(instruction=spec["instruction"], parameters=schema, values=values,
                                  result=record.get("original"), history=history)))
        from r2s_newton.workflows.pipeline import cached

        def assess(feedback):
            return provider.request(folder, "oracle", prompt + "\nValidation feedback: " + feedback,
                                    pictures, round_index=index)

        def validate_review(result):
            if (type(result.get("matches")) is not bool
                    or not isinstance(result.get("evidence"), str) or not result["evidence"].strip()):
                raise ValueError("Reviewer must provide a visual verdict and evidence")
            if index < rounds and not (result["matches"] and record.get("status") == "PASS"):
                validate_change(params, result.get("parameter"), result.get("value"))

        review = cached(folder / "review.json", assess, validate_review)
        accepted = review["matches"] and record.get("status") == "PASS"
        history.append(dict(round=index, values=values, score=record.get("reward"), replay=record.get("status"),
                            review=review, accepted=accepted))
        result = dict(accepted=accepted, rounds=history, delivery=str(current.relative_to(workspace)),
                      reference_sha256={name: sha(ref) for name, ref in refs.items()})
        provider.save(workspace / "result.json", result)
        if accepted:
            break
        previous, proposal = current, review
    return result
