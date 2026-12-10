"""Source-conditioned asset inventory, geometry generation and review contracts."""
import hashlib
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

from . import dual_franka, provider
from .motion import calibration, control_joints, targets
from .scene import ident, make_body

SCHEMA = """One asset JSON object with id, position_m [x,y,z], rotation_rad [rx,ry,rz],
dynamic (boolean), and parts. Each part has shape (box/ellipsoid/sphere/cylinder/capsule),
size (box or ellipsoid half extents xyz; sphere radius; cylinder/capsule radius and half length),
offset_m, rotation_rad, rgb [0..1], positive density in kg/m3 and friction [slide,spin,roll].
For visibly translucent parts supply opacity [0..1], where 1 is opaque (the default).
Give glass, its opaque rim, and its handle separate parts when visible in the demonstration.
Build visible shape and collision from the same compound parts. Metric Z up, robot faces +X,
left is +Y. Place static supports under dynamic bodies. Preserve real dimensions and timing."""


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def cached(path, generate, validate, *, attempts=2):
    if path.exists():
        value = read(path)
        validate(value)
        return value
    error = None
    for _ in range(attempts):
        try:
            value = generate(str(error) if error else "")
            validate(value)
        except (KeyError, TypeError, ValueError) as exc:
            error = exc
            continue
        provider.save(path, value)
        return value
    raise provider.ReplyValidationError(f"{path.stem}: invalid model response after {attempts} attempts: {error}")


def check_plan(plan, *, native=False):
    objects, events = plan["assets"], plan["events"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= 48:
        raise ValueError("Expected 1 to 48 uniquely named assets")
    ids = [ident(a["id"]) for a in objects]
    if len(set(ids)) != len(ids) or not all(
        isinstance(a["description"], str) and a["description"] for a in objects
    ):
        raise ValueError("Missing asset description or duplicate id")
    if (
        not isinstance(events, list)
        or not 1 <= len(events) <= 12
        or not all(isinstance(e, str) and e for e in events)
    ):
        raise ValueError("Expected a list of observable source events")
    if native:
        from .physics_modeling import KINDS
        if any(a.get("kind", "rigid") not in KINDS for a in objects):
            raise ValueError("Unknown physical asset kind")


def check_review(result, events, ids, family, *, native=False):
    offset, _ = calibration(result.get("oracle_adjustment", {}))
    if family != "egodex" and offset.any():
        raise ValueError("Recorded robot source frame is fixed")
    checks = result["events"]
    if not isinstance(checks, list) or len(checks) != len(events):
        raise ValueError(f"Expected {len(events)} separate verdicts with event_index 0 through {len(events)-1}")
    if all(isinstance(e,dict) and type(e.get("event_index")) is int for e in checks):
        indices=[e["event_index"] for e in checks]
        if indices!=list(range(len(events))):
            raise ValueError(f"Returned indices {indices}. Supply exactly 0 through {len(events)-1} in order.")
    for i,(e,expected) in enumerate(zip(checks,events)):
        if "event_index" in e:
            if type(e["event_index"]) != int or e["event_index"] != i or e.get("event",expected) != expected:
                raise ValueError(f"At row {i}, use event_index {i} and omit the optional event text")
            e["event"] = expected
        if e.get("event") != expected:
            raise ValueError(f"Row {i} must have event_index {i}, verdict and evidence. Omit paraphrased event text.")
        if e["verdict"] not in ("match", "mismatch", "uncertain") or not e["evidence"]:
            raise ValueError("Missing event verdict or comparison evidence")
    changes = result["replacements"]
    if not isinstance(changes, list) or len({a["id"] for a in changes}) != len(changes):
        raise ValueError("Expected unique asset replacements")
    for a in changes:
        if a["id"] not in ids:
            raise ValueError("Unknown asset replacement")
        if native:
            from .physics_modeling import kind, validate_asset
            validate_asset(a, kind(ids[a["id"]]), inventory=ids)
            if kind(a) == "deformable" and (a["physics"]["triangles"] != ids[a["id"]]["physics"]["triangles"]
                    or len(a["physics"]["vertices_m"]) != len(ids[a["id"]]["physics"]["vertices_m"])):
                raise ValueError("Retain frozen cloth landmark indices when revising a candidate")
        else:
            make_body(a)


def context(robot, source, frames):
    model = mj.MjModel.from_xml_path(str(robot))
    data = mj.MjData(model)
    q, mapping, cameras = targets(model, source)
    single_arm = source["family"] == "droid"
    adr = [model.joint(j).qposadr[0] for j in control_joints(source)]
    points = []
    for f in frames:
        data.qpos[adr] = q[f]
        mj.mj_forward(model, data)
        if source.get("embodiment") == "dual_franka":
            points.append([int(f), *[data.site(s+"_pinch").xpos.round(3).tolist() for s in dual_franka.SIDES]])
            continue
        if single_arm:
            points.append([int(f), data.site("tcp").xpos.round(3).tolist()])
            continue
        points.append(
            [int(f), *[data.xpos[model.body(f"gripper_{s}_center_link").id].round(3).tolist() for s in "lr"]]
        )
    return (q, mapping, cameras), json.dumps(
        dict(
            instruction=source["instruction"],
            source=source["family"],
            embodiment=source.get("embodiment",source["family"]),
            frame_pinch_centers_m=points,
            hands="single Franka/Robotiq manipulator; use right for its only gripper in all labels"
            if single_arm
            else "left then right",
            fps=source["fps"],
        )
    )


def generate_assets(root, ask, real, *, native=False, required_kind=None, source=None, frames=None,
                    material_hints=None):
    from .physics_modeling import ASSET_GUIDANCE, validate_asset

    mechanisms = (
        " Include a field named kind in each asset object. Its value is rigid, hinge, deformable, or fluid. "
        "Use hinge for a revolute joint "
        "with a fixed base, deformable for a task-relevant thin flexible surface, and fluid for a "
        "task-relevant liquid. Record moving part, hand roles, first contact and observed outcome in "
        "the ordered events. A fully detached lid is rigid."
        if native else ""
    )
    if required_kind:
        mechanisms += f" This source has been selected for a task-critical {required_kind} asset. Locate and identify it in the real views."

    def validate_plan(value):
        check_plan(value,native=native)
        if required_kind and not any(row.get("kind")==required_kind for row in value["assets"]):
            raise ValueError(f"Identify the observed task-critical {required_kind} asset")

    plan = cached(
        root / "plan.json",
        lambda err: ask(
            "assets",
            "Inventory the whole visible manipulation scene (robot supplied separately), including room supports, "
            "fixtures, tools and manipulands. JSON {assets:[{id,description"
            + (",kind" if native else "") + "}], events:[string]}."
            " Use lowercase ASCII snake_case ids. Freeze testable visible action milestones in temporal order, "
            "including frame numbers and final placement." + mechanisms + " " + err,
            real,
        ),
        validate_plan,
    )
    material = {}
    if native:
        from .material_review import inspect
        material = inspect(root, plan, source, ask=ask, images=real, frames=frames, hints=material_hints)
    directory = root / "assets"
    directory.mkdir(exist_ok=True)
    assets = {}
    for item in plan["assets"]:
        key = item["id"]
        expected = item.get("kind", "rigid")
        prior = (
            "\nSource material review (qualitative, unmeasured properties remain priors): "
            + json.dumps(material[key], ensure_ascii=False)
            if key in material else ""
        )

        def check(asset):
            if asset["id"] != key:
                raise ValueError("Asset id changed")
            if native:
                validate_asset(asset, expected, inventory=[a["id"] for a in plan["assets"]])
            else:
                make_body(asset)

        assets[key] = cached(
            directory / (key + ".json"),
            lambda err: ask(
                "assets",
                ("One metric Z-up asset with id, position_m, rotation_rad, dynamic, parts and physics. "
                 + ASSET_GUIDANCE[expected] if native and expected in ("deformable", "fluid")
                 else SCHEMA + ("\n" + ASSET_GUIDANCE.get(expected, "") if native else ""))
                + "\nProduce only this asset: "
                + json.dumps(item)
                + ". Layout context: "
                + json.dumps(plan)
                + prior
                + "\n"
                + err,
                real,
                asset=key,
            ),
            check,
        )
    return plan, assets
