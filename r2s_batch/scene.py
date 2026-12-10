"""Construct portable MJCF assets and retain the G1 robot's native jaw linkage."""

import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np


def vector(value, size, *, positive=False):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all() or (positive and min(a) <= 0):
        raise ValueError(f"Invalid {size}-component vector: {value}")
    return " ".join(map(str, a))


def ident(value):
    if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_]{0,63}", value):
        raise ValueError(f"Invalid asset id: {value!r}")
    return value


def part_opacity(part):
    value = part.get("opacity", 1.)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("Part opacity must be a number between zero and one")
    return float(value)


def make_body(asset):
    name = "asset_" + ident(asset["id"])
    body = ET.Element(
        "body", name=name, pos=vector(asset["position_m"], 3), euler=vector(asset["rotation_rad"], 3)
    )
    if type(asset["dynamic"]) is not bool:
        raise ValueError("dynamic must be boolean")
    if asset["dynamic"]:
        ET.SubElement(body, "freejoint", name=name + "_free")
    parts = asset["parts"]
    if not 1 <= len(parts) <= 100:
        raise ValueError("An asset requires 1 to 100 collision geometries")
    for i, part in enumerate(parts):
        shape = part["shape"]
        dims = {"box": 3, "ellipsoid": 3, "sphere": 1, "cylinder": 2, "capsule": 2}[shape]
        density = float(part.get("density", 600))
        if not np.isfinite(density) or density <= 0:
            raise ValueError("Density must be positive")
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_{i}",
            type=shape,
            size=vector(part["size"], dims, positive=True),
            pos=vector(part["offset_m"], 3),
            euler=vector(part["rotation_rad"], 3),
            rgba=vector([*part["rgb"], part_opacity(part)], 4),
            density=str(density),
            friction=vector(part.get("friction", [0.8, 0.01, 0.001]), 3, positive=True),
        )
    return body


def build(robot, assets, out, family):
    out.mkdir(parents=True)
    tree = ET.parse(robot)
    root = tree.getroot()
    world = root.find("worldbody")
    base = world.find("body[@name='base_link']")
    if base is None:
        raise ValueError("Expected the prepared AgiBot G1 model with root base_link")
    for side in "lr":
        if base.find(f".//body[@name='gripper_{side}_center_link']") is None:
            raise ValueError("Missing AgiBot gripper body")
    for child in list(world):
        if child is not base:
            world.remove(child)
    # Keep robot contact exclusions and closed-chain constraints, remove inherited task props.
    body_names = {b.get("name") for b in base.iter("body")}
    for contact in list(root.find("contact")):
        if not all(contact.get(k) in body_names for k in ("body1", "body2")):
            root.find("contact").remove(contact)
    library = root.find("asset")
    needed = {x.get(k) for x in base.iter() for k in ("mesh", "material")}
    for item in library:
        if item.tag == "material" and item.get("name") in needed:
            needed.add(item.get("texture"))
    for item in list(library):
        if item.get("name") not in needed:
            library.remove(item)
            continue
        if item.get("file"):
            subdir = root.find("compiler").get("meshdir" if item.tag == "mesh" else "texturedir", "")
            src = (robot.parent / subdir / item.get("file")).resolve(strict=True)
            rel = src.relative_to(robot.parent.resolve())
            (out / rel).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, out / rel)
    # The archived source model contains unbounded, degree-scaled arm drives.
    # Use bounded position servos for the SI-unit demonstration targets.
    for drive in root.findall("actuator/general"):
        joint = drive.get("joint")
        if "_arm_" in joint or "_head_" in joint or "_body_" in joint:
            kp, kd, effort = 500, 30, 85
            if joint == "idx01_body_joint1":
                kp, kd, effort = 10000, 400, 1500
            drive.set("biasprm", f"0 {-kp} {-kd}")
            drive.set("forcerange", f"{-effort} {effort}")
            drive.set("forcelimited", "true")
    root.find("compiler").set("inertiafromgeom", "auto")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    if family == "egodex":
        ET.SubElement(world, "camera", name="ego", pos="0 0 1", fovy="65")
    if not any(a["dynamic"] for a in assets):
        raise ValueError("No movable asset in scene")
    for asset in assets:
        world.append(make_body(asset))
    tree.write(out / "scene.xml", encoding="utf-8", xml_declaration=True)
