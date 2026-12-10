"""Build public video pairs and a GLB replay from the delivered MuJoCo states."""

import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .sources import video_info

Y_UP = Rotation.from_euler("x", -90, degrees=True)
TITLES = {
    "droid_s00000_r00000": "把蓝环放入木托盘",
    "droid_s00000_r00002": "把玻璃盖放到锅上",
    "droid_s00000_r00006": "从杯中取笔放到桌上",
    "droid_s00000_r00008": "把甜椒从盘中移到桌面",
    "droid_s00000_r00009": "把点心棒从水槽移到台面",
    378: "餐桌收盘",
    414: "用衣架挂衬衫",
    433: "冲调速溶咖啡",
    446: "双机器人搬桌",
    525: "餐厅摆放餐具",
    "basic_pick_place": "将手机放进盒盖",
    "add_remove_lid": "给四只杯子依次加盖",
    "insert_dump_blocks": "在钟面上嵌入积木",
    "pick_place_food": "在盘子与果篮间取放水果",
    "insert_remove_utensils": "从容器中取放餐具",
}


def geom_mesh(model, i):
    kind = mj.mjtGeom(model.geom_type[i])
    sizes = model.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        idx = model.geom_dataid[i]
        v, f = model.mesh_vertadr[idx], model.mesh_faceadr[idx]
        return trimesh.Trimesh(
            model.mesh_vert[v : v + model.mesh_vertnum[idx]].copy(),
            model.mesh_face[f : f + model.mesh_facenum[idx]].copy(),
            process=False,
        )
    if kind == mj.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(2 * sizes)
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=sizes[0], height=2 * sizes[1], sections=20)
    if kind == mj.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=sizes[0], height=2 * sizes[1], count=[8, 16])
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        return mesh
    if kind in (mj.mjtGeom.mjGEOM_ELLIPSOID, mj.mjtGeom.mjGEOM_SPHERE):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_scale(sizes if kind == mj.mjtGeom.mjGEOM_ELLIPSOID else sizes[0])
        return mesh
    raise ValueError(f"Unsupported visible geometry {kind}")


def overview_camera(model, data):
    """Frame the robot and prefer an unobstructed view of the manipulation workspace."""
    franka = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "flange") >= 0
    palms = (
        [model.body("flange").id]
        if franka
        else [model.body(f"gripper_{side}_center_link").id for side in "lr"]
    )
    center = data.xpos[palms].mean(axis=0)
    props = [
        int(j.bodyid[0])
        for j in (model.joint(i) for i in range(model.njnt))
        if j.type[0] == mj.mjtJoint.mjJNT_FREE and np.linalg.norm(data.xpos[j.bodyid[0]] - center) < 0.8
    ]
    interest = [(i, 3) for i in palms] + [(i, 2) for i in props]
    target = center.copy()
    target[0] = 0.75 * target[0] + 0.25 * data.xpos[model.body("link0" if franka else "base_link").id, 0]
    rays = mj.MjvOption().geomgroup
    geom = np.zeros(1, dtype=np.int32)
    best = None
    best_score = -np.inf
    for z in (0.85, 1.35):
        for angle in (55, -55, 100, -100, 145, -145, 15, -15):
            rad = np.radians(angle)
            eye = target + np.array([1.8 * np.cos(rad), 1.8 * np.sin(rad), z])
            score = 0.0
            for body, weight in interest:
                ray = data.xpos[body] - eye
                dist = np.linalg.norm(ray)
                hit = mj.mj_ray(model, data, eye, ray / dist, rays, True, -1, geom)
                if hit < 0 or hit >= dist - 0.08 or model.geom_bodyid[geom[0]] == body:
                    score += weight
            if score > best_score:
                best_score = score
                best = eye
    return {
        "eye": Y_UP.apply(best).round(5).tolist(),
        "target": Y_UP.apply(target).round(5).tolist(),
        "up": [0, 1, 0],
    }


def make_recording(delivery, folder):
    model = mj.MjModel.from_xml_path(str(delivery / "scene.xml"))
    data = mj.MjData(model)
    visible = mj.MjvOption().geomgroup
    scene = trimesh.Scene(base_frame="Scene")
    body_parts = {}
    for i in range(model.ngeom):
        if not visible[model.geom_group[i]] or model.geom_rgba[i, 3] <= 0:
            continue
        mesh = geom_mesh(model, i)
        mat = model.geom_matid[i]
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]
        mesh.visual.face_colors = (rgba.clip(0, 1) * 255).astype(np.uint8)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(model.geom_quat[i][[1, 2, 3, 0]]).as_matrix()
        pose[:3, 3] = model.geom_pos[i]
        mesh.apply_transform(pose)
        body_parts.setdefault(int(model.geom_bodyid[i]), []).append(mesh)
    bodies = list(body_parts)
    with np.load(delivery / "robot_trajectory.npz", allow_pickle=False) as trace:
        # Every other recorded visual frame plus the last one; preserve the native clock.
        q = trace["q"]
        indices = np.unique(np.r_[np.arange(0, len(q), 2), len(q) - 1])
        timestamps = trace["time"][indices]
        data.qpos[:] = q[len(q) // 3]
        mj.mj_forward(model, data)
        camera = overview_camera(model, data)
        poses = []
        rotations = []
        for frame in indices:
            data.qpos[:] = q[frame]
            mj.mj_kinematics(model, data)
            poses.append(Y_UP.apply(data.xpos[bodies]))
            rotations.append((Y_UP * Rotation.from_quat(data.xquat[bodies][:, [1, 2, 3, 0]])).as_quat())
    xyz = np.asarray(poses)
    quat = np.asarray(rotations)
    channels = []
    for j, body in enumerate(bodies):
        name = model.body(body).name or "world"
        pose = np.eye(4)
        pose[:3, 3] = xyz[0, j]
        pose[:3, :3] = Rotation.from_quat(quat[0, j]).as_matrix()
        scene.add_geometry(
            trimesh.util.concatenate(body_parts[body]), node_name=name, geom_name=name, transform=pose
        )
        # Quaternion signs are equivalent in MuJoCo. Keep adjacent samples on the short interpolation arc.
        rot = quat[:, j].copy()
        signs = np.where(np.sum(rot[:-1] * rot[1:], axis=1) < 0, -1, 1)
        rot[1:] *= np.cumprod(signs)[:, None]
        if np.max(np.abs(xyz[:, j] - xyz[0, j])) < 1e-6 and np.max(np.abs(rot - rot[0])) < 1e-6:
            continue
        channels.append(
            dict(node=name, translation=xyz[:, j].round(6).tolist(), rotation_xyzw=rot.round(7).tolist())
        )
    if not channels:
        raise ValueError("No moving bodies in replay")
    (folder / "scene.glb").write_bytes(scene.export(file_type="glb"))
    (folder / "replay.json").write_text(
        json.dumps(
            dict(timestamps_seconds=timestamps.round(7).tolist(), channels=channels),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return {
        "model": "scene.glb",
        "recording": "replay.json",
        "camera": camera,
    }


def web_video(source, dest):
    fmt = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "csv=p=0",
            str(source),
        ],
        text=True,
    ).strip()
    codec = (
        ["-c:v", "copy"]
        if fmt == "h264,yuv420p"
        else ["-c:v", "libx264", "-threads", "3", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast"]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            *codec,
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    if video_info(source)[:2] != video_info(dest)[:2]:
        raise ValueError("Public encoding changed the frame count or clock")


def paired_videos(source, delivery, web):
    web.mkdir(parents=True, exist_ok=True)
    videos = []
    for cam, real in source["videos"].items():
        label = {
            "ego": "第一视角",
            "head": "头部",
            "left_wrist": "左腕",
            "right_wrist": "右腕",
            "exterior_1_left": "外部视角一",
            "exterior_2_left": "外部视角二",
            "wrist_left": "腕部",
        }[cam]
        for prefix, video in [("real", real), ("sim", delivery / f"{cam}.mp4")]:
            name = f"{prefix}-{cam}"
            if video_info(video)[:2] != (source["frames"], source["fps"]):
                raise ValueError("Gallery video clock mismatch")
            dest = web / (name + ".mp4")
            web_video(video, dest)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(dest),
                    "-frames:v",
                    "1",
                    "-threads",
                    "1",
                    "-q:v",
                    "4",
                    str(web / (name + ".jpg")),
                ],
                check=True,
            )
            videos.append(
                {
                    "label": label + (" · 实拍" if prefix == "real" else " · 仿真"),
                    "file": dest.name,
                    "poster": name + ".jpg",
                }
            )
    return videos


def export_media(scene, source, delivery, web, *, preview_round=None):
    videos = paired_videos(source, delivery, web)
    replay = make_recording(delivery, web)
    if preview_round is None:
        manifest = json.loads((delivery / "manifest.json").read_text())
        rounds = manifest["rounds"]
        verdict = "抽样动作已匹配" if manifest["status"] == "sampled_match" else "部分操作未复现"
    else:
        rounds = preview_round
        verdict = "返修中的回放，动作尚未通过验收"
        # Keep links from the previous catalog valid during publication and browser playback.
        for mapping, keys in [(v, ("file", "poster")) for v in videos] + [(replay, ("model", "recording"))]:
            for key in keys:
                original = mapping[key]
                if original.startswith("real-"):
                    continue
                mapping[key] = f"r{rounds:02d}-{original}"
                (web / original).rename(web / mapping[key])
    return {
        "id": scene[0].replace("_", "-"),
        "task": scene[0],
        "title": TITLES[scene[2]],
        "dataset": {"droid": "DROID · Franka", "agibot": "AgiBot", "egodex": "EgoDex · AgiBot 双夹爪"}[
            scene[1]
        ],
        "description": f"{scene[0] if scene[1] == 'droid' else 'Episode ' + str(scene[3])} · 第 {rounds} 轮，{verdict}。",
        "round": rounds,
        "provisional": preview_round is not None,
        "videos": videos,
        "replay3d": replay,
    }


def publish(staging, site, entries):
    import fcntl
    import os

    if (site / ".verified-gallery").is_file():
        raise ValueError("Legacy MuJoCo media are private. The dev gallery requires accepted USD/Newton deliveries.")
    lock = os.open(site, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish(staging, site, entries)
    finally:
        os.close(lock)


def _publish(staging, site, entries):
    """Install media first, then atomically expose the scene links in the existing gallery."""
    import filecmp
    import shutil
    from tempfile import TemporaryDirectory

    catalog_path = site / "catalog.json"
    previous = json.loads(catalog_path.read_text())
    identifiers = {e["id"]: e for e in entries}
    for e in previous:
        if e["id"] in identifiers and e.get("task") != identifiers[e["id"]]["task"]:
            raise ValueError(f"Gallery id belongs to a different task: {e['id']}")
        candidate = identifiers.get(e["id"])
        if candidate and candidate.get("provisional") and (
            not e.get("provisional") or candidate["round"] <= e["round"]
        ):
            del identifiers[e["id"]]
    for e in identifiers.values():
        relative = Path("tasks") / e["task"] / "environment/sim/workspace/output/web"
        src, dest = staging / relative, site / relative
        expected = {item[key] for item in e["videos"] for key in ("file", "poster")}
        expected.update((e["replay3d"]["model"], e["replay3d"]["recording"]))
        if set(f.name for f in src.iterdir()) != expected:
            raise ValueError(f"Unexpected public media for {e['task']}")
        if dest.exists():
            with TemporaryDirectory(dir=dest.parent) as tmp:
                for name in expected:
                    if (dest / name).exists():
                        if not filecmp.cmp(src / name, dest / name, shallow=False):
                            raise ValueError(f"Conflicting gallery file {dest / name}")
                    else:
                        staged = Path(tmp) / name
                        shutil.copyfile(src / name, staged)
                        staged.replace(dest / name)
        else:
            dest.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / "web"
                shutil.copytree(src, stage)
                stage.rename(dest)
    combined = [identifiers.pop(e["id"], e) for e in previous] + list(identifiers.values())
    with TemporaryDirectory(dir=site) as tmp:
        dest = Path(tmp) / "catalog.json"
        dest.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n")
        dest.replace(catalog_path)


def main():
    import argparse
    from pathlib import Path

    from .sources import catalog, load
    from . import droid

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Completed ten-scene reconstruction output")
    parser.add_argument(
        "--site", required=True, type=Path, help="Existing dev gallery root with catalog.json"
    )
    parser.add_argument("--real-root", type=Path, default=Path("assets"))
    parser.add_argument("--ego-root", type=Path, default=Path("runs/batch-inputs/egodex"))
    parser.add_argument("--droid-root", type=Path)
    args = parser.parse_args()
    entries = []
    staging = args.out / "gallery"
    for scene in droid.catalog(args.droid_root) if args.droid_root else catalog():
        root = args.out / scene[0] / "delivery"
        if not (root / "manifest.json").is_file():
            raise ValueError(f"Missing delivery {root}")
        web = staging / "tasks" / scene[0] / "environment/sim/workspace/output/web"
        source = (
            droid.load(args.droid_root, scene[0])
            if args.droid_root
            else load(scene, args.real_root, args.ego_root, False)
        )
        entries.append(export_media(scene, source, root, web))
    publish(staging, args.site, entries)


if __name__ == "__main__":
    main()
