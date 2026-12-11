"""Prepare and replay either published DROID demo in Newton."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import runpy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

from real2sim import Pipeline
from r2s_newton.workflows.droid_usd import write_robot


HERE = Path(__file__).resolve().parent
REVISION = "736da5c2c6da040a653e581b8f8052ae5559ad51"
SOURCE = f"https://raw.githubusercontent.com/lingxiao-guo/GPT6-real2sim/{REVISION}/real2sim_ep0"


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def robot_model():
    files = json.loads((HERE / "robot-files.json").read_text())
    local = os.environ.get("R2S_DROID_MJCF")
    if local:
        model = Path(local).expanduser().resolve()
        if not all(matches(model if name == "robot.xml" else model.parent / name, digest)
                   for name, digest in files.items()):
            raise ValueError("R2S_DROID_MJCF must point to the calibrated model listed in robot-files.json")
        return model

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "real2sim/droid" / REVISION

    def fetch(item):
        name, expected = item
        target = cache / name
        if matches(target, expected):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with TemporaryDirectory(dir=target.parent) as staging:
                    download = Path(staging) / target.name
                    with urlopen(f"{SOURCE}/{name}", timeout=90) as response, download.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    if not matches(download, expected):
                        raise ValueError(f"Robot asset checksum mismatch for {name}")
                    os.replace(download, target)
                return
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, files.items()))
    return cache / "robot.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("microwave", "bottle"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steel", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda:0", help="Newton device, for example cuda:0 or cpu")
    parser.add_argument("--prepare-only", action="store_true", help="Create an editable USD delivery and exit")
    parser.add_argument("--renderer", choices=("sensor", "rtx", "spatialrt"),
                        help="Defaults to RTX on GPU and SensorCamera with --device cpu")
    parser.add_argument("--spatialrt-dir", type=Path)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index for RTX or SpatialRT rendering")
    args = parser.parse_args()
    out = args.out.resolve()
    renderer = args.renderer or ("sensor" if args.device == "cpu" else "rtx")
    pipe = Pipeline(out, renderer=None if renderer == "sensor" else renderer, spatialrt_dir=args.spatialrt_dir)
    delivery = out / "delivery"
    if delivery.exists():
        parser.error("Choose a fresh run directory")
    model = robot_model()
    with TemporaryDirectory(dir=out) as temp:
        scene = Path(temp) / "delivery"
        shutil.copytree(HERE / args.scene, scene)
        program = scene / "solution"
        calibration = json.loads((program / "source-camera-calibration.json").read_text())
        spec = json.loads((program / "task_spec.json").read_text())
        for name in spec["evidence"].get("binding_files", []):
            shutil.copyfile(program / name, scene / name)
        robot = program / "robots/franka_robotiq.usdc"
        robot.parent.mkdir()
        write_robot(robot, calibration["cameras"]["wrist_left"], model_path=model)
        scene.rename(delivery)
    if args.prepare_only:
        print(delivery)
        return

    receipt = pipe.replay_recorded(delivery, device=args.device, gpu=args.gpu, sensor_camera=renderer == "sensor")
    result = runpy.run_path(str(delivery / "verify.py"))["evaluate"](out / "replay")
    grade = out / "grade"
    grade.mkdir(exist_ok=True)
    (grade / "eval_record.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"replay": receipt, "evaluation": result}, indent=2))
    if result["verdict"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
