"""Prepare and replay either published DROID demo in Newton."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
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
    parser.add_argument("--prepare-only", action="store_true", help="Create an editable USD delivery and exit")
    parser.add_argument("--renderer", choices=("rtx", "spatialrt"), default="rtx")
    parser.add_argument("--spatialrt-dir", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    out = args.out.resolve()
    pipe = Pipeline(out, renderer=args.renderer, spatialrt_dir=args.spatialrt_dir)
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
    else:
        report = pipe.run(delivery, verifier=delivery / "verify.py", timeout=args.timeout)
        print(json.dumps({"status": report["status"], "reward": report["reward"],
                          "videos": str(out / "replay"), "evaluation": str(out / "grade/eval_record.json")}, indent=2))
        if report["status"] == "BLOCKED":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
