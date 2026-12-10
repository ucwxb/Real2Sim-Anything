"""Run frozen Oracle and Astra episodes concurrently across an explicit set of GPU slots."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import fcntl
from pathlib import Path
from queue import Empty, Queue
import re

from .astra_live import collect, spatialrt_fingerprint
from . import provider, api_routes
from .rollout_review import review


def run(args):
    rows = json.loads(args.catalog.read_bytes())
    if len(set(args.scene)) != len(args.scene) or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("Scene IDs and GPU IDs must be unique")
    queue = Queue()
    scene_plan = []
    for scene in args.scene:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", scene):
            raise ValueError("Use catalog IDs as scene names")
        matches = [r for r in rows if r["id"] == scene]
        if len(matches) != 1 or not matches[0].get("compiledKey"):
            raise ValueError(f"Missing or ambiguous frozen scene: {scene}")
        task = Path(matches[0]["directory"]).resolve()
        if not (task / "environment/sim/Dockerfile").is_file():
            raise FileNotFoundError(task)
        scene_plan.append(dict(scene=scene, key=matches[0]["compiledKey"], task=str(task)))
    for i in range(args.astra_episodes + 1):
        for entry in scene_plan:
            scene, task = entry["scene"], Path(entry["task"])
            suffix = f"astra-{i:02}" if i else "oracle"
            queue.put((scene, task, i == 0, args.out / f"{scene}-{suffix}"))
    config = getattr(args, "api_config", None) or os.environ.get("R2S_API_CONFIG")
    args.resolved_api_profiles = {role: api_routes.profile(config, role) for role in ("rollout", "judge")}
    routes = {
        role: api_routes.identity(route) for role, route in args.resolved_api_profiles.items() if route
    }
    plan = dict(
        scenes=scene_plan,
        astra_episodes=args.astra_episodes,
        max_turns=args.max_turns,
        model=(
            [routes["rollout"]["model"], routes["rollout"]["effort"]]
            if "rollout" in routes
            else list(provider.model_settings())
        ),
        camera_implementation=spatialrt_fingerprint(args.spatialrt) if args.spatialrt else None,
        spatialrt=str(args.spatialrt.resolve()) if args.spatialrt else None,
        project_oracle_limits=sorted(args.project_oracle_limits),
    )
    if location:=getattr(args,"spatialrt_capsules",None):
        import hashlib
        if not args.spatialrt:
            raise ValueError("Capsules require --spatialrt")
        plan["capsules"]={entry["key"]:hashlib.sha256((location/(entry["key"]+".npz")).read_bytes()).hexdigest() for entry in scene_plan}
    if routes:
        plan["api_routes"] = routes
    args.out.mkdir(parents=True, exist_ok=args.resume, mode=0o700)
    with (args.out / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.out / "plan.json"
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != plan:
                raise ValueError("Saved batch has a different scene, policy or rendering plan")
        else:
            if any(path.name != ".scheduler.lock" for path in args.out.iterdir()):
                raise ValueError("Cannot resume an unrecognized batch")
            provider.save(manifest, plan)
        return dispatch(args, queue)


def dispatch(args, queue):
    def worker(gpu):
        failed = False
        while True:
            try:
                scene, task, oracle, out = queue.get_nowait()
            except Empty:
                return failed
            if out.exists():
                if not (out / "verifier/eval_record.json").is_file():
                    print(f"{out.name} has partial evidence; preserved without resubmission", flush=True)
                    failed = True
                else:
                    try:
                        judge = args.resolved_api_profiles["judge"]
                        if judge:
                            review(out, judge)
                    except Exception as exc:
                        print(f"{out.name} review failed: {exc}", flush=True)
                        failed = True
                continue
            try:
                options = argparse.Namespace(
                    **{
                        **vars(args),
                        "scene": scene,
                        "task": task,
                        "out": out,
                        "oracle": oracle,
                        "gpu": gpu,
                        "project_oracle_limits": scene in args.project_oracle_limits,
                    }
                )
                verdict = collect(options)
                print(f"{out.name} gpu={gpu} {verdict}", flush=True)
            except Exception as error:
                failed = True
                print(f"{out.name} gpu={gpu} ERROR: {error}", flush=True)

    slots = args.gpus * args.slots_per_gpu
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        results = list(pool.map(worker, slots))
        return int(any(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalog",
        type=Path,
        required=True,
        help="Frozen catalog with id, task, compiledKey and directory",
    )
    p.add_argument("--scene", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--slots-per-gpu", type=int, default=1)
    p.add_argument(
        "--astra-episodes", type=int, default=0, help="Paid episodes per scene in addition to one Oracle"
    )
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--api-config", type=Path)
    p.add_argument("--codex-config", type=Path)
    p.add_argument("--spatialrt-capsules",type=Path)
    p.add_argument("--spatialrt", type=Path)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Run unstarted slots of the same batch without repeating paid episodes",
    )
    p.add_argument("--project-oracle-limits", nargs="*", default=[], metavar="SCENE")
    args = p.parse_args()
    if min(args.gpus) < 0 or args.slots_per_gpu < 1 or args.astra_episodes < 0 or args.max_turns < 1:
        p.error("Invalid GPU, slot, episode or turn count")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
