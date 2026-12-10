"""Run the complete Real2Sim pipeline in a detached tmux worker with resumable stage receipts."""
from r2s_newton.contract import read_json as read
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

TASK = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
PLAN = "background-plan.json"
STATUS = "background-status.json"
RETRY_EXIT = os.EX_TEMPFAIL
RETRY_DELAYS = (15, 30, 60)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def resolve_plan(value, out):
    if not isinstance(value, dict) or set(value) != {"stages"} or not isinstance(value["stages"], list) or not value["stages"]:
        raise ValueError("A plan must contain a nonempty stages array")
    names = set()
    steps = []
    bindings = {"{out}": str(out), "{python}": sys.executable}
    def expand(value):
        for key, replacement in bindings.items():
            value = value.replace(key, replacement)
        return value

    for entry in value["stages"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "argv", "outputs"}:
            raise ValueError("Each stage needs name, argv, and outputs")
        name, argv, outputs = entry["name"], entry["argv"], entry["outputs"]
        if not isinstance(name, str) or not TASK.fullmatch(name) or name in names:
            raise ValueError("Use a unique lowercase identifier for each stage")
        for items in (argv, outputs):
            if not isinstance(items, list) or not items or not all(isinstance(item, str) and item for item in items):
                raise ValueError(f"{name} requires nonempty argv and output file lists")
        names.add(name)
        steps.append({"name": name, "argv": [expand(arg) for arg in argv],
                      "outputs": [str(Path(expand(file)).resolve()) for file in outputs]})
    return {"directory": str(Path.cwd()), "stages": steps}


def asset_campaign_plan(config, out, site, workers, rounds, campaign_root=None):
    rows = config.get("scenes", [])
    names = [row["scene"] for row in rows]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"droid_[a-z0-9_]+", name) for name in names):
        raise ValueError("Select unique DROID scenes from the asset campaign configuration")
    root = campaign_root.resolve() if campaign_root is not None else out
    args = ["{python}", "-m", "r2s_newton.workflows.asset_campaign", "--config", str(out / "background-asset-config.json"),
            "--out", str(root), "--workers", str(workers), "--rounds", str(rounds)]
    if site is not None:
        args.extend(("--site", str(site.resolve())))
    return resolve_plan({"stages": [{
        "name": "real2sim",
        "argv": args,
        "outputs": [str(root / "embodiedgen" / name / "asset-comparison.json") for name in names],
    }]}, out)


def particle_campaign_plan(config, out, site, workers, rounds, first_round, variant, campaign_root=None):
    names = [row["scene"] for row in config.get("scenes", [])]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"droid_[a-z0-9_]+", name) for name in names):
        raise ValueError("Select unique DROID scenes from the particle campaign configuration")
    if not 1 <= first_round < rounds:
        raise ValueError("Reserve at least one full replay slot for independent verification")
    root = campaign_root.resolve() if campaign_root is not None else out
    args = ["{python}", "-m", "r2s_newton.workflows.particle_scene_run", "--config", str(out / "background-particle-config.json"),
            "--out", str(root), "--refine", "--variant", variant, "--workers", str(workers),
            "--round", str(first_round), "--rounds", str(rounds)]
    if site is not None:
        args.extend(("--site", str(site.resolve())))
    return resolve_plan({"stages": [{
        "name": "particle-refinement",
        "argv": args,
        "outputs": [str(root / "scene-replays" / variant / name / "iteration-status.json") for name in names],
    }]}, out)


def missing_outputs(stage):
    files = [Path(path) for path in stage["outputs"]]
    return [str(path) for path in files if not path.is_file() or path.stat().st_size == 0]


def lock(out, name):
    return (out / name).open("a")


def run(out):
    plan = read(out / PLAN)
    worker_env = os.environ.copy()
    if profile := plan.get("review_profile"):
        worker_env.update(R2S_MODEL=profile["model"], R2S_REASONING_EFFORT=profile["effort"])
    state = out / STATUS
    stages = out / "background-stages"
    stages.mkdir(exist_ok=True)
    with lock(out, ".background-worker.lock") as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in plan["stages"]:
            name = stage["name"]
            receipt = stages / f"{name}.json"
            log = stages / f"{name}.log"
            previous = read(receipt) if receipt.is_file() else {}
            if previous.get("status") == "complete":
                missing = missing_outputs(stage)
                if missing:
                    save(state, {"status": "failed", "stage": name, "missing_outputs": missing, "updated_at": now()})
                    return 1
                continue
            for retry_number, delay in enumerate((*RETRY_DELAYS, None)):
                current = {"stage": name, "attempt": previous.get("attempt", 0) + retry_number + 1,
                           "log": str(log), "status": "running", "worker_pid": os.getpid(), "updated_at": now()}
                save(receipt, current)
                save(state, current)
                try:
                    with log.open("a") as stream:
                        print(f"\n{current['updated_at']} attempt {current['attempt']}", file=stream, flush=True)
                        code = subprocess.run(stage["argv"], cwd=plan["directory"], env=worker_env, stdin=subprocess.DEVNULL,
                                              stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
                    missing = missing_outputs(stage) if code == 0 else []
                    status = "failed" if code or missing else "complete"
                    if code == RETRY_EXIT:
                        status = "retry_exhausted" if delay is None else "retry_wait"
                    current.update(status=status, exit_code=code, missing_outputs=missing, updated_at=now())
                except OSError as error:
                    current.update(status="failed", error=str(error), updated_at=now())
                if current["status"] == "retry_wait":
                    current["retry_in_seconds"] = delay
                save(receipt, current)
                if current["status"] == "complete":
                    break
                save(state, current)
                if current["status"] != "retry_wait":
                    return 1
                time.sleep(delay)
        save(state, {"status": "complete", "stages": [row["name"] for row in plan["stages"]], "updated_at": now()})
        return 0


def server(out):
    return "r2s-" + hashlib.sha256(os.fsencode(out)).hexdigest()[:16]


def start(out, plan_path=None, *, asset_config=None, particle_config=None, site=None, workers=2, rounds=10,
          first_round=1, variant="embodiedgen", campaign_root=None):
    out.mkdir(parents=True, exist_ok=True)
    with lock(out, ".background-launch.lock") as launch:
        fcntl.flock(launch, fcntl.LOCK_EX)
        frozen_path = out / PLAN
        saved_config = None
        if asset_config is not None or particle_config is not None:
            config = read(asset_config or particle_config)
            if asset_config is not None:
                proposed = asset_campaign_plan(config, out, site, workers, rounds, campaign_root)
                saved_config = out / "background-asset-config.json"
            else:
                proposed = particle_campaign_plan(config,out,site,workers,rounds,first_round,variant,campaign_root)
                saved_config = out / "background-particle-config.json"
            if saved_config.is_file() and read(saved_config) != config:
                raise ValueError("This output directory already has a different asset configuration")
        elif plan_path is not None:
            proposed = resolve_plan(read(plan_path), out)
        else:
            proposed = None
        if proposed is not None:
            if frozen_path.is_file():
                saved = read(frozen_path)
                if {key: value for key, value in saved.items() if key != "review_profile"} != proposed:
                    raise ValueError("This output directory already has a different frozen plan")
            if saved_config is not None and not saved_config.is_file():
                save(saved_config, config)
            if not frozen_path.is_file():
                from .provider import model_settings

                model, effort = model_settings()
                proposed["review_profile"] = {"model": model, "effort": effort}
                save(frozen_path, proposed)
        if not frozen_path.is_file():
            raise ValueError("Pass --plan on first launch")
        plan = read(frozen_path)
        tmux = ["tmux", "-L", server(out)]
        attached = subprocess.run([*tmux, "has-session", "-t", "=worker"], capture_output=True)
        if attached.returncode == 0:
            return server(out)
        command = shlex.join([sys.executable, "-m", "r2s_newton.workflows.background", "run", "--out", str(out)])
        state = out / STATUS
        prior = read(state) if state.is_file() else {}
        save(state, {"status": "queued", "stage": prior.get("stage", plan["stages"][0]["name"]), "updated_at": now()})
        # Use a per-job server so the worker inherits the invoking environment without storing credentials.
        try:
            subprocess.run([*tmux, "new-session", "-d", "-s", "worker", "-c", plan["directory"], command], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            if not state.is_file() or read(state).get("status") == "queued":
                save(state, {"status": "failed", "error": str(error), "updated_at": now()})
            raise
        return server(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "run", "status"):
        option = subcommands.add_parser(action)
        option.add_argument("--out", type=Path, required=True)
        if action == "start":
            mode = option.add_mutually_exclusive_group()
            mode.add_argument("--plan", type=Path, help="Local JSON stage plan")
            mode.add_argument("--asset-config", type=Path, help="DROID asset campaign configuration")
            mode.add_argument("--particle-config", type=Path, help="Particle campaign configuration for prepared inputs")
            option.add_argument("--site", type=Path, help="Dev gallery root for an asset campaign")
            option.add_argument("--codex-config", type=Path, help="Use the active Responses proxy from this Codex TOML")
            option.add_argument("--workers", type=int, choices=range(1, 9), default=2)
            option.add_argument("--rounds", type=int, choices=range(2, 11), default=10)
            option.add_argument("--first-round", type=int, default=1)
            option.add_argument("--variant", choices=("procedural", "embodiedgen"), default="embodiedgen")
            option.add_argument("--campaign-root", type=Path, help="Existing output directory for an asset or particle campaign")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "start":
        if args.codex_config:
            from .provider import codex_proxy_environment

            config = args.codex_config.expanduser().resolve()
            os.environ.update(codex_proxy_environment(config))
            os.environ["R2S_CODEX_CONFIG"] = str(config)
        print(start(out,args.plan,asset_config=args.asset_config,particle_config=args.particle_config,site=args.site,
                    workers=args.workers,rounds=args.rounds,first_round=args.first_round,variant=args.variant,
                    campaign_root=args.campaign_root))
    elif args.action == "run":
        return run(out)
    else:
        status = read(out / STATUS)
        if status["status"] in {"queued", "running", "retry_wait"}:
            check = subprocess.run(["tmux", "-L", server(out), "has-session", "-t", "=worker"], capture_output=True)
            if check.returncode != 0:
                status["status"] = "interrupted"
        print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
