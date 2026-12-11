"""Run a visual Astra policy against a live Newton Harbor task from the gallery."""

import argparse
import base64
import io
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time
from urllib.error import URLError

from PIL import Image

from r2s_newton.contract import read_json as read
from r2s_newton.roboenv_client import Client
from . import astra_recording, provider


def observation_images(observation):
    images = {}
    for name, frame in observation["rgb"].items():
        with Image.open(io.BytesIO(base64.b64decode(frame["png_base64"], validate=True))) as image:
            jpeg = io.BytesIO()
            image.convert("RGB").save(jpeg, "JPEG", quality=93)
            images[name] = jpeg.getvalue()
    return images


def commands(decision, observation, joints, limit):
    duration = decision.get("steps")
    target = decision.get("target")
    if type(duration) is not int or not 1 <= duration <= limit:
        raise ValueError(f"steps must be an integer from 1 to {limit}")
    if not isinstance(target, list) or len(target) != len(joints):
        raise ValueError("Supply one absolute target per declared joint")
    start = observation["joint_positions"]
    actions = []
    for joint, value in zip(joints, target, strict=True):
        if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > 1e6:
            raise ValueError(f"Invalid target for {joint['name']}")
        if ((joint['lower'] is not None and value < joint['lower'])
                or (joint['upper'] is not None and value > joint['upper'])):
            raise ValueError(f"Target exceeds the limits of {joint['name']}")
    for tick in range(1, duration + 1):
        action = []
        for a, b, joint in zip(start, target, joints, strict=True):
            x = a + (b - a) * tick / duration
            # The measured solver state may start slightly beyond a soft joint limit.
            if joint["lower"] is not None:
                x = max(x, joint["lower"])
            if joint["upper"] is not None:
                x = min(x, joint["upper"])
            action.append(x)
        actions.append(action)
    return actions


def drive(client, out, instruction, max_turns, proxy, model, effort):
    description, obs = client.describe(), client.observe()
    if (obs["step_index"] != 0 or not obs["rgb"] or description["episode_id"] != obs["episode_id"]
            or description["action"]["kind"] != "joint_position_target"):
        raise ValueError("Expected a fresh Newton visual joint-position episode")
    joints = description["action"]["joints"]
    provider.save(out/"environment.json", description)
    history = []
    previous = None
    archive = out/"astra_trajectory"
    for turn in range(1, max_turns + 1):
        remaining = description["max_steps"] - obs["step_index"]
        if obs["done"] or remaining == 0:
            break
        limit = min(32, remaining)
        prompt = (
            "Operate the robot using the latest camera images and measured joints. "
            "Return JSON with target (one absolute position per joint, in order) and steps "
            "(number of control intervals over which to interpolate), or {\"finish\":true} "
            "once the task is visibly complete. Choose enough motion to progress within the remaining turns. "
            f"\nTask: {instruction}\nJoints: {json.dumps(joints)}\n"
            f"Current state: {obs['joint_positions']}; velocities: {obs['joint_velocities']}; "
            f"step {obs['step_index']}/{description['max_steps']}; dt={description['control_dt_s']} s; "
            f"maximum steps this turn={limit}; decisions remaining={max_turns-turn+1}. "
            f"Previous decisions and outcomes: {json.dumps(history)}")
        previous, seq = astra_recording.submit(archive, out.parent, prompt, observation_images(obs),
                                               previous, model=model, effort=effort, proxy=proxy)
        entry = {"turn": turn, "response": seq, "start_step": obs["step_index"]}
        try:
            decision = astra_recording.action_json(previous)
            if set(decision) == {"finish"} and decision["finish"] is True:
                entry["finish"] = True
                history.append(entry)
                break
            actions = commands(decision, obs, joints, limit)
        except ValueError as exc:
            entry["rejected"] = str(exc)
        else:
            request_id = f"{obs['episode_id']}-{turn}"
            provider.save(out/f"action-{turn:02d}.json", dict(request_id=request_id, actions=actions,
                          episode_id=obs["episode_id"], expected_step_index=obs["step_index"], response=seq))
            for retry in range(2):
                try:
                    next_obs = client.step_chunk(actions, observation=obs, request_id=request_id)["observation"]
                    break
                except (URLError, TimeoutError) as exc:
                    if retry or 400 <= (getattr(exc, "code", 0) or 0) < 500:
                        raise
            if (next_obs["episode_id"] != obs["episode_id"]
                    or next_obs["step_index"] != obs["step_index"] + len(actions)):
                raise RuntimeError("Newton acknowledged a different episode or step count")
            obs = next_obs
            entry.update(target=decision["target"], end_step=obs["step_index"])
        history.append(entry)
        provider.save(out/"decisions.json", history)
    provider.save(out/"decisions.json", history)
    stop = "turn_limit"
    if obs["done"] or obs["step_index"] == description["max_steps"]:
        stop = "horizon"
    elif history and history[-1].get("finish"):
        stop = "policy_finish"
    receipt = client.finish()
    provider.save(out/"termination.json", {"reason": stop, "newton": receipt})
    return receipt


def usage(archive):
    rows = [json.loads(s) for s in (archive/"index.jsonl").read_text().splitlines()]
    totals = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_tokens=0)
    encrypted = summaries = 0
    served = set()
    for row in rows:
        u = row.get("usage") or {}
        totals["input_tokens"] += u.get("input_tokens", 0)
        totals["output_tokens"] += u.get("output_tokens", 0)
        totals["cached_input_tokens"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        totals["reasoning_tokens"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        if row["status"] == 200:
            response = read(archive/f"{row['n']:04d}.response.json")
            if response.get("model"):
                served.add(response["model"])
            reasoning = [item for item in response.get("output", []) if item["type"] == "reasoning"]
            encrypted += any(item.get("encrypted_content") for item in reasoning)
            summaries += any(part.get("text") for item in reasoning for part in item.get("summary", []))
    return dict(requests=len(rows), responses_with_encrypted_reasoning=encrypted,
                responses_with_summary=summaries, reported_models=sorted(served),
                requests_without_usage=sum(row.get("usage") is None for row in rows), **totals)


def docker(*args):
    return subprocess.check_output(["docker", *map(str, args)], text=True).strip()


def spatialrt_fingerprint(checkout):
    """Identify the optional observation implementation independently of the frozen task."""
    checkout = Path(checkout).resolve()
    engine = Path(__file__).resolve().parents[1]
    files = {
        "camera_adapter": engine/"spatialrt_camera.py",
        "material":engine/"spatialrt_material.py",
        "lighting":engine/"spatialrt_lighting.py",
        "baker":engine/"spatialrt_bake.py",
        "interactive": engine/"interactive.py",
        "splitspace": checkout/"spatialrt/ops/splitspace.py",
        "cuda": checkout/"csrc/splitspace_kernels.cu",
        "cuda_header": checkout/"csrc/splitspace_kernels.h",
    }
    for library in sorted((checkout/"spatialrt/_bin").glob("libspatialrt_cuda*.so")):
        files[library.name] = library
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}


def collect(args):
    task = args.task.resolve()
    if args.catalog:
        rows = [r for r in read(args.catalog) if args.scene in (r["task"], r["id"])]
        if len(rows) != 1 or not rows[0].get("compiledKey"):
            raise ValueError("Select a unique published scene with a compiledKey")
        row = rows[0]
    else:
        import tomllib
        from r2s_newton.contract import digest, inventory
        metadata = tomllib.loads((task / "task.toml").read_text())
        if digest(inventory(task / "environment/sim/delivery")) != metadata["metadata"]["program_digest"]:
            raise ValueError("Harbor source differs from its exported program digest")
        row = {"task": metadata["task"]["name"]}
    instruction = (task/"instruction.md").read_text().split("## Simulator interface")[0].strip()
    oracle = getattr(args, "oracle", False)
    from . import api_routes
    from .rollout_review import review
    routes = getattr(args,"api_config",None) or os.environ.get("R2S_API_CONFIG")
    profiles=getattr(args,"resolved_api_profiles",None)
    policy = (profiles["rollout"] if profiles is not None else api_routes.profile(routes,"rollout")) if not oracle else None
    judge = profiles["judge"] if profiles is not None else api_routes.profile(routes,"judge")
    settings = args.codex_config or os.environ.get("R2S_CODEX_CONFIG")
    proxy = policy or (provider.codex_proxy_environment(Path(settings).expanduser()) if settings and not oracle else os.environ)
    if not oracle and (not proxy.get("R2S_API_KEY") or not proxy.get("R2S_BASE_URL")):
        raise ValueError("Supply the Responses proxy via environment or --codex-config")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rollout = out/"rollout"
    rollout.mkdir()
    model, effort = (policy["model"],policy["effort"]) if policy else provider.model_settings()
    cache = Path(os.environ.get("R2S_NEWTON_CACHE_DIR", Path.cwd()/".cache/newton")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    sim_image = docker("build", "-q", task / "environment/sim")
    if not args.catalog:
        sealed = json.loads(docker("run", "--rm", "--network", "none", "--entrypoint", "cat", sim_image,
                                   "/opt/frozen/compiled/manifest.json"))
        if sealed["inputs"]["twin_fingerprint"] != metadata["metadata"]["program_digest"]:
            raise ValueError("Compiled scene differs from the Harbor task")
        row["compiledKey"] = sealed["key"]
    render_args = []
    spatialrt = getattr(args, "spatialrt", None)
    if spatialrt:
        source = spatialrt.resolve()
        if not (source/"spatialrt/ops/splitspace.py").is_file():
            raise ValueError("Expected a SpatialRT source checkout")
        module = Path(__file__).resolve().parents[1]
        render_args = ["-v", f"{source}:/opt/spatialrt:ro", "-e", "PYTHONPATH=/opt/r2s-code:/opt/spatialrt"]
        location=getattr(args,"spatialrt_capsules",None)
        capsule_dir=Path(location).resolve() if location else cache/"spatialrt"
        capsule=capsule_dir/(row["compiledKey"]+".npz")
        from r2s_newton.spatialrt_cache import capsule_issue
        issue = capsule_issue(capsule, row["compiledKey"])
        if issue and getattr(args, "require_spatialrt", False) and not location:
            # Prepare the capsule with reference actions before making any policy requests.
            import tempfile
            capsule_dir.mkdir(parents=True, exist_ok=True)
            with capsule.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if capsule_issue(capsule, row["compiledKey"]):
                    with tempfile.TemporaryDirectory(dir=out, prefix=".bake-") as scratch:
                        base = ["docker", "run", "--rm", "--network", "none", "--gpus", f"device={args.gpu}",
                                "--shm-size", "2g", "-v", f"{cache}:/cache", "-v", f"{scratch}:/capture",
                                "-e", "R2S_DEFER_CAPTURE=1", "--entrypoint", "/isaac-sim/python.sh", sim_image, "-m"]
                        with (out/"spatialrt-bake.log").open("w") as log:
                            subprocess.run(base + ["r2s_newton.replay", "/opt/frozen/compiled", "/capture"],
                                           stdout=log, stderr=subprocess.STDOUT, check=True)
                            subprocess.run(base + ["r2s_newton.spatialrt_bake", "/capture", "/cache/spatialrt/"+capsule.name],
                                           stdout=log, stderr=subprocess.STDOUT, check=True)
            issue = capsule_issue(capsule, row["compiledKey"])
        if (location or getattr(args, "require_spatialrt", False)) and issue:
            raise ValueError(f"Explicit SpatialRT capsule {capsule}: {issue}")
        render_args.extend(["-e", "R2S_POLICY_CAMERA=rtx" if issue else "R2S_POLICY_CAMERA=spatialrt"])
        if not issue:
            render_args.extend(["-v",f"{capsule}:/opt/spatialrt-scene.npz:ro","-e","R2S_SPATIALRT_CAPSULE=/opt/spatialrt-scene.npz"])
        for filename in ("interactive.py", "spatialrt_camera.py","spatialrt_material.py","spatialrt_lighting.py"):
            render_args.extend(["-v", f"{module/filename}:/opt/r2s-code/r2s_newton/{filename}:ro"])
    container = docker("run", "-d", "--gpus", f"device={args.gpu}", "--shm-size=4g",
                       "-p", "127.0.0.1::8000", "-v", f"{rollout}:/data/rollout",
                       "-v", f"{cache}:/cache", *render_args, sim_image)
    try:
        manifest = json.loads(docker("exec", container, "cat", "/opt/frozen/compiled/manifest.json"))
        if manifest["key"] != row["compiledKey"]:
            raise ValueError("Harbor task and published scene have different compiled keys")
        provider.save(out/"scene.json",dict(scene=row["task"], instruction=instruction, policy_api=api_routes.identity(policy) if policy else None, compiled_key=manifest["key"], model=None if oracle else model, effort=None if oracle else effort, policy="oracle" if oracle else (policy["profile"] if policy else "astra")))
        address = docker("port", container, "8000/tcp").splitlines()[0]
        client = Client("http://"+address)
        deadline = time.monotonic()+int(os.environ.get("R2S_LIVE_START_TIMEOUT_S", "1200"))
        while time.monotonic()<deadline:
            try:
                if client.request("/health").get("ready"):
                    break
            except (URLError, ConnectionError):
                pass
            if (rollout/"result.json").exists() or docker("inspect","-f","{{.State.Running}}",container) != "true":
                raise RuntimeError("Newton failed to start; inspect simulator.log")
            time.sleep(2)
        else:
            raise TimeoutError("Newton did not become ready")
        if spatialrt:
            actual = client.describe()["observation_backend"]
            if getattr(args, "require_spatialrt", False) and actual != "spatialrt-capsule":
                raise RuntimeError(f"Simulator reported unexpected camera backend {actual}")
            provider.save(out/"camera-backend.json", dict(requested="spatialrt", actual=actual, capsule_issue=issue,
                          capsule_sha256=hashlib.sha256(capsule.read_bytes()).hexdigest() if actual=="spatialrt-capsule" else None,
                          implementation=spatialrt_fingerprint(source)))
        if oracle:
            actions = read(task / "solution/actions.json")
            obs = client.observe()
            if getattr(args, "project_oracle_limits", False):
                joints = client.describe()["action"]["joints"]
                changes = []
                for tick, action in enumerate(actions):
                    for j, (joint, value) in enumerate(zip(joints, action, strict=True)):
                        bounded = value
                        if joint["lower"] is not None:
                            bounded = max(bounded, joint["lower"])
                        if joint["upper"] is not None:
                            bounded = min(bounded, joint["upper"])
                        if bounded != value:
                            changes.append(dict(step=tick, joint=joint["name"], original=value, executed=bounded))
                            action[j] = bounded
                provider.save(out/"oracle-limit-projection.json", changes)
            for start in range(0, len(actions), 32):
                obs = client.step_chunk(actions[start:start + 32], observation=obs)["observation"]
            receipt = client.finish()
        else:
            receipt = drive(client, out, instruction, args.max_turns, proxy, model, effort)
        sealed = read(rollout/"result.json")
        if (sealed["compiled_key"] != manifest["key"] or sealed["episode_id"] != receipt["episode_id"]
                or sealed["control_steps"] != receipt["step_index"]):
            raise RuntimeError("Sealed trajectory does not match the live rollout")
    finally:
        with (out/"simulator.log").open("w") as log:
            subprocess.run(["docker","logs",container],stdout=log,stderr=subprocess.STDOUT)
        docker("rm","-f",container)
        if (out/"astra_trajectory/index.jsonl").is_file():
            provider.save(out/"usage.json",usage(out/"astra_trajectory"))
    verifier = out/"verifier"
    verifier.mkdir()
    image = docker("build","-q",task/"tests")
    docker("run","--rm","--network","none","-v",f"{rollout}:/data/rollout:ro",
           "-v",f"{verifier}:/logs/verifier",image,"/bin/bash","/tests/test.sh")
    if spatialrt and oracle and not location:
        capsule_dir.mkdir(parents=True,exist_ok=True)
        with capsule.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if capsule_issue(capsule, row["compiledKey"]):
                from r2s_newton.host import adapter_digest, frozen_adapter
                runtime = frozen_adapter(adapter_digest())
                with (out/"spatialrt-bake.log").open("w") as log:
                    subprocess.run(["docker","run","--rm","--network","none","--gpus",f"device={args.gpu}",
                        "--shm-size","2g","-v",f"{cache}:/cache","-v",f"{rollout/'evidence'}:/evidence:ro",
                        "-v",f"{runtime}:/opt/r2s-code/r2s_newton:ro","-e","PYTHONPATH=/opt/r2s-code",
                        "-e","R2S_KIT_CACHE=/cache/kit","-e","OMNI_KIT_ALLOW_ROOT=1","-e","NVIDIA_DRIVER_CAPABILITIES=all",
                        "--entrypoint","/isaac-sim/python.sh",sim_image,"-m","r2s_newton.spatialrt_bake",
                        "/evidence","/cache/spatialrt/"+capsule.name],stdout=log,stderr=subprocess.STDOUT,check=True)
    if judge:
        review(out,judge)
    return read(verifier/"eval_record.json")["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",type=Path,required=True)
    parser.add_argument("--scene",required=True)
    parser.add_argument("--task",type=Path,required=True,help="Trusted interactive Harbor export directory")
    parser.add_argument("--out",type=Path,required=True,help="Fresh private output directory")
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--project-oracle-limits",action="store_true",help="Project reference targets to the same legal joint bounds and record each change")
    parser.add_argument("--spatialrt-capsules",type=Path,help="Directory of compiled-key.npz static RTX capsules")
    parser.add_argument("--spatialrt", type=Path, help="Use a SpatialRT checkout for rigid policy observations")
    parser.add_argument("--oracle",action="store_true",help="Run the frozen reference controls through the same live endpoint")
    parser.add_argument("--max-turns",type=int,default=10)
    parser.add_argument("--api-config",type=Path,help="TOML routes for rollout and visual judge")
    parser.add_argument("--codex-config",type=Path)
    args = parser.parse_args()
    if args.max_turns < 1 or args.gpu < 0:
        parser.error("Specify a nonnegative GPU and a positive turn limit")
    print(collect(args))


if __name__ == "__main__":
    main()
