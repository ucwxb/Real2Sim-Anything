"""Resume interrupted native and Astra workers on the same scene checkpoints."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from r2s_newton.contract import Blocked, digest
from r2s_newton.render_checkpoint import find_program

from . import native_execution, native_failure, provider


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def recoverable(error):
    if "cannot import name 'part_opacity'" in error and any(name in error for name in ("r2s_newton.workflows.scene", "r2s_batch.scene")):
        from . import scene
        return callable(getattr(scene, "part_opacity", None))
    return any(reason in error for reason in (
        "Compiled inputs require the original Newton image and adapter revision",
        "nvidia-smi failed", "Invalid device specification (cuda:0): Invalid device identifier: cuda:0",
        "Newton GPU allocation failed.",
        "Non-finite GPU state at ", "Missing valid RTX RGB", "NGX DLSS Quality is required",
        "HTTP Error 429", "HTTP Error 502", "HTTP Error 503", "HTTP Error 504",
        "timed out", "Connection reset by peer", "temporarily unavailable",
    ))


def rejected_native_edit(run, error):
    """Identify review failures from before the edit fields were filtered per dataset."""
    rejected = re.fullmatch(
        r"ValueError: (next-candidate|runtime-repair|comparison): invalid model response after \d+ attempts: "
        r"(Recorded robot source frame is fixed|Invalid oracle calibration keys)", error,
    )
    if not rejected or not (run / "solution/task_spec.json").is_file():
        return False
    if rejected[1] == "runtime-repair":
        return (run / "output/failure.json").is_file()
    return (run / "output/physics.json").is_file()


def worker_active(root, module):
    lock_path = root / (".native-run.lock" if module == "native_run" else "astra/.lock")
    try:
        with lock_path.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def interrupted_native_render(run, fingerprint):
    """Recognize an interrupted capture with a checkpoint for its frozen program."""
    output = run / "output"
    if not (output / "render-checkpoint.json").is_file() or (output / "physics.json").exists():
        return False
    try:
        program, checkpoint = find_program(run, run / "solution", fingerprint)
        if checkpoint != output:
            return False
        adapter = read(program / "manifest.json")["inputs"]["adapter_hash"][:14]
        return native_execution.interrupted(run / f"replay-{adapter}.log")
    except (Blocked, OSError, ValueError, KeyError):
        return False


def interrupted_astra_replay(run):
    """Retry an interrupted execution of an existing paid Astra action."""
    if not native_execution.interrupted(run / "replay.log") or (run / "output/physics.json").is_file():
        return False
    if not (run / "solution/task_spec.json").is_file():
        return False
    try:
        response = read(run / "action.json").get("response")
        if not isinstance(response, str) or not response or Path(response).name != response:
            return False
        return read(run / "astra_trajectory" / f"{response}.response.json").get("status") == "completed"
    except (OSError, ValueError):
        return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    batch=parser.parse_args().out.resolve()
    selected=read(batch/"selected-scenes.json")
    children={}
    with (batch/".recovery.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            finished=0
            for name in selected:
                for module,relative in (("native_run","rollout-status.json"),("astra_rollout","astra/status.json")):
                    root=batch/name
                    status=read(root/relative)
                    if status.get("status") in ("accepted","round_limit","passed","attempt_limit"):
                        finished+=1
                        continue
                    key=(module,name)
                    if key in children and children[key].poll() is None:
                        continue
                    if status.get("status")!="blocked":
                        continue
                    if worker_active(root, module):
                        continue
                    run = (root / f"round-{status.get('round',0):02d}" if module=="native_run"
                           else root / "astra" / f"attempt-{status.get('attempt',0):02d}")
                    detail=native_failure.runtime_detail(run/"output") or ""
                    error = status.get("error", "")
                    rejected = module == "native_run" and rejected_native_edit(run, error)
                    interrupted = False
                    if not detail:
                        if module == "native_run" and error == "RuntimeError: Newton runtime exited 1":
                            interrupted = interrupted_native_render(run, digest(read(root / "input.json")))
                        elif module == "astra_rollout" and error in (
                                "RuntimeError: Newton execution: exit 1", "RuntimeError: Newton execution: exit 143"):
                            interrupted = interrupted_astra_replay(run)
                    if not (rejected or interrupted or recoverable(error) or recoverable(detail) or native_failure.scene_failure(run/"output")):
                        continue
                    file=root/(module+"-recovery.json")
                    last=read(file)
                    failure=[status.get("round"), status.get("attempt"), status["error"]]
                    same_failure = last.get("failure") == failure
                    repeats = last.get("count", 0) if same_failure else 0
                    limit = 1 if rejected else 3
                    if repeats >= limit or (same_failure and time.time() < last.get("next_try", 0)):
                        continue
                    resume = rejected or (module == "native_run" and interrupted)
                    provider.save(file,dict(failure=failure,count=repeats+1,next_try=time.time()+60*2**repeats,
                                            mode="frozen_round" if resume else "recovery"))
                    with (root/(module+"-recovery.log")).open("a") as out:
                        args = [sys.executable,"-u","-m","r2s_newton.workflows."+module,"--out",str(batch),"--scene",name]
                        if resume:
                            args.append("--resume-blocked")
                        children[key]=subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out,
                                                       stderr=subprocess.STDOUT, start_new_session=True)
            if finished==len(selected)*2:
                return
            time.sleep(45)


if __name__=="__main__":
    main()
