"""Host-side CPU compiler and single-GPU container lifecycle."""

from contextlib import contextmanager, ExitStack
import csv
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from . import IMAGE
from .contract import Blocked, checked_compiled, digest, inventory, read_spec

ROOT = Path(os.environ.get("R2S_NEWTON_WORK_DIR", Path.cwd())).resolve()
PACKAGE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("R2S_NEWTON_CACHE_DIR", ROOT / ".cache/newton")).resolve()
DOCKER = os.environ.get("R2S_NEWTON_DOCKER", "docker")
TIMEOUT = "timeout"
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}\Z")
USD_PYTHON = '''
set -eu
usd=(/isaac-sim/extscache/omni.usd.libs-*)
numpy=(/isaac-sim/extscache/omni.kit.pip_archive-*/pip_prebundle/numpy)
export PYTHONPATH="/opt/r2s-code:${usd[0]}:/isaac-sim/exts/omni.pip.compute/pip_prebundle:${numpy[0]%/numpy}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${usd[0]}/bin:/isaac-sim/kit:/isaac-sim/kit/python/lib"
exec /isaac-sim/kit/python/bin/python3 "$@"
'''


def local(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise Blocked(f"Path must be inside the isolated project: {path}")
    return path


def command_output(args):
    try:
        return subprocess.run(args, text=True, capture_output=True, check=True, timeout=20).stdout
    except (subprocess.SubprocessError, OSError) as error:
        raise Blocked(f"{args[0]} failed: {getattr(error, 'stderr', '') or error}") from error


def image_id():
    ident = command_output([DOCKER, "image", "inspect", "--format", "{{.Id}}", IMAGE]).strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", ident):
        raise Blocked(f"Docker did not resolve the pinned image: {ident}")
    return ident


def idle_devices(gpus, *, min_free_mib=16384):
    eligible = []
    for index, uuid, model, used, free, utilization in csv.reader(gpus.splitlines(), skipinitialspace=True):
        if (GPU_UUID.fullmatch(uuid) and "RTX" in model
                and all(value.isdigit() for value in (index, used, free, utilization))
                and int(free) >= min_free_mib and int(utilization) <= 10):
            eligible.append((int(used), int(index), uuid))
    return [uuid for _, _, uuid in sorted(eligible)]


def gpu_inventory():
    import fcntl

    lock_root = ROOT / ".tmp" / "gpu"
    lock_root.mkdir(parents=True, exist_ok=True)
    snapshot = lock_root / "inventory.csv"
    with (lock_root / "inventory.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if snapshot.exists() and time.time() - snapshot.stat().st_mtime < 2:
            return snapshot.read_text()
        current = command_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu",
                                  "--format=csv,noheader,nounits"])
        snapshot.write_text(current)
        return current


@contextmanager
def reserve_gpu(*, min_free_mib=16384):
    import fcntl

    lock_root = ROOT / ".tmp" / "gpu"
    lock_root.mkdir(parents=True, exist_ok=True)
    for uuid in idle_devices(gpu_inventory(), min_free_mib=min_free_mib):
        with (lock_root / uuid).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if uuid in idle_devices(gpu_inventory(), min_free_mib=min_free_mib):
                yield uuid
                return
    raise Blocked(f"No available RTX GPU (requires at least {min_free_mib} MiB free and at most 10% utilization)")


def first_gpu_waiter(queue, ticket):
    import fcntl

    for entry in sorted(queue.glob("*.wait")):
        if entry == ticket:
            return True
        try:
            handle = entry.open("r")
        except FileNotFoundError:
            continue
        with handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            # The owning process exited before it could remove its ticket.
            entry.unlink(missing_ok=True)
    return False


@contextmanager
def queued_gpu(output, wait_seconds, *, min_free_mib=16384):
    """Grant free devices in arrival order without interrupting active GPU users."""
    import fcntl

    queue = ROOT / ".tmp/gpu/queue"
    queue.mkdir(parents=True, exist_ok=True)
    stem = f"{time.monotonic_ns():020d}-{uuid4().hex}"
    ticket = queue / (stem + ".wait")
    staging = queue / (stem + ".tmp")
    deadline = time.monotonic() + wait_seconds
    with ExitStack() as ownership, staging.open("x") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            handle.write(f"{os.getpid()} {output}\n")
            handle.flush()
            staging.rename(ticket)
            while True:
                if first_gpu_waiter(queue, ticket):
                    try:
                        device = ownership.enter_context(reserve_gpu(min_free_mib=min_free_mib))
                        break
                    except Blocked as exc:
                        if "No available RTX" not in str(exc) and "nvidia-smi failed" not in str(exc):
                            raise
                if time.monotonic() >= deadline:
                    raise Blocked("GPU queue deadline exceeded")
                time.sleep(2.)
            ticket.unlink(missing_ok=True)
            yield device
        finally:
            staging.unlink(missing_ok=True)
            ticket.unlink(missing_ok=True)


def bind(source, dest, *, readonly=True):
    source = Path(source).resolve(strict=True) if readonly else local(source)
    return mount_path(source, dest, readonly=readonly)


def mount_path(source, dest, *, readonly):
    if any(char in str(source) for char in ',"\n'):
        raise Blocked(f"Unsupported Docker mount path: {source}")
    return ["--mount", f"type=bind,source={source},target={dest}" + (",readonly" if readonly else "")]


def cache_mounts(prefix):
    mounts = []
    for name in ("kit", "warp"):
        path = CACHE / name
        path.mkdir(parents=True, exist_ok=True)
        mounts += mount_path(path, f"{prefix}{name}", readonly=False)
    return mounts


def container_command(image, entry, args, timeout, cidfile, *, gpu=None, mounts=(), env=None,
                      read_only=True, user=None, capabilities=()):
    command = [TIMEOUT, "--kill-after=15s", f"{timeout:g}s", DOCKER, "run", "--rm", "--init",
               "--name", f"r2s-newton-{uuid4().hex}", "--cidfile", str(cidfile), "--network", "none",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,exec,mode=1777"]
    if read_only:
        command.append("--read-only")
    if user is not None:
        command += ["--user", user]
    for capability in capabilities:
        command += ["--cap-add", capability]
    if gpu is not None:
        if not GPU_UUID.fullmatch(gpu):
            raise Blocked(f"A single RTX GPU UUID is required: {gpu!r}")
        command += ["--gpus", f'"device={gpu}"']
    for key, value in (env or {}).items():
        command += ["--env", f"{key}={value}"]
    return [*command, *mounts, "--entrypoint", entry, image, *args]


def run_container(image, entry, args, log, timeout, *, stream_output=False, **kwargs):
    log = local(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / ".tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp", prefix="docker-") as temp:
        cidfile = Path(temp) / "cid"
        kwargs.setdefault("user", f"{os.getuid()}:1234")
        cmd = container_command(image, entry, args, timeout, cidfile, **kwargs)
        code = None
        try:
            with log.open("w") as stream:
                command_line = "DOCKER_COMMAND=" + shlex.join(cmd)
                print(command_line, file=stream, flush=True)
                if kwargs.get("gpu"):
                    print(f"GPU_UUID={kwargs['gpu']}", file=stream, flush=True)
                if stream_output:
                    print(command_line, flush=True)
                    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                        for line in child.stdout:
                            stream.buffer.write(line)
                            stream.flush()
                            sys.stdout.buffer.write(line)
                            sys.stdout.flush()
                        code = child.wait()
                else:
                    code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
        finally:
            # A successful `docker run --rm` owns its own removal. A cleanup
            # failure after an interrupted run must preserve the replay error.
            if code != 0 and cidfile.is_file():
                cid = cidfile.read_text().strip()
                if re.fullmatch(r"[0-9a-f]{64}", cid):
                    try:
                        subprocess.run([DOCKER, "container", "rm", "-f", cid], timeout=20,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        print(f"Newton container cleanup failed for {cid}: {exc}", file=sys.stderr, flush=True)
    return code


def adapter_digest():
    return digest({name: value for name, value in inventory(PACKAGE).items()
                   if name.endswith(".py") and "/__pycache__/" not in name})


def frozen_adapter(key):
    """Mount the exact compiler/runtime Python revision recorded in this program."""
    import fcntl

    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise Blocked("Invalid Newton adapter fingerprint")
    base = ROOT / ".tmp" / "adapter-snapshots"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / key
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            if digest(inventory(dest)) != key:
                raise Blocked("Stored Newton adapter fingerprint mismatch")
            return dest
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            candidate = Path(tmp) / "r2s_newton"
            candidate.mkdir()
            for py in PACKAGE.rglob("*.py"):
                other = candidate / py.relative_to(PACKAGE)
                other.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(py, other)
            if digest(inventory(candidate)) != key:
                raise Blocked("Compiled inputs require the original Newton image and adapter revision")
            candidate.rename(dest)
    return dest


def compile_program(source, output, fingerprint, log, *, ident=None, timeout=120):
    import fcntl

    source, output = source.resolve(strict=True), local(output)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise Blocked("Compiler output must be separate from the delivery")
    ident = ident or image_id()
    code_hash = adapter_digest()
    inputs = dict(twin_fingerprint=fingerprint, program=inventory(source), task=read_spec(source),
                  image_id=ident, adapter_hash=code_hash)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_root = ROOT / ".tmp" / "compile-locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / digest(str(output))).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            manifest = checked_compiled(output)
            if any(manifest["inputs"][key] != value for key, value in inputs.items()):
                raise Blocked("Existing compiled directory has different inputs; use a new output")
            return manifest
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".compile-") as temp:
            staging = Path(temp) / "result"
            staging.mkdir()
            mounts = [*bind(source, "/delivery"), *bind(staging, "/compiled", readonly=False),
                      *bind(frozen_adapter(code_hash), "/opt/r2s-code/r2s_newton")]
            code = run_container(ident, "/bin/bash", ["-c", USD_PYTHON, "_", "-m", "r2s_newton.compiler",
                                                      "/delivery", "/compiled",
                                                      fingerprint, ident, code_hash], log, timeout,
                                 mounts=mounts, env={"PXR_WORK_THREAD_LIMIT": "1", "PYTHONDONTWRITEBYTECODE": "1"})
            if code:
                lines = [line for line in log.read_text(errors="replace").splitlines() if line.startswith("BLOCKED:")]
                detail = lines[-1].removeprefix("BLOCKED: ") if lines else f"Compiler exited {code}"
                raise Blocked(f"{detail} (log {log})")
            manifest = checked_compiled(staging)
            if any(manifest["inputs"][key] != value for key, value in inputs.items()):
                raise Blocked("Compiler snapshot does not match the requested inputs")
            staging.rename(output)
            return manifest


def execute(compiled, output, log, *, timeout=300, seed=0, stream_output=False, render_from=None,
            gpu_wait_seconds=None, diagnostic_frames=None, vessel_reference=None, render_diagnostic_from=None,
            full_cloth_boundary=False, render_external_cloth=None, render_min_free_mib=None,
            renderer=None, spatialrt_dir=None):
    from . import render_backend
    backend = renderer or os.environ.get("R2S_RENDERER", "rtx")
    spatial = render_backend.settings(backend, spatialrt_dir)
    if render_diagnostic_from is not None and any(
            mode is not None for mode in (render_from,diagnostic_frames,vessel_reference)):
        raise ValueError("A sealed diagnostic capture cannot run new physics or use a full replay checkpoint")
    if render_min_free_mib is not None and (
            render_from is None or type(render_min_free_mib) is not int or not 8192 <= render_min_free_mib <= 16384):
        raise ValueError("A custom render memory floor requires a full checkpoint and 8192–16384 MiB")
    compiled, output = compiled.resolve(strict=True), local(output)
    manifest = checked_compiled(compiled)
    ident = image_id()
    if manifest["inputs"]["image_id"] != ident:
        raise Blocked("Compiled inputs require the original Newton image and adapter revision")
    adapter = frozen_adapter(manifest["inputs"]["adapter_hash"])
    spec = manifest["inputs"]["task"]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise Blocked("Replay output must be empty")
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp", prefix="controls-") as temp:
        controls = Path(temp)
        min_free_mib = 16384 if render_min_free_mib is None else render_min_free_mib
        if gpu_wait_seconds is None:
            reservation = reserve_gpu(min_free_mib=min_free_mib)
        else:
            reservation = queued_gpu(output, gpu_wait_seconds, min_free_mib=min_free_mib)
        with reservation as gpu:
            if spec["robots"] and spec["controls"] is None:
                code = run_container(ident, "/bin/bash", ["-ec", "cd /delivery && exec /isaac-sim/python.sh ./run.py"],
                                     log.with_name("controls.log"), min(timeout, 120),
                                     mounts=[*bind(compiled / "source", "/delivery"),
                                             *bind(controls, "/controls", readonly=False)],
                                     env={"HOME": "/tmp", "R2S_OUTPUT_DIR": "/controls", "R2S_SEED": str(seed),
                                          "PYTHONDONTWRITEBYTECODE": "1"})
                target = controls / "controls.json"
                if code or not target.is_file() or target.is_symlink():
                    raise ValueError("run.py must emit controls.json in R2S_OUTPUT_DIR")
            mounts = [*bind(compiled, "/compiled"), *bind(output, "/output", readonly=False),
                      *bind(adapter, "/opt/r2s-code/r2s_newton")]
            args = ["-m", "r2s_newton.replay", "/compiled", "/output"]
            if render_from is not None:
                mounts += bind(local(render_from), "/checkpoint")
                args += ["--render-from", "/checkpoint"]
            if render_diagnostic_from is not None:
                mounts += bind(local(render_diagnostic_from), "/checkpoint")
                args += ["--render-diagnostic-from", "/checkpoint"]
            if diagnostic_frames is not None:
                args += ["--diagnostic-frames",str(diagnostic_frames)]
            if full_cloth_boundary:
                args += ["--full-cloth-boundary"]
            if render_external_cloth is not None:
                mounts += bind(local(render_external_cloth),"/external-cloth")
                args += ["--render-external-cloth","/external-cloth"]
            if vessel_reference is not None:
                mounts += bind(local(vessel_reference), "/vessel-reference.npz")
                args += ["--vessel-reference", "/vessel-reference.npz"]
            if (controls / "controls.json").is_file():
                mounts += bind(controls, "/controls")
                args += ["--controls", "/controls/controls.json"]
            mounts += cache_mounts("/cache/")
            environment = {"PXR_WORK_THREAD_LIMIT": "1", "PYTHONPATH": "/opt/r2s-code",
                           "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp", "NVIDIA_DRIVER_CAPABILITIES": "all",
                           "OMNI_KIT_ALLOW_ROOT": "1", "R2S_SEED": str(seed),
                           "WARP_CACHE_PATH": "/cache/warp", "R2S_KIT_CACHE": "/cache/kit"}
            deferred = spatial is not None and diagnostic_frames is None and not full_cloth_boundary
            if deferred and render_external_cloth is not None:
                raise ValueError("External cloth previews require the RTX backend")
            if deferred:
                environment["R2S_DEFER_CAPTURE"] = "1"
            status = run_container(ident, "/isaac-sim/python.sh", args, log, timeout, mounts=mounts, gpu=gpu,
                                   stream_output=stream_output, env=environment)
            if status or not deferred:
                return status
            capsules = CACHE / "spatialrt"
            capsules.mkdir(parents=True, exist_ok=True)
            mounts += bind(spatial, "/opt/spatialrt") + mount_path(capsules, "/capsules", readonly=False)
            environment["PYTHONPATH"] += ":/opt/spatialrt"

            def launch(module, arguments):
                logfile = log.with_name(log.stem + "-" + module + ".log")
                entry, command = "/isaac-sim/python.sh", ["-m", "r2s_newton." + module, *arguments]
                if module == "spatialrt_replay":
                    entry = "/bin/bash"
                    command = ["-ec", """
usd=(/isaac-sim/extscache/omni.usd.libs-*)
export PYTHONPATH="${usd[0]}:${PYTHONPATH}"
export LD_LIBRARY_PATH="${usd[0]}/bin:${LD_LIBRARY_PATH:-}"
exec /isaac-sim/python.sh "$@"
""", "_", *command]
                code = run_container(ident, entry, command, logfile, timeout, mounts=mounts, gpu=gpu, env=environment)
                if code:
                    raise Blocked(f"{module} returned {code}. See {logfile}")
            report = "diagnostic-render.json" if render_diagnostic_from is not None else "physics.json"
            render_backend.render(output, CACHE, spec, manifest["key"], launch, report=report)
            return 0
