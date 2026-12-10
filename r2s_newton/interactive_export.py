"""Package a Newton delivery with a Harbor simulator sidecar and an independent grader."""

import json
from pathlib import Path
import re
import shutil
import tempfile

import tomli_w

from . import IMAGE
from .contract import Blocked, digest, inventory, read_spec, write_json
from .host import PACKAGE, USD_PYTHON, adapter_digest, local


CLIENT_GUIDE = """
## Simulator interface

Use `roboenv describe` for the joint order, command bounds and episode budget.
Use `roboenv observe --images /tmp/frames` for the current joint state and RGB frames.
Submit a joint position target with `roboenv step --action '[...]' --repeat 1`,
or a JSON list of targets with `roboenv step-chunk --file actions.json`.
Use `roboenv finish` after completing the task to seal the executed trajectory.
Python programs can use `from roboenv_client import Client`.
"""


def export_interactive(source, verifier, output, task_id, *, instruction, timeout, verifier_inputs=()):
    source = source.resolve(strict=True)
    task_dir = local(output)
    if output.is_symlink() or task_dir.exists() or task_dir.is_relative_to(source):
        raise Blocked("Use a fresh interactive Harbor output directory")
    if not verifier.is_file() or verifier.is_symlink():
        raise Blocked("A trusted task verifier is required")
    if "/" not in task_id:
        task_id = f"newton/{task_id}"
    if ".." in task_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", task_id):
        raise ValueError("Invalid Harbor task ID")
    if not isinstance(timeout, int) or timeout < 1:
        raise ValueError("The task timeout must be positive")
    spec = read_spec(source)
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in spec["cameras"]):
        raise ValueError("Invalid interactive camera name")
    if not spec["robots"] or not spec["controls"]:
        raise Blocked("Interactive export requires an actuated Newton scene with reference controls")
    if Path(spec["controls"]).suffix not in (".npz", ".json"):
        raise Blocked("Reference controls must be NPZ or JSON")
    text = instruction.read_text(encoding="utf-8") if instruction else ""
    if not text.strip():
        raise ValueError("Supply a scene instruction for the agent")
    program_digest = digest(inventory(source))
    adapter_hash = adapter_digest()
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=task_dir.parent, prefix=".interactive-") as tmp:
        root = Path(tmp) / "task"
        environment, tests, solution = (root / name for name in ("environment", "tests", "solution"))
        sim = environment / "sim"
        sim.mkdir(parents=True)
        tests.mkdir()
        solution.mkdir()
        (root / "instruction.md").write_text(text.rstrip() + "\n" + CLIENT_GUIDE)
        config = {
            "schema_version": "1.4",
            "task": {"name": task_id, "description": "Interactive Newton manipulation"},
            "metadata": {"backend": "newton", "program_digest": program_digest},
            "artifacts": [{"source": "/data/rollout", "service": "sim"}],
            "agent": {"timeout_sec": float(timeout)},
            "environment": {"cpus": 4, "memory_mb": 4096},
            "verifier": {"environment_mode": "separate", "timeout_sec": 180.0,
                         "environment": {"cpus": 4, "memory_mb": 8192}},
        }
        (root / "task.toml").write_text(tomli_w.dumps(config))
        # Docker contexts give the agent neither the USD in sim/ nor the task-specific verifier.
        (environment / ".dockerignore").write_text("sim/\n")
        shutil.copyfile(PACKAGE / "roboenv_client.py", environment / "roboenv_client.py")
        (environment / "roboenv").write_text("#!/bin/sh\nexec python3 -m roboenv_client \"$@\"\n")
        (environment / "Dockerfile").write_text(
            "FROM python:3.11-slim-bookworm\nWORKDIR /app\nCOPY roboenv_client.py /usr/local/lib/python3.11/site-packages/\n"
            "COPY --chmod=755 roboenv /usr/local/bin/roboenv\n")
        (sim / "Dockerfile").write_text(
            f"FROM {IMAGE}\nUSER root\n"
            "COPY r2s_newton /opt/r2s-code/r2s_newton\nCOPY delivery /opt/delivery\n"
            "ENV PYTHONPATH=/opt/r2s-code PXR_WORK_THREAD_LIMIT=1 OMNI_KIT_ALLOW_ROOT=1 "
            "PYTHONDONTWRITEBYTECODE=1 NVIDIA_DRIVER_CAPABILITIES=all R2S_SEED=0 "
            "WARP_CACHE_PATH=/cache/warp R2S_KIT_CACHE=/cache/kit\n"
            "RUN mkdir -p /opt/frozen /data/rollout\n"
            + "RUN " + json.dumps(["/bin/bash", "-c", USD_PYTHON, "_", "-m", "r2s_newton.compiler",
                                   "/opt/delivery", "/opt/frozen/compiled", program_digest, "", adapter_hash,
                                   "--expected-program-digest", program_digest]) + "\n"
            "ENTRYPOINT []\nCMD [\"/isaac-sim/python.sh\", \"-m\", \"r2s_newton.interactive\", "
            "\"/opt/frozen/compiled\", \"/data/rollout\"]\n")
        gpu = {"driver": "nvidia", "device_ids": ["${ROBOENV_GPU_DEVICE:-0}"], "capabilities": ["gpu"]}
        write_json(environment / "docker-compose.yaml", {"services": {
            "main": {"depends_on": {"sim": {"condition": "service_healthy"}}},
            "sim": {"build": {"context": "./sim"}, "shm_size": "4gb", "volumes": ["newton-cache:/cache"],
                    "healthcheck": {"test": ["CMD", "/isaac-sim/kit/python/bin/python3", "-c",
                                              "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"],
                                    "interval": "3s", "timeout": "4s", "retries": 100},
                    "deploy": {"resources": {"reservations": {"devices": [gpu]}}}},
        }, "volumes": {"newton-cache": {}}})
        shutil.copytree(source, sim / "delivery", symlinks=True)
        if digest(inventory(sim / "delivery")) != program_digest:
            raise Blocked("Delivery changed during snapshot")
        for folder in (sim, tests):
            shutil.copytree(PACKAGE, folder / "r2s_newton", ignore=shutil.ignore_patterns("__pycache__"))
        trusted = tests / "verifier"
        trusted.mkdir()
        shutil.copyfile(verifier, trusted / "verify.py")
        bindings = [verifier.with_name(name) for name in spec["evidence"].get("binding_files", [])]
        for asset in [*bindings, *verifier_inputs]:
            if not asset.is_file() or asset.is_symlink():
                raise Blocked(f"Original verifier input is missing: {asset.name}")
            destination = trusted / asset.name
            if destination.exists():
                raise Blocked(f"Duplicate verifier input: {asset.name}")
            shutil.copyfile(asset, destination)
        write_json(tests / "task_spec.json", {"program_digest": program_digest, "task": spec})
        (tests / "Dockerfile").write_text(
            f"FROM {IMAGE}\nUSER root\nCOPY r2s_newton /opt/r2s-code/r2s_newton\n"
            "COPY test.sh task_spec.json /tests/\nCOPY verifier /tests/verifier\n"
            "ENV PYTHONPATH=/opt/r2s-code\n"
            "HEALTHCHECK --interval=2s --timeout=2s --retries=10 "
            "CMD test -x /isaac-sim/python.sh && test -x /tests/test.sh\n"
            "ENTRYPOINT []\n")
        (tests / "test.sh").write_text(
            "#!/bin/bash\nset -euo pipefail\nexec /isaac-sim/python.sh -m r2s_newton.interactive_grade "
            "/data/rollout /logs/verifier /tests/task_spec.json /tests/verifier/verify.py\n")
        (tests / "test.sh").chmod(0o755)
        # Oracle uses the public client. Only the solution directory contains these targets.
        import numpy as np
        reference = sim / "delivery" / spec["controls"]
        if reference.suffix == ".npz":
            with np.load(reference, allow_pickle=False) as trajectory:
                actions = trajectory["controls"].tolist()
        else:
            actions = json.loads(reference.read_text())
        values = np.asarray(actions, dtype=float)
        expected = (spec["steps"] // spec["control_stride"], sum(len(robot["dofs"]) for robot in spec["robots"]))
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Expected finite reference controls with shape {expected}")
        write_json(solution / "actions.json", actions)
        (solution / "solve.sh").write_text(
            "#!/bin/bash\nset -euo pipefail\n"
            "cd /solution\n"
            "python3 - <<'PYORACLE'\n"
            "import json\nfrom roboenv_client import Client\n"
            "client = Client()\nactions = json.load(open('actions.json'))\nobservation = client.observe()\n"
            "for start in range(0, len(actions), 128):\n"
            "    observation = client.step_chunk(actions[start:start+128], observation=observation)['observation']\n"
            "client.finish()\nPYORACLE\n")
        (solution / "solve.sh").chmod(0o755)
        write_json(root / "checksums.json", inventory(root))
        root.rename(task_dir)
    return task_dir
