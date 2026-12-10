"""Package a Newton delivery or compiled replay as a Harbor 1.4 task."""

import json
from pathlib import Path
import re
import shutil
import tempfile

import tomli_w

from . import IMAGE
from .contract import Blocked, checked_compiled, digest, inventory, read_spec, write_json
from .host import PACKAGE, USD_PYTHON, adapter_digest, image_id, local


TEST = '''#!/bin/bash
set -euo pipefail
export PYTHONPATH=/opt/r2s-code PYTHONDONTWRITEBYTECODE=1 PXR_WORK_THREAD_LIMIT=1
export OMNI_KIT_ALLOW_ROOT=1 R2S_SEED=0
export WARP_CACHE_PATH=/tmp/r2s-warp R2S_KIT_CACHE=/tmp/r2s-kit
logs=/logs/verifier
mkdir -p "$logs"
rm -f "$logs/reward.json" "$logs/eval_record.json"
output=$(mktemp -d "$logs/evidence.XXXXXX")
if ! nvidia-smi -L > "$logs/gpu.log" 2>&1 || [ "$(grep -c '^GPU ' "$logs/gpu.log")" -ne 1 ] || ! grep -q 'RTX' "$logs/gpu.log"; then
    printf '%s\\n' '{"status":"BLOCKED","detail":"Bind one idle RTX GPU before running this verifier"}' > "$logs/eval_record.json"
    exit 2
fi
if [ -x /tests/generate-controls.sh ]; then
    /tests/generate-controls.sh "$output"
    controls=(--controls "$output/controls.json")
else
    controls=()
fi
set +e
timeout --kill-after=15s @REPLAY_TIMEOUT@s /isaac-sim/python.sh -m r2s_newton.replay \
    /opt/frozen/newton_compiled "$output" "${controls[@]}" > "$logs/replay.log" 2>&1
status=$?
set -e
if [ "$status" -ne 0 ]; then
    if [ -e "$output/failure.json" ]; then
        cp "$output/failure.json" "$logs/eval_record.json"
    else
        printf '{"status":"FAILED","exit_code":%s}\\n' "$status" > "$logs/eval_record.json"
    fi
    exit "$status"
fi
exec /isaac-sim/python.sh -m r2s_newton.verify \
    /opt/frozen/newton_compiled /tests/verifier/verify.py "$output" "$logs"
'''

CONTROLS = '''#!/bin/bash
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
chmod 777 "$scratch"
cd /opt/frozen/newton_compiled/source
timeout --kill-after=5s 120s setpriv --reuid=65534 --regid=1234 --clear-groups \
    env HOME="$scratch" R2S_OUTPUT_DIR="$scratch" /isaac-sim/python.sh ./run.py
test -f "$scratch/controls.json" && test ! -L "$scratch/controls.json"
cp -- "$scratch/controls.json" "$1/controls.json"
'''


def export(compiled, verifier, output, task_id, *, replay_timeout=300, instruction=None):
    compiled = compiled.resolve(strict=True)
    manifest = checked_compiled(compiled)
    inputs = manifest["inputs"]
    if inputs["adapter_hash"] != adapter_digest():
        raise Blocked("Compile again with the adapter being exported")
    if inputs["image_id"] != image_id():
        raise Blocked("Export with the original Newton image")
    metadata = {"compiled_key": manifest["key"], "newton_image_id": inputs["image_id"]}
    return _export_task(compiled, verifier, output, task_id, inputs["task"], metadata,
                        replay_timeout=replay_timeout, instruction=instruction)


def export_delivery(source, verifier, output, task_id, *, replay_timeout=300, instruction=None,
                    fingerprint=None):
    source = source.resolve(strict=True)
    program_digest = digest(inventory(source))
    code_hash = adapter_digest()
    metadata = {"delivery_fingerprint": fingerprint or program_digest,
                "program_digest": program_digest, "adapter_hash": code_hash}
    compile_command = ["/bin/bash", "-c", USD_PYTHON, "_", "-m", "r2s_newton.compiler",
                       "/opt/delivery", "/opt/frozen/newton_compiled", metadata["delivery_fingerprint"],
                       "", code_hash, "--expected-program-digest", program_digest]
    return _export_task(source, verifier, output, task_id, None, metadata, replay_timeout=replay_timeout,
                        instruction=instruction, compile_command=compile_command)


def _export_task(source, verifier, output, task_id, spec, metadata, *, replay_timeout, instruction,
                 compile_command=None):
    if replay_timeout < 1:
        raise ValueError("Harbor replay timeout must be positive")
    if "/" not in task_id:
        task_id = f"newton/{task_id}"
    if ".." in task_id or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", task_id) is None:
        raise ValueError("Harbor task ID must use org/name with letters, digits, dots, hyphens and underscores")
    verifier, task_dir = verifier.absolute(), local(output)
    if (output.is_symlink() or task_dir.exists() or task_dir.is_relative_to(source)
            or not verifier.is_file() or verifier.is_symlink()):
        raise Blocked("Use a fresh Harbor output and a trusted original verifier")
    if instruction is None:
        instructions = "# Newton replay\n\nReproduce the frozen USD simulation.\n"
    else:
        instructions = instruction.read_text(encoding="utf-8")
        if not instructions.strip():
            raise ValueError("Harbor task instruction is empty")
    compile_stage = ""
    scene_copy = "COPY newton_compiled /opt/frozen/newton_compiled\n"
    scene_dir = "newton_compiled"
    if compile_command is not None:
        scene_dir = "delivery"
        compile_stage = (f"FROM {IMAGE} AS compile\nUSER root\n"
                         "COPY r2s_newton /opt/r2s-code/r2s_newton\n"
                         "COPY delivery /opt/delivery\n"
                         "ENV PXR_WORK_THREAD_LIMIT=1 PYTHONDONTWRITEBYTECODE=1\n"
                         "RUN mkdir -p /opt/frozen/newton_compiled\n"
                         f"RUN {json.dumps(compile_command)}\n")
        scene_copy = "COPY --from=compile /opt/frozen/newton_compiled /opt/frozen/newton_compiled\n"
    metadata = {"backend": "newton", "newton_image": IMAGE, **metadata}
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=task_dir.parent, prefix=".harbor-") as temporary:
        root = Path(temporary) / "task"
        tests = root / "tests"
        tests.mkdir(parents=True)
        environment = root / "environment"
        environment.mkdir()
        (root / "instruction.md").write_text(instructions, encoding="utf-8", newline="\n")
        config = {
            "schema_version": "1.4",
            "task": {"name": task_id, "description": "Frozen Newton GPU replay"},
            "metadata": metadata,
            "environment": {"network_mode": "no-network", "cpus": 4, "memory_mb": 8192},
            "verifier": {"timeout_sec": float(replay_timeout + 120), "environment_mode": "separate",
                         "environment": {"network_mode": "no-network", "gpus": 1,
                                         "cpus": 8, "memory_mb": 16384}},
        }
        (root / "task.toml").write_text(tomli_w.dumps(config), encoding="utf-8", newline="\n")
        (environment / "Dockerfile").write_text(f"FROM {IMAGE}\nWORKDIR /app\nENTRYPOINT []\n",
                                               encoding="utf-8", newline="\n")
        (tests / "Dockerfile").write_text(
            f"{compile_stage}FROM {IMAGE}\nUSER root\nWORKDIR /app\n"
            "ENV NVIDIA_DRIVER_CAPABILITIES=all\n"
            "COPY r2s_newton /opt/r2s-code/r2s_newton\n"
            f"{scene_copy}COPY *.sh /tests/\n"
            "COPY verifier /tests/verifier\n"
            "RUN chmod +x /tests/*.sh && chmod -R a-w /opt/frozen /opt/r2s-code /tests "
            "&& chmod 500 /tests/verifier\n"
            "ENTRYPOINT []\nCMD [\"/bin/bash\", \"/tests/test.sh\"]\n", encoding="utf-8", newline="\n")
        shutil.copytree(PACKAGE, tests / "r2s_newton", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(source, tests / scene_dir, symlinks=True)
        if compile_command is None:
            if checked_compiled(tests / scene_dir)["key"] != metadata["compiled_key"]:
                raise Blocked("Compiled directory changed during snapshot")
        else:
            if digest(inventory(tests / scene_dir)) != metadata["program_digest"]:
                raise Blocked("Delivery changed during snapshot")
            spec = read_spec(tests / scene_dir)
        trusted = tests / "verifier"
        trusted.mkdir()
        shutil.copyfile(verifier, trusted / "verify.py")
        for name in spec["evidence"].get("binding_files", []):
            asset = verifier.with_name(name)
            if not asset.is_file() or asset.is_symlink():
                raise Blocked(f"Original verifier input is missing: {name}")
            shutil.copyfile(asset, trusted / name)
        (tests / "test.sh").write_text(TEST.replace("@REPLAY_TIMEOUT@", str(replay_timeout)),
                                       encoding="utf-8", newline="\n")
        (tests / "test.sh").chmod(0o755)
        if spec["robots"] and spec["controls"] is None:
            (tests / "generate-controls.sh").write_text(CONTROLS, encoding="utf-8", newline="\n")
            (tests / "generate-controls.sh").chmod(0o755)
        provenance = root / "provenance"
        provenance.mkdir()
        write_json(provenance / "harbor-export.json", {"task_id": task_id, "scene": f"tests/{scene_dir}", **metadata})
        write_json(root / "checksums.json", inventory(root))
        root.rename(task_dir)
    return task_dir
