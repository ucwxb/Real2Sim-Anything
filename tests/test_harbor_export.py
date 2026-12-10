import argparse
import json
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from r2s_newton.contract import Blocked

from real2sim import Pipeline
from r2s_newton.contract import digest, inventory, read_json, read_spec, write_json
from r2s_newton.host import ROOT, adapter_digest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/ball_drop"


class HarborExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def export(self, delivery, verifier, out, *options):
        p = argparse.ArgumentParser()
        p.add_argument("--task-id")
        p.add_argument("--instruction", type=Path)
        args = p.parse_args(options)
        self.assertEqual(out.name, "harbor")
        return Pipeline(out.parent).export(delivery, verifier, **vars(args))

    def test_scene_package_freezes_instruction_assets_and_verifier(self):
        out = self.root / "harbor"
        with patch("r2s_newton.exporter.image_id", side_effect=AssertionError("Docker required for export")):
            self.export(EXAMPLE, EXAMPLE / "verify.py", out)
        self.assertEqual((out / "instruction.md").read_text(encoding="utf-8"),
                         (EXAMPLE / "instruction.md").read_text(encoding="utf-8"))
        config = tomllib.loads((out / "task.toml").read_text())
        self.assertEqual(config["task"]["name"], "newton/ball_drop")
        self.assertEqual(config["verifier"]["environment_mode"], "separate")
        self.assertEqual(config["verifier"]["environment"]["gpus"], 1)
        tests = out / "tests"
        self.assertFalse((tests / "r2s_newton/workflows").exists())
        self.assertEqual(digest(inventory(tests / "r2s_newton")), config["metadata"]["adapter_hash"])
        self.assertEqual(inventory(tests / "delivery"), inventory(EXAMPLE / "solution"))
        self.assertIn("@ground.usda@", (tests / "delivery/scene.usda").read_text())
        self.assertEqual((tests / "verifier/verify.py").read_bytes(), (EXAMPLE / "verify.py").read_bytes())
        dockerfile = (tests / "Dockerfile").read_text()
        compiler = next(json.loads(line.removeprefix("RUN ")) for line in dockerfile.splitlines()
                        if line.startswith("RUN ["))
        self.assertIn("r2s_newton.compiler", compiler)
        self.assertIn("COPY --from=compile", dockerfile)
        self.assertIn('ENTRYPOINT []\nCMD ["/bin/bash", "/tests/test.sh"]', dockerfile)
        self.assertEqual(compiler[-2:], ["--expected-program-digest", config["metadata"]["program_digest"]])
        self.assertIn("-m r2s_newton.verify", (tests / "test.sh").read_text())
        self.assertNotIn(b"\r\n", (tests / "test.sh").read_bytes())
        self.assertEqual(read_json(out / "checksums.json"), inventory(out, omit=("checksums.json",)))
        with self.assertRaisesRegex(Blocked, "fresh Harbor output"):
            self.export(EXAMPLE, EXAMPLE / "verify.py", out)

    def test_program_export_uses_selected_instruction_and_task_id(self):
        program = self.root / "solution"
        shutil.copytree(EXAMPLE / "solution", program)
        instruction = self.root / "custom.md"
        instruction.write_text("Drop the ball again.\n")
        out = self.root / "harbor"
        self.export(program, EXAMPLE / "verify.py", out, "--task-id", "another-scene",
                    "--instruction", str(instruction))
        self.assertEqual((out / "instruction.md").read_text(), "Drop the ball again.\n")
        self.assertEqual(read_json(out / "provenance/harbor-export.json")["task_id"], "newton/another-scene")

    def test_existing_compiled_command_keeps_pinned_image_and_layout(self):
        compiled = self.root / "compiled"
        compiled.mkdir()
        (compiled / "assembly.usda").touch()
        inputs = {"task": read_spec(EXAMPLE / "solution"), "adapter_hash": adapter_digest(),
                  "image_id": "sha256:" + "a" * 64}
        write_json(compiled / "manifest.json", {"key": digest(inputs), "inputs": inputs,
                                               "files": inventory(compiled)})
        out = self.root / "harbor"
        with patch("r2s_newton.exporter.image_id", return_value=inputs["image_id"]):
            self.export(compiled, EXAMPLE / "verify.py", out)
        config = tomllib.loads((out / "task.toml").read_text())
        self.assertEqual(config["task"]["name"], "newton/frozen-replay")
        self.assertEqual(config["metadata"]["newton_image_id"], inputs["image_id"])
        self.assertEqual(inventory(out / "tests/newton_compiled"), inventory(compiled))
