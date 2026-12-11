"""Compose scene preparation, bounded refinement, replay, scoring and export."""

from pathlib import Path
import re

from r2s_newton.contract import Blocked, digest, inventory, read_json


def program(delivery):
    delivery = Path(delivery).resolve(strict=True)
    for candidate in (delivery, delivery / "solution", delivery / "program"):
        if (candidate / "task_spec.json").is_file():
            return candidate
    raise ValueError("Supply a delivery containing task_spec.json or a solution directory")


class Pipeline:
    """Artifacts live under the run directory. Methods also accept earlier stage outputs."""

    def __init__(self, directory, *, renderer=None, spatialrt_dir=None):
        from r2s_newton.render_backend import settings
        self.renderer = "rtx" if renderer is None else renderer
        self._renderer_is_default = renderer is None
        self.spatialrt_dir = settings(self.renderer, spatialrt_dir)
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def assets(self, videos, *, instruction, runtime=None, material_hints=None):
        from .assets import build
        return build(self.directory / "assets", videos, instruction, runtime, material_hints)

    def rollout(self, task, *, gpu=0, max_turns=10, api_config=None, oracle=False):
        """Execute an interactive Harbor task and return its independent evaluation record."""
        from argparse import Namespace
        from r2s_newton.workflows.astra_live import collect
        if gpu < 0 or max_turns < 1:
            raise ValueError("Use a nonnegative GPU index and a positive turn budget")
        out = self.directory / "episode"
        collect(Namespace(task=Path(task), catalog=None, scene=None, gpu=gpu, max_turns=max_turns,
                          api_config=api_config, codex_config=None, out=out, oracle=oracle, spatialrt=self.spatialrt_dir,
                          require_spatialrt=self.renderer == "spatialrt"))
        return read_json(out / "verifier/eval_record.json")

    def refine(self, config, *, rounds=10, workers=1):
        """Tune a portable delivery, or resume a recorded-action reconstruction campaign."""
        if "delivery" in read_json(Path(config)):
            from .refinement import refine
            return refine(self, config, rounds)
        return self.reconstruct(config, rounds=rounds, workers=workers)

    def reconstruct(self, config, *, rounds=10, workers=1):
        """Run source annotation, asset generation, review and bounded physics refinement."""
        import subprocess
        import sys
        import os
        if not 2 <= rounds <= 10 or workers < 1:
            raise ValueError("Use 2–10 rounds and at least one worker")
        config = Path(config).resolve(strict=True)
        env = dict(os.environ, R2S_RENDERER=self.renderer)
        if self.spatialrt_dir:
            env["R2S_SPATIALRT_DIR"] = str(self.spatialrt_dir)
        subprocess.run([sys.executable, "-m", "r2s_newton.workflows.asset_campaign", "--config", str(config),
                        "--out", str(self.directory), "--rounds", str(rounds), "--workers", str(workers)], check=True, env=env)
        return {row["scene"]: read_json(self.directory / "embodiedgen" / row["scene"] / "asset-comparison.json")
                for row in read_json(config)["scenes"]}

    def compile(self, delivery):
        from r2s_newton.host import compile_program
        source = program(delivery)
        out = self.directory / "compiled"
        compile_program(source, out, digest(inventory(source)), self.directory / "compile.log")
        return out

    def replay(self, compiled, *, timeout=600):
        from r2s_newton.host import execute
        out = self.directory / "replay"
        log = self.directory / "replay.log"
        status = execute(Path(compiled), out, log, timeout=timeout, gpu_wait_seconds=timeout,
                         renderer=self.renderer, spatialrt_dir=self.spatialrt_dir)
        if status:
            raise Blocked(f"Newton returned {status}. See {log}")
        return out

    def render_recorded(self, delivery, *, evidence, gpu=0):
        """Render an archived Steel trajectory on the selected backend."""
        from r2s_newton.recorded_render import render
        return render(program(delivery), Path(evidence), self.directory / "renders",
                      self.renderer, self.spatialrt_dir, gpu)

    def replay_recorded(self, delivery, *, device="cpu", frames=None, gpu=0, sensor_camera=False):
        """Solve recorded controls with Steel, then capture the selected camera backend."""
        import shutil
        from r2s_newton.contract import write_json
        from r2s_newton.steel_replay import replay
        output = self.directory / "replay"
        sensor = sensor_camera or (self._renderer_is_default and str(device) == "cpu")
        receipt = replay(program(delivery), output, device, frames, sensor_capture=sensor)
        if not sensor:
            videos = self.render_recorded(delivery, evidence=output, gpu=gpu)
            backend = read_json(videos / "camera-backend.json")
            for name in backend["videos"]:
                shutil.copyfile(videos / name, output / name)
            write_json(output / "camera-backend.json", backend)
            receipt["renderer"] = self.renderer
            write_json(output / "native_replay.json", receipt)
        return receipt

    def score(self, compiled, evidence, verifier):
        from r2s_newton.verify import evaluate_compiled
        out = self.directory / "grade"
        out.mkdir(exist_ok=True)
        evaluate_compiled(Path(compiled), Path(verifier), Path(evidence), out)
        return read_json(out / "eval_record.json")

    def export(self, delivery, verifier, *, interactive=False, task_id=None, instruction=None,
               verifier_inputs=()):
        from r2s_newton import exporter
        delivery, verifier = Path(delivery).resolve(strict=True), Path(verifier)
        out = self.directory / ("interactive" if interactive else "harbor")
        if (delivery / "manifest.json").is_file():
            if interactive:
                raise ValueError("Interactive export requires the original scene delivery")
            return exporter.export(delivery, verifier, out, task_id or "newton/frozen-replay", instruction=instruction)
        source = program(delivery)
        scene = source.parent if source.name == "solution" else delivery
        task_id = task_id or re.sub(r"[^A-Za-z0-9_-]+", "-", scene.name).strip("-_") or "scene"
        instruction = Path(instruction) if instruction else next(
            (p for p in (scene / "instruction.md", source / "instruction.md") if p.is_file()), None)
        if interactive:
            from r2s_newton.interactive_export import export_interactive
            return export_interactive(source, verifier, out, task_id, instruction=instruction,
                                      timeout=1800, verifier_inputs=tuple(map(Path, verifier_inputs)))
        return exporter.export_delivery(source, verifier, out, task_id, instruction=instruction)

    def run(self, delivery, *, verifier, timeout=600):
        compiled = self.compile(delivery)
        evidence = self.replay(compiled, timeout=timeout)
        return self.score(compiled, evidence, verifier)
