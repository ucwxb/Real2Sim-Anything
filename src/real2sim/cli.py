"""Command-line interface for the same stages exposed by Pipeline."""
import argparse
import json
from pathlib import Path

from .api import Pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(prog="real2sim")
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("assets", "refine", "rollout", "reconstruct", "compile", "replay", "render-recorded", "score", "run", "export"):
        p = sub.add_parser(stage)
        p.add_argument("input", type=Path)
        p.add_argument("--out", type=Path, required=True, help="Run directory")
        if stage in ("replay", "render-recorded", "run", "refine", "rollout", "reconstruct"):
            p.add_argument("--renderer", choices=["rtx", "spatialrt"], default="rtx")
            p.add_argument("--spatialrt-dir", type=Path)
        if stage in ("score", "run", "export"):
            p.add_argument("--verifier", type=Path, required=True)
        if stage == "render-recorded":
            p.add_argument("--gpu", type=int, default=0)
        if stage in ("score", "render-recorded"):
            p.add_argument("--evidence", type=Path, required=True)
        if stage in ("run", "replay"):
            p.add_argument("--timeout", type=int, default=600)
        if stage == "export":
            p.add_argument("--interactive", action="store_true")
            p.add_argument("--instruction", type=Path)
            p.add_argument("--task-id")
            p.add_argument("--verifier-input", dest="verifier_inputs", type=Path, action="append", default=[])
        if stage in ("reconstruct", "refine"):
            p.add_argument("--rounds", type=int, default=10)
            p.add_argument("--workers", type=int, default=1)
        if stage == "rollout":
            p.add_argument("--gpu", type=int, default=0)
            p.add_argument("--max-turns", type=int, default=10)
            p.add_argument("--api-config", type=Path)
            p.add_argument("--oracle", action="store_true")
    options = vars(parser.parse_args(argv))
    pipe = Pipeline(options.pop("out"), renderer=options.pop("renderer", "rtx"),
                    spatialrt_dir=options.pop("spatialrt_dir", None))
    operation = getattr(pipe, options.pop("stage").replace("-", "_"))
    source = options.pop("input")
    if operation.__name__ == "assets":
        config = json.loads(source.read_text())
        videos = {view: source.parent / path for view, path in config.pop("videos").items()}
        result = operation(videos, **config)
    else:
        result = operation(source, **options)
    print(json.dumps(result, default=str, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
