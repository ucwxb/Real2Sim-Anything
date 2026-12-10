"""Resume an externally interrupted native job on the same compiled scene and action."""
import time

from r2s_newton import host


def interrupted(log):
    if not log.is_file():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 1024))
        lines = stream.read().splitlines()
    return set(lines[-2:]) == {b"Terminated", b"There was an error running python"}


def execute(compiled, output, log, *, render_from=None, max_attempts=3):
    # One render retry can finish a budgeted run whose solver already finished.
    # Without a sealed checkpoint, a budgeted run gets exactly one solver launch.
    render_retry_only = max_attempts == 1 and render_from is None
    attempts = max_attempts + int(render_retry_only)
    for retry in range(attempts):
        if interrupted(log):
            log.rename(log.with_suffix(f".terminated-{time.time_ns()}.log"))
        code = host.execute(compiled, output, log, timeout=5400, render_from=render_from,
                            gpu_wait_seconds=12*3600)
        checkpoint = (output/"render-checkpoint.json").is_file()
        stopped = interrupted(log) or (checkpoint and code in (124, 137, 143))
        if (not code or retry + 1 == attempts or (output/"failure.json").exists()
                or (output/"physics.json").exists() or not stopped or (render_retry_only and not checkpoint)):
            return code
        archived = output.with_name(f"failed-output-{time.time_ns()}")
        output.rename(archived)
        if (archived/"render-checkpoint.json").is_file():
            render_from = archived
