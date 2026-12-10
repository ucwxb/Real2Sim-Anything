"""Score the simulator's sealed rollout in a separate Harbor verifier."""

import argparse
from pathlib import Path

from .contract import read_json, write_json
from .verify import evaluate


def grade(rollout, logs, config_path, verifier):
    config = read_json(config_path)
    logs.mkdir(parents=True, exist_ok=True)
    reward_file = logs / "reward.txt"
    reward_file.unlink(missing_ok=True)
    receipt = read_json(rollout / "result.json")
    if receipt.get("status") == "infrastructure_failure":
        raise RuntimeError("Newton sidecar failed: " + receipt["error"])
    spec = config["task"]
    intervals = receipt.get("control_steps")
    if (receipt.get("program_digest") != config["program_digest"] or type(intervals) is not int
            or not 0 <= intervals * spec["control_stride"] <= spec["steps"]):
        raise ValueError("Unexpected interactive rollout identity or duration")
    if receipt.get("status") == "too_short":
        reward = 0
        write_json(logs / "eval_record.json", {"status": "FAILED", "detail": "Too few simulated frames", "reward": reward})
    elif receipt.get("status") == "complete" and intervals:
        measured_spec = spec | {"steps": intervals * spec["control_stride"]}
        result = evaluate(verifier, rollout / "evidence", measured_spec,
                          logs / "eval_record.json", compiled_key=receipt["compiled_key"])
        if "original" not in result:
            raise RuntimeError(result.get("detail", "Newton evidence could not be scored"))
        reward = int(result["status"] == "PASS")
    else:
        raise ValueError("Interactive rollout did not finish")
    reward_file.write_text(f"{reward}\n")
    return reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rollout", "logs", "config_path", "verifier"):
        parser.add_argument(key, type=Path)
    grade(**vars(parser.parse_args()))
