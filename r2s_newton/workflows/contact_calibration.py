"""Compare two frozen Newton GPU runs before choosing contact generation for later repairs."""
import argparse
from pathlib import Path

import numpy as np

from r2s_newton.contract import digest, read_json
from r2s_newton.verify import decode_video
from . import provider


def measure(output, checks, spec):
    physics = read_json(output/"physics.json")
    if not physics["finite"] or physics["solver"]["device"] != "cuda:0" or not physics["rendering_state_unchanged"]:
        raise ValueError("Contact calibration requires finite CUDA trajectories rendered without advancing physics")
    views = {view:int(decode_video(output/(view+".mp4"))["nb_read_frames"]) for view in spec["cameras"]}
    roles = read_json(output/"source/contact_roles.json")
    sensors = spec["evidence"]["contact_sensors"]
    filters = spec["evidence"]["contact_filters"]
    contacts = []
    with np.load(output/"robot_trajectory.npz",allow_pickle=False) as trace:
        commands = trace["controls"]
        measured = trace["joint_position"]
        if set(views.values()) != {len(commands)+1} or measured.shape != (len(commands)+1,commands.shape[1]):
            raise ValueError("Contact readbacks and decoded views must cover the complete control sequence")
        p95 = float(np.quantile(abs(measured[1:]-commands),.95))
        force = trace["contact_forces"]
        radius = round(spec["physics_hz"]*.1)
        for index,row in enumerate(checks):
            body = roles["objects"].get(row["body"])
            if body not in sensors:
                continue
            tick = row["frame"]*spec["control_stride"]
            for hand in roles["fingers"]:
                if row["hand"] not in (hand,"both"):
                    continue
                target_force = force[max(0,tick-radius):tick+radius+1,sensors.index(body)]
                ids = [filters.index(path) for path in roles["fingers"][hand]]
                if np.linalg.norm(target_force[:,ids],axis=-1).max(initial=0)>=.01:
                    contacts.append([index,hand])
    return dict(compiled_key=physics["compiled_key"], views=views, p95_joint_error=p95,
                max_penetration_m=physics["max_penetration_m"], contact_windows=contacts,
                contacts_peak=physics["contacts_peak"], contacts_capacity=physics["contacts_capacity"])


def compare(root, original, alternative):
    original_key = read_json(original/"output/physics.json")["compiled_key"]
    first = next(m for p in original.glob("compiled-*/manifest.json") if (m:=read_json(p))["key"]==original_key)
    second = read_json(alternative/"compiled/manifest.json")
    a,b = first["inputs"],second["inputs"]
    fingerprint = digest(read_json(root/"input.json"))
    if (a["twin_fingerprint"]!=fingerprint or a["adapter_hash"]==b["adapter_hash"]
            or {k:v for k,v in a.items() if k!="adapter_hash"}!={k:v for k,v in b.items() if k!="adapter_hash"}):
        raise ValueError("Contact generation comparison requires identical source, USD, commands and runtime image")
    solver = read_json(alternative/"output/physics.json")["solver"]
    if solver.get("contact_generation") != "Newton SolverMuJoCo native GPU contacts":
        raise ValueError("Alternate contact generator was not verified on the CUDA solver")
    checks = read_json(root/"source_checks.json")["checks"]
    before,after = [measure(p/"output",checks,a["task"]) for p in (original,alternative)]
    if after["compiled_key"] != second["key"]:
        raise ValueError("Alternate measurements do not belong to the tested compiled stage")
    # Preserve each successful contact window. This comparison does not qualify the task.
    use_solver = (before["max_penetration_m"]>a["task"]["max_penetration_m"]
                  and after["max_penetration_m"]<before["max_penetration_m"]
                  and after["p95_joint_error"]<=before["p95_joint_error"]
                  and after["contacts_peak"]<after["contacts_capacity"]
                  and all(pair in after["contact_windows"] for pair in before["contact_windows"]))
    report = dict(source_fingerprint=fingerprint,selected="solver_native" if use_solver else "default",
                  baseline=before,alternate=after)
    provider.save(root/"contact-calibration.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scene","original","alternative"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(compare(args.scene,args.original,args.alternative)["selected"])
