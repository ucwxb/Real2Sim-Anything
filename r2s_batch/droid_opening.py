"""Estimate the release stroke response from held-out DROID gripper hardware recordings."""
import json

import numpy as np
from scipy.optimize import least_squares

from .droid_gripper import NOMINAL_STROKE_M


def release_window(control, measured, fps):
    """A sustained opening after a stationary grasp, with an observed near-full stroke."""
    count = int(round(1.5*fps))
    for i in range(4,len(control)-5):
        end=min(i+count,len(control))
        if (control[i]>measured[i]+.001 and control[i-1]<=measured[i-1]+.001
                and np.ptp(measured[i-4:i+1])<.002 and measured[i]<.065
                and measured[i:end].max()>.080 and np.min(np.diff(control[i:end]))>-.002):
            return i,end
    raise ValueError("No isolated measured release stroke")


def stroke(control, initial_gap, fps, delay, speed):
    """Width after each source interval. Integrate the delayed commands with a bounded opening speed."""
    from r2s_newton.opening_drive import advance
    result=[float(initial_gap)]
    for i in range(len(control)):
        result.append(advance(result[-1],control,i,1/fps,delay,speed))
    return np.asarray(result)


def recordings(inputs):
    rows={}
    for name in json.loads((inputs/"selection.json").read_text()):
        path=inputs/name
        manifest=json.loads((path/"source.json").read_text())
        with np.load(path/"trajectory.npz",allow_pickle=False) as data:
            command=NOMINAL_STROKE_M*(1-data["action_dict.gripper_position"].ravel())
            gap=NOMINAL_STROKE_M*(1-data["observation.gripper_position"].ravel())
        from .sources import video_info
        fps=video_info(path/"wrist_left.mp4")[1]
        start,end=release_window(command,gap,fps)
        rows[name]=dict(start=start,end=end,fps=fps,requested=command[start:end-1],
                        measured=gap[start:end],episode=manifest["episode_metadata/file_path"][0])
    return rows


def fit_other_recordings(rows, holdout):
    training=[r for n,r in rows.items() if n!=holdout]
    if len(training)<2 or rows[holdout]["episode"] in {r["episode"] for r in training}:
        raise ValueError("Release fitting requires disjoint hardware recordings")
    def errors(params, r):
        return stroke(r["requested"],r["measured"][0],r["fps"],*params)-r["measured"]
    optimum=least_squares(lambda p:np.concatenate([errors(p,r) for r in training]),[.10,.09],
                          bounds=([0.,.01],[.30,.25]),loss="soft_l1",f_scale=.002)
    delay,speed=map(float,optimum.x)
    r=rows[holdout]
    target_error=r["requested"]-r["measured"][1:]
    estimated=errors(optimum.x,r)[1:]
    return dict(heldout=holdout,train=[n for n in rows if n!=holdout],start=r["start"],end=r["end"],
                delay_s=delay,speed_m_s=speed,source_rate_hz=r["fps"],
                original_mae_m=float(np.mean(abs(target_error))),calibrated_mae_m=float(np.mean(abs(estimated))),
                calibrated_max_error_m=float(np.max(abs(estimated))))


def drive_spec(root):
    """Use the calibrated opening drive only for a source with a verified native contact replay."""
    from r2s_newton.contract import digest
    from .droid_gripper import reference_model, width_curve, finger_geometry
    from .droid_usd import body_path
    path = root/"opening-drive.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record["source_fingerprint"]!=digest(json.loads((root/"input.json").read_text())):
        raise ValueError("Native gripper calibration belongs to a different recording")
    model = reference_model()
    angles,widths = width_curve()
    native = lambda name: body_path(name).replace("/Robot/","/World/Franka/",1)
    return dict(delay_s=record["delay_s"],speed_m_s=record["speed_m_s"],driver="finger_joint",
                base=native("robotiq_85_base_link"),driver_rad=angles.tolist(),gap_m=widths.tolist(),
                pads=[dict(body=native(model.body(i).name),vertices_m=points.tolist())
                      for i,points in finger_geometry(model)])


def same_drive(actual, expected):
    """Derived double-precision geometry can differ by a few ULPs across BLAS builds."""
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    for key in ("driver", "base", "delay_s", "speed_m_s"):
        if actual[key] != expected[key]:
            return False
    def same_geometry(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype.kind in "fi" and np.allclose(a, b, rtol=0, atol=1e-15)
    if not all(same_geometry(actual[key], expected[key]) for key in ("driver_rad", "gap_m")):
        return False
    pads = actual["pads"]
    if not isinstance(pads, list) or len(pads) != len(expected["pads"]):
        return False
    return all(isinstance(a, dict) and a.keys() == b.keys() and a["body"] == b["body"]
               and same_geometry(a["vertices_m"], b["vertices_m"])
               for a, b in zip(pads, expected["pads"]))


def bound(root, solution):
    if not (root/"opening-drive.json").is_file():
        return True
    spec = json.loads((solution/"task_spec.json").read_text())
    expected = drive_spec(root)
    return any(same_drive(r.get("opening_drive"), expected) for r in spec["robots"])


def isolated_release(root, previous):
    """Keep the measured scene fixed when its only remaining failure is the validated release window."""
    calibration = root/"opening-drive.json"
    audit_path, review_path = previous/"event-audit.json", previous/"comparison.json"
    if not all(p.is_file() for p in (calibration,audit_path,review_path)) or bound(root,previous/"solution"):
        return False
    read = lambda p: json.loads(p.read_text())
    audit, record = read(audit_path), read(calibration)
    if any(s!="Replay predates the held-out hardware release response" for s in audit["global_issues"]):
        return False
    added = set(map(tuple,record["calibrated_contact_windows"])) - set(map(tuple,record["prior_contact_windows"]))
    failed = {(i,issue) for i,row in enumerate(audit["checks"]) for issue in row["issues"]}
    if not failed or failed != {(i,f"missing {hand} hand contact within 0.1 s") for i,hand in added}:
        return False
    checks = read(root/"source_checks.json")["checks"]
    events = {checks[i]["event_index"] for i,hand in added}
    return all(e["verdict"]=="match" or e["event_index"] in events for e in read(review_path)["events"])
