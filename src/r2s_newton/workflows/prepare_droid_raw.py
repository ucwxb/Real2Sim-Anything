"""Expose a verified raw DROID release episode to the existing batch readers."""
import argparse
from r2s_newton.contract import file_digest as sha
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import h5py
import numpy as np

from . import provider
from .droid import VIEWS
from .pipeline import read


def prepare(raw, root, instruction, provenance):
    metadata_path, = tuple(raw.glob("metadata_*.json"))
    metadata = read(metadata_path)
    hdf = raw/"trajectory.h5"
    videos = {view:raw/(str(metadata[role+"_cam_serial"])+".mp4")
              for view,role in zip(VIEWS,("ext1","ext2","wrist"))}
    for source in (metadata_path,hdf,*videos.values()):
        if sha(source)!=provenance[source.name]["sha256"]:
            raise ValueError(f"DROID release provenance changed for {source.name}")
    counts = {}
    for view,video in videos.items():
        capture = cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        try:
            counts[view] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
    recorded = int(metadata["trajectory_length"])
    frames = min(recorded,*counts.values())
    if frames<2 or any(abs(n-recorded)>1 for n in counts.values()):
        raise ValueError(f"Raw cameras do not provide the recorded frame sequence: {counts}, trajectory {recorded}")
    root.mkdir(parents=True,exist_ok=True)
    input_fingerprint = {"uuid":metadata["uuid"],"provenance":provenance,"instruction":instruction,"frames":frames}
    if (root/"source.json").is_file():
        existing = read(root/"source.json")
        if existing["raw_release"]!=input_fingerprint:
            raise ValueError("Existing DROID source uses different raw release files")
        if existing.get("raw_trajectory_schema") == 2:
            return
    with h5py.File(hdf) as data:
        trajectories = {
            key:np.asarray(data[path][:frames],dtype=np.float64).reshape(frames,-1)
            for key,path in {"observation.joint_position":"observation/robot_state/joint_positions",
                             "observation.cartesian_position":"observation/robot_state/cartesian_position",
                             "observation.gripper_position":"observation/robot_state/gripper_position",
                             "action_dict.joint_position":"action/joint_position",
                             "action_dict.gripper_position":"action/gripper_position"}.items()
        }
        if "action/target_gripper_position" in data:
            trajectories["action_dict.target_gripper_position"] = np.asarray(
                data["action/target_gripper_position"][:frames], dtype=np.float64).reshape(frames, 1)
    if not all(np.isfinite(value).all() for value in trajectories.values()):
        raise ValueError("Raw DROID controls are not finite")
    trajectories.update(frame_index=np.arange(frames),timestamp_s_nominal=np.arange(frames)/15)
    trajectory = root/"trajectory.npz"
    with TemporaryDirectory(dir=root) as staging:
        generated = Path(staging) / trajectory.name
        np.savez_compressed(generated, **trajectories)
        generated.replace(trajectory)
    folder = root/"raw-calibration"
    folder.mkdir(exist_ok=True)
    for file in (metadata_path,hdf):
        shutil.copyfile(file,folder/file.name)
    provider.save(folder/"sources.json",{file.name:provenance[file.name] for file in (metadata_path,hdf)})
    hd = folder/"MP4"
    hd.mkdir(exist_ok=True)
    for view,video in videos.items():
        shutil.copyfile(video,hd/video.name)
        temporary = root/(view+".tmp.mp4")
        subprocess.run(["ffmpeg","-y","-nostdin","-v","error","-xerror","-threads","2","-i",str(video),
                        "-an","-filter_threads","2","-vf","setpts=N/(15*TB),fps=15,scale=640:360",
                        "-frames:v",str(frames),"-c:v","libx264","-threads","2","-crf","18","-movflags","+faststart",
                        str(temporary)],check=True,timeout=240)
        decoded = subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                                           "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(temporary)],text=True)
        if int(decoded.strip())!=frames:
            raise ValueError(f"Decoded {view} frame count differs from the controls")
        temporary.replace(root/(view+".mp4"))
    recording = metadata["lab"]+"/"+metadata["hdf5_path"]
    provider.save(root/"source.json",{"instruction":instruction,"instructions":[instruction],"frames":frames,
        "dataset":"gs://gresearch/robotics/droid_raw/1.0.1","raw_release":input_fingerprint,"raw_trajectory_schema":2,
        "episode_metadata/file_path":["gs://xembodiment_data/r2d2/r2d2-data-full/"+recording],
        "trajectory":{"sha256":sha(trajectory)},"timebase":{"video_fps":15,"raw_camera_decoded_frames":counts,
        "raw_trajectory_frames":recorded}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("instruction")
    parser.add_argument("provenance",type=Path)
    args = parser.parse_args()
    prepare(args.raw,args.out,args.instruction,json.loads(args.provenance.read_text()))


if __name__=="__main__":
    main()
