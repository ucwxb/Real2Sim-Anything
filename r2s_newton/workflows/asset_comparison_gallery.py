"""Publish source videos and comparison evidence into the dev repair gallery."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .pipeline import read
from .provider import save

WIDTH,HEIGHT = 640,400


def command(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.PIPE,timeout=240)


def verified_video(path, count, fps):
    details = json.loads(command(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries",
                                 "stream=codec_name,avg_frame_rate,nb_read_frames","-of","json",str(path)]))["streams"][0]
    if (details["codec_name"]!="h264" or int(details["nb_read_frames"])!=count
            or details["avg_frame_rate"]!=f"{fps}/1"):
        raise ValueError(f"Comparison export failed decode verification: {details}")


def triangle_preview(canvas, vertices, faces, project, base_color):
    transformed = project(vertices)
    for idx in np.argsort(transformed[faces,2].mean(axis=1)):
        pixels = transformed[faces[idx],:2].astype(np.int32)
        cv2.fillConvexPoly(canvas,pixels,base_color,lineType=cv2.LINE_AA)
        cv2.polylines(canvas,[pixels],True,tuple(max(0,v-28) for v in base_color),1,cv2.LINE_AA)


def diagnostic_panel(data, arm, frame):
    canvas = np.full((HEIGHT,WIDTH,3),26,np.uint8)
    title = {"procedural":"Original procedural geometry","embodiedgen":"EmbodiedGen-derived geometry",
             "reviewed":"GPT-reviewed vessel geometry"}[arm]
    cv2.putText(canvas,title,(15,28),cv2.FONT_HERSHEY_SIMPLEX,.61,(245,245,245),1,cv2.LINE_AA)
    if data is None:
        cv2.putText(canvas,"No usable particle probe from this asset",(18,200),cv2.FONT_HERSHEY_SIMPLEX,
                    .65,(210,210,210),1,cv2.LINE_AA)
        return canvas
    mode,trace,inputs = data
    frame = min(frame,len(trace["positions"])-1)
    xyz = trace["positions"][frame]
    maximum = max(.14,float(np.max(np.ptp(trace["positions"][0],axis=0))))
    scale = 310/maximum if mode=="deformable" else 1050
    origin = (310,310) if mode=="deformable" else (160,350)

    def project(vertices):
        x,y,z = np.asarray(vertices).T
        return np.column_stack((origin[0]+scale*(x+.38*y),origin[1]-scale*(z+.38*y),x-y+z))

    cv2.line(canvas,(20,origin[1]),(620,origin[1]),(105,105,105),1,cv2.LINE_AA)
    if mode=="deformable":
        triangle_preview(canvas,xyz,trace["faces"],project,(94,178,221))
        point = project(xyz[trace["corner"].item()].reshape(1,3))[0,:2].astype(int)
        cv2.circle(canvas,tuple(point),5,(80,220,100),-1,cv2.LINE_AA)
    else:
        pose = trace["vessel_poses"][frame]
        source = Rotation.from_quat(pose[3:]).apply(inputs["source_vertices"])+pose[:3]
        for vertices,faces in ((source,inputs["source_faces"]),(inputs["receiver_vertices"],inputs["receiver_faces"])):
            boundary = project(vertices[::12])[:,:2].astype(np.int32)
            if len(boundary)>2:
                cv2.polylines(canvas,[cv2.convexHull(boundary)],True,(150,150,150),2,cv2.LINE_AA)
        for x,y,_ in project(xyz):
            cv2.circle(canvas,(int(x),int(y)),2,(255,185,72),-1,cv2.LINE_AA)
    cv2.putText(canvas,f"Controlled test  |  {frame/30:.2f} s",(15,HEIGHT-12),
                cv2.FONT_HERSHEY_SIMPLEX,.5,(232,232,232),1,cv2.LINE_AA)
    return canvas


def particle_video(source, row, output, *, repaired=False):
    fps,count = int(source["fps"]),source["frames"]
    folder = Path(row["probe_directory"])
    traces = []
    for arm in ("procedural","reviewed" if repaired else "embodiedgen"):
        candidate_dir = Path(row["evidence"]["reviewed_vessel_repair"]["directory"]) if arm=="reviewed" else folder
        path = candidate_dir/(arm+"-trace.npz")
        if path.is_file():
            with np.load(path,allow_pickle=False) as trace,np.load(candidate_dir/(arm+".npz"),allow_pickle=False) as inputs:
                data = (row["kind"],dict(trace),dict(inputs))
        else:
            data = None
        traces.append((arm,data))
    max_frames = max((len(data[1]["positions"]) for _,data in traces if data),default=1)
    panels = {arm:[diagnostic_panel(data,arm,frame) for frame in range(max_frames)] for arm,data in traces}
    real = cv2.VideoCapture(str(source["videos"]["wrist_left"]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    args = ["ffmpeg","-nostdin","-y","-v","error","-f","rawvideo","-pixel_format","bgr24","-video_size",
            f"{WIDTH*3}x{HEIGHT}","-framerate",str(fps),"-i","-","-c:v","libx264","-threads","3","-crf","20",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    try:
        with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
            try:
                for frame in range(count):
                    ok,image = real.read()
                    if not ok:
                        raise ValueError(f"Could not decode source frame {frame}")
                    panel = np.full((HEIGHT,WIDTH,3),26,np.uint8)
                    panel[40:] = cv2.resize(image,(WIDTH,HEIGHT-40),interpolation=cv2.INTER_AREA)
                    cv2.putText(panel,"DROID reference episode",(15,28),cv2.FONT_HERSHEY_SIMPLEX,.61,
                                (245,245,245),1,cv2.LINE_AA)
                    diagnostic_frame = round(frame*(max_frames-1)/max(1,count-1))
                    encoder.stdin.write(np.hstack([panel,*(panels[arm][diagnostic_frame] for arm,_ in traces)]).tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait(timeout=60):
                raise RuntimeError("FFmpeg could not encode the particle comparison")
    finally:
        real.release()
    verified_video(output,count,fps)


def latest_reviewed(root):
    for run in sorted(root.glob("round-[0-9][0-9]"),reverse=True):
        physics = run/"output/physics.json"
        assessment = run/"comparison.json"
        if assessment.is_file() and physics.is_file() and read(physics)["finite"]:
            return run
    return None


def particle_caption(row):
    metrics = row["metrics"]
    if not {"procedural","embodiedgen"}<=metrics.keys():
        return "候选几何缺少一组可比的粒子结果。"
    old,new = metrics["procedural"],metrics["embodiedgen"]
    if row["kind"]=="deformable":
        values = [100*record["max_p95_edge_strain"] for record in (old,new)]
        return f"同一次提角加载，峰值边长应变 P95 为原版 {values[0]:.2f}%、重建版 {values[1]:.2f}%。"
    if not row["evidence"].get("hydrostatic_gate_passed"):
        return "静置保水检查未通过，倾倒结果仅供诊断。"
    values = [record["terminal_ml"]["receiver"] for record in (old,new)]
    phrase = f"同样的倾倒条件下，杯中接收量为原版 {values[0]:.1f} mL、重建版 {values[1]:.1f} mL"
    if "reviewed" in metrics:
        phrase += f"、GPT 质检修订版 {metrics['reviewed']['terminal_ml']['receiver']:.1f} mL"
    return phrase+"。"


def native_video(source, old, new, view, output, *, new_label=None, new_output=None):
    fps,count = int(source["fps"]),source["frames"]
    args = ["ffmpeg","-nostdin","-y","-v","error","-filter_complex_threads","2"]
    filters = []
    inputs = [(source["videos"][view],"DROID reference episode")]
    if old:
        inputs.append((old/"output"/(view+".mp4"),"Original procedural pipeline"))
    title = new_label or ("Isaac Sim / Newton full scene" if old is None else "SAM3 + EmbodiedGen pipeline")
    inputs.append(((new_output or new/"output")/(view+".mp4"),title))
    for index,(path,title) in enumerate(inputs):
        args.extend(["-i",str(path)])
        filters.append(f"[{index}:v]setpts=N/({fps}*TB),fps={fps},"
                       f"scale={WIDTH}:{HEIGHT-40}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                       f"pad={WIDTH}:{HEIGHT-40}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
                       f"pad={WIDTH}:{HEIGHT}:0:40:color=0x1a1a1a,drawtext=fontcolor=white:"
                       f"text='{title}':x=15:y=12:fontsize=18[v{index}]")
    filters.append("".join(f"[v{i}]" for i in range(len(inputs)))+f"hstack=inputs={len(inputs)}:shortest=1[out]")
    command(args+["-filter_complex",";".join(filters),"-map","[out]","-an","-frames:v",str(count),"-c:v","libx264",
                  "-threads","3","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(output)])
    verified_video(output,count,fps)


def publish_nedo_repair(site, scene, title, source, output, *, review_note=None):
    """Replace a Dev repair card only after both source-clocked media files decode."""
    from r2s_newton.cloth_capture import file_hash

    progress=site.resolve()/"progress"
    capture=read(output/"external-cloth-render.json")
    frames,fps=source["frames"],int(source["fps"])
    views=capture["views"]
    if (Path(scene).name!=scene or scene in {".",".."} or capture["solver"]!="nedo"
            or capture["qualification"]!="repair_record" or capture["frames"]!=frames or capture["fps"]!=fps
            or not views or len(views)!=len(set(views)) or any(view not in source["videos"] for view in views)
            or set(capture["videos"])!={view+".mp4" for view in views}):
        raise ValueError("Dev progress needs the complete original-clock NeDO recording")
    media=progress/"tasks"/scene/"environment/sim/workspace/output/web"
    media.mkdir(parents=True,exist_ok=True)
    tag=file_hash(output/"external-cloth-render.json")[:12]
    labels={"exterior_1_left":"外部视角一","exterior_2_left":"外部视角二","wrist_left":"腕部"}
    entries=[]
    with tempfile.TemporaryDirectory(prefix=".nedo-review-",dir=media) as stage:
        stage=Path(stage)
        for view in views:
            verified_video(output/(view+".mp4"),frames,fps)
            path=stage/f"nedo-full-{tag}-{view}.mp4"
            native_video(source,None,None,view,path,new_label="Isaac Sim / NeDO cloth - repair review",new_output=output)
            poster=path.with_suffix(".jpg")
            command(["ffmpeg","-nostdin","-y","-v","error","-ss",str(.23*frames/fps),
                     "-i",str(path),"-frames:v","1",str(poster)])
            entries.append({"label":labels.get(view,view)+" · 实拍 / NeDO 完整回放","file":path.name,
                            "poster":poster.name,"layout":"comparison-pair"})
        for path in stage.iterdir():
            path.replace(media/path.name)
    row={"id":scene.replace("_","-"),"task":scene,"title":title,"dataset":"DROID · Franka",
         "description":f"NeDO 完整返修回放（{frames} 帧，{frames/fps:.1f} 秒），实拍与仿真按原始帧同步。"
                       +(review_note or "使用原始机器人动作和新版毛巾资产。整段已回放，尚未通过两次折叠的独立验收。"),
         "videos":entries,"compiledKey":capture["compiled_key"],"sourceFrames":frames,"solver":"NeDO"}
    fd=os.open(progress,os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        catalog=progress/"catalog.json"
        existing=read(catalog)
        matches=[i for i,entry in enumerate(existing) if entry.get("id")==row["id"]]
        if len(matches)!=1:
            raise ValueError("The NeDO review must replace one existing Dev progress item")
        existing[matches[0]]=row
        save(catalog,existing)
    finally:
        os.close(fd)
    return row


def publish(site, job, source, procedural, tool, summary):
    progress = site.resolve()/"progress"
    scene = job["scene"]
    media = progress/"tasks"/scene/"environment/sim/workspace/output/web"
    media.mkdir(parents=True,exist_ok=True)
    clips = []
    props = {}
    with tempfile.TemporaryDirectory(prefix=".asset-comparison-",dir=media) as stage:
        stage = Path(stage)
        if summary.get("status")=="particle_diagnostics":
            description = "DROID 实拍与两种资产的 Newton 受控诊断并排展示。右侧两个诊断共享参数和动作，时间轴与实拍独立。"
            for name,row in summary["assets"].items():
                description += particle_caption(row)
                slug = Path(row["probe_directory"]).name
                path = stage/f"{name}-{slug}.mp4"
                particle_video(source,row,path)
                caption = "软体 · VBD 提角和落回桌面" if row["kind"]=="deformable" else "流体 · MPM 容器静置和倾倒"
                clips.append((path,caption))
                if "reviewed_vessel_repair" in row["evidence"]:
                    repaired_key = Path(row["evidence"]["reviewed_vessel_repair"]["directory"]).name
                    corrected = stage/f"{name}-{repaired_key}-gpt-repair.mp4"
                    particle_video(source,row,corrected,repaired=True)
                    clips.append((corrected,"流体 · GPT 质检后的容器几何对照"))
        elif summary.get("status")=="full_particle_replay":
            old = None
            new = tool/f"round-{summary['round']:02d}"
            key = read(new/"output/physics.json")["compiled_key"]
            props = {"round":summary["round"],"compiledKey":key,
                     "sourceFrames":source["frames"],"playbackFrames":source["frames"],"diagnostic":True}
            label = job.get("campaign_label")
            description = (f"{label} · 第 {summary['round']} 轮。" if label else "") + "完整实拍与 Isaac Sim / Newton 整场景回放，按原始帧同步。"
            for name,result in summary["assessment"]["mechanisms"].items():
                if "terminal_receiver_ml" in result:
                    description += f"杯中最终收水 {result['terminal_receiver_ml']:.1f} mL。"
                else:
                    area = result["footprint_area_fraction"][-1]
                    description += f"布料最终投影占地为初始的 {area:.1%}。"
                    location = result.get("source_pinch_location") or {}
                    if location.get("error_m") is not None:
                        description += f"首次抓点与实拍相差 {location['error_m']*1000:.1f} 毫米。"
            if summary["assessment"].get("passed"):
                description += "本轮审核通过。"
            elif summary["assessment"].get("event_review_status") == "completed":
                description += "本轮验收未通过。"
            else:
                description += "当前为物理回放，尚待完整审核。"
            names = {"wrist_left":"腕部","exterior_1_left":"外部视角一","exterior_2_left":"外部视角二"}
            for view in source["videos"]:
                path = stage/f"scene-replay-{key[:12]}-{view}.mp4"
                native_video(source,old,new,view,path)
                clips.append((path,names.get(view,view)+" · 实拍 / 整场景仿真"))
        else:
            compare = job.get("compare_procedural", True)
            old = latest_reviewed(procedural) if compare else None
            new = latest_reviewed(tool)
            if new is None or (compare and old is None):
                raise ValueError("Each requested native variant requires a reviewed replay before publication")
            key = read(new/"output/physics.json")["compiled_key"]
            props = {"round":int(new.name.split("-")[1]),"compiledKey":key}
            description = ("实拍、原 GPT pipeline 和 SAM3 + EmbodiedGen 按同一原始帧播放。" if compare
                           else "DROID 实拍和 Isaac Sim / Newton 整场景回放按原始帧同步。")
            for view in source["videos"]:
                path = stage/f"comparison-{key[:12]}-{view}.mp4"
                native_video(source,old,new,view,path)
                clips.append((path,view))
        videos = []
        for path,label in clips:
            poster = path.with_suffix(".jpg")
            command(["ffmpeg","-nostdin","-y","-v","error","-ss",str(.35*source["frames"]/source["fps"]),
                     "-i",str(path),"-frames:v","1",str(poster)])
            layout = ("comparison-pair" if summary.get("status")=="full_particle_replay"
                      or not job.get("compare_procedural",True) else "comparison")
            videos.append({"label":label,"file":path.name,"poster":poster.name,"layout":layout})
            path.replace(media/path.name)
            poster.replace(media/poster.name)
    fd = os.open(progress,os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        index = progress/"catalog.json"
        entries = read(index) if index.is_file() else []
        dataset={"droid":"DROID · Franka","egodex":"EgoDex","agibot":"AgiBot"}.get(source.get("family"),"Real2Sim")
        row = {"id":scene.replace("_","-"),"task":scene,"title":job.get("title",source["instruction"]),
               "dataset":dataset,"description":description,"videos":videos}|props
        replacement = next((i for i,entry in enumerate(entries) if entry.get("id")==row["id"]),len(entries))
        entries[replacement:replacement+1] = [row]
        save(index,entries)
    finally:
        os.close(fd)
