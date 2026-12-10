"""Compare renderer settings on a slice of an immutable Newton checkpoint."""

import argparse
import importlib.util
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("renderer",type=Path)
    p.add_argument("view")
    p.add_argument("start",type=int)
    p.add_argument("stop",type=int)
    p.add_argument("--preset",choices=("compare","hd-default"),default="compare")
    args=p.parse_args()
    from r2s_newton import render,replay
    from r2s_newton.contract import checked_compiled, write_json

    manifest=checked_compiled(args.compiled)
    task=manifest["inputs"]["task"]
    expected=task["steps"]//(task["physics_hz"]//task["render_fps"])+int(task["render_initial"])
    if args.view not in task["cameras"] or not 0<=args.start<args.stop<=expected or not 2<=args.stop-args.start<=120:
        p.error("Choose one recorded camera and 2–120 frames inside the checkpoint")
    spec=importlib.util.spec_from_file_location("r2s_newton.preview_renderer",args.renderer)
    renderer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    profiles=(("native-2sub",1,2),("native-8sub",1,8),("2x-8sub",2,8)) if args.preset=="compare" else (
        ("2x-2sub",2,2),)

    def writer(stage,runtime,cameras,read_state,labels,poses,tracks,output,fps,*,update_scene=None,rt_subframes=None):
        if args.view not in cameras:
            return []
        path,w,h=cameras[args.view]
        segment=slice(args.start,args.stop)
        videos=[]
        for name,scale,subframes in profiles:
            out=output/name
            out.mkdir()
            videos.extend(f"{name}/{file}" for file in renderer.write_trajectory_videos(
                stage,runtime,{args.view:(path,w*scale,h*scale)},read_state,labels,poses[segment],
                {view:track[segment] for view,track in tracks.items()},out,fps,
                update_scene=(lambda i:update_scene(args.start+i)) if update_scene else None,
                rt_subframes=subframes,crf=17))
        write_json(output/"render-preview.json",{"compiled_key":manifest["key"],"camera":args.view,
                    "source_frame_slice":[args.start,args.stop],"profiles":{
                        name:{"scale":scale,"rt_subframes":subframes,"crf":17} for name,scale,subframes in profiles}})
        return videos

    render.write_trajectory_videos=writer
    replay.replay(args.compiled,args.output,None,render_from=args.checkpoint)
    # As in replay.main, leave Kit's shutdown to the container after outputs close.
    os._exit(0)


if __name__=="__main__":
    main()
