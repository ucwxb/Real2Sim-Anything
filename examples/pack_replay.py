"""Add three synchronized SpatialRT views to the gallery's real/RTX comparison."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from r2s_newton.spatialrt_comparison import video_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="Real/RTX video with the primary view above two smaller views on each side")
    parser.add_argument("views", type=Path, nargs=3, help="SpatialRT videos in primary, lower-left, lower-right order")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    width, height, frames, rate = video_spec(args.comparison)
    primary_width, primary_height, *_ = video_spec(args.views[0])
    if (width, height) != (2 * primary_width, 3 * primary_height // 2) or primary_height % 2 or primary_width % 2:
        parser.error("The primary view must match one half of the comparison width and two thirds of its height")
    for view in args.views:
        if video_spec(view) != (primary_width, primary_height, frames, rate):
            parser.error(f"{view} must match the primary camera dimensions and the comparison clock")
    filters = (f"[0:v]split[rtx][both];[both]crop={primary_width}:{height}:0:0[real];"
               f"[2:v]scale={primary_width // 2}:{primary_height // 2}[a];"
               f"[3:v]scale={primary_width // 2}:{primary_height // 2}[b];"
               "[a][b]hstack[aux];[1:v][aux]vstack[spatial];"
               "[real][spatial]hstack[lower];[rtx][lower]vstack")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        movie = Path(tmp) / "replay.mp4"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "3"]
        for view in [args.comparison, *args.views]:
            cmd.extend(["-threads", "2", "-i", str(view)])
        subprocess.run([*cmd, "-filter_complex", filters, "-an", "-c:v", "libx264", "-threads", "4",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)], check=True)
        if video_spec(movie) != (width, 2 * height, frames, rate):
            raise ValueError("Encoded comparison no longer matches the recording")
        movie.replace(args.out)


if __name__ == "__main__":
    main()
