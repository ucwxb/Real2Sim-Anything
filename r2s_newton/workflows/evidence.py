"""Keep the same timestamp-labelled visual evidence used by the event reviewer."""

from pathlib import Path

from .sources import sheet


def write_evidence(folder, source, frames, review, real):
    directory = folder / "comparison"
    directory.mkdir(exist_ok=True)
    lines = [f"# {source['id']}", "", source["instruction"], "", "各组真实与模拟图按相同源帧编号排列。", ""]
    for name in source["videos"]:
        original = f"{name}_real.jpg"
        simulated = f"{name}_sim.jpg"
        (directory / original).write_bytes(real["reference " + name])
        (directory / simulated).write_bytes(sheet(folder / f"{name}.mp4", frames))
        lines += [
            f"## {name}",
            "",
            f"真实视频\n\n![真实 {name}](comparison/{original})",
            "",
            f"仿真回放\n\n![仿真 {name}](comparison/{simulated})",
            "",
        ]
    lines += ["## 逐事件判断", ""]
    for event in review["events"]:
        lines += [f"- **{event['verdict']}** · {event['event']} {event['evidence']}"]
    (Path(folder) / "comparison.md").write_text("\n".join(lines) + "\n")
