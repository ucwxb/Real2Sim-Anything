"""Console report for the fifteen original inputs, including historical API receipts."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import provider
from .report import read_rates, selected_ids


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def summarize_batch(paths):
    scenes = []
    retired = []
    groups = {}
    rate = None
    for out in paths:
        current = read_rates(out / "rates-cny.json")
        if rate is not None and rate != current:
            raise ValueError("The batches have different rate cards")
        rate = current
        verified = {v["scene_id"]: v for v in read(out / "verification.json", [])}
        finished = {v["scene_id"]: v for v in read(out / "summary.json", {}).get("scenes", [])}
        for name in selected_ids(out):
            root = out / name
            if (root / "retired-g1.json").exists():
                old_stages = provider.with_price(provider.stats(root), current)
                retired.append(dict(id=name, embodiment="AgiBot G1", stages=old_stages,
                                    known_cny=sum(v["known_cost_cny"] for v in old_stages.values())))
                continue
            if any(s["id"] == name for s in scenes):
                raise ValueError(f"Duplicate input {name}")
            family = name.split("_")[0]
            group = groups.setdefault(family, provider.empty_stats())
            manifest = read(root / "delivery/manifest.json", {})
            verification = read(root / "delivery-verification.json", verified.get(name, {}))
            status = manifest.get("status")
            recovered = read(root / "recovery-result.json", finished.get(name, {}))
            terminal = bool(manifest) or (out / "campaign-finished.json").exists()
            rounds = len(list(root.glob("round-*/comparison.json")))
            continuation = read(root / "continuation.json", {})
            previous = continuation.get("previous_reviewed_rounds", 0)
            # The new batch already contains the historical receipts. Summing older batch directories
            # here would charge the original asset generation and reviews for a second time.
            stages = provider.stats(root)
            # Continuations restart their round numbers. The first production attempt
            # is in the inherited ledger; keep second-campaign round 1 under rework.
            names = continuation.get("historical_receipts")
            first = provider.with_price(
                provider.stats(root, through_round=1, receipt_names=set(names) if names is not None else None),
                rate,
            )
            for stage, row in stages.items():
                for key, val in row.items():
                    group[stage][key] += val
            provider.with_price(stages, rate)
            qualified = status == "sampled_match"
            independent = verification.get("verified") is True
            decoded = verification.get("full_video_decode") is True
            scenes.append(
                dict(
                    id=name,
                    dataset=family,
                    rounds=rounds,
                    previous_rounds=previous,
                    assets=len(list((root / "assets").glob("*.json"))),
                    terminal=terminal,
                    status=status or (recovered.get("status", "unfinished") if terminal else "unfinished"),
                    exported=bool(manifest),
                    reproduced=independent,
                    decoded=decoded,
                    qualified=qualified,
                    retained=qualified and independent and decoded,
                    stages=stages,
                    first_attempt_known_cny=sum(r["known_cost_cny"] for r in first.values()),
                    first_attempt_complete=previous > 0 or rounds > 0,
                    known_cny=sum(r["known_cost_cny"] for r in stages.values()),
                )
            )
    for totals in groups.values():
        provider.with_price(totals, rate)
    return dict(
        as_of=datetime.now().astimezone().isoformat(timespec="seconds"),
        scenes=scenes,
        retired_scenes=retired,
        rates_cny_per_million=rate,
        stages_by_dataset=groups,
    )


def markdown(data):
    scenes = data["scenes"]
    total = len(scenes)
    titles = {"agibot": "AgiBot", "egodex": "EgoDex · 双 Franka" if data["retired_scenes"] else "EgoDex", "droid": "DROID"}
    stages = {"assets": "资产生成（含清点）", "oracle": "Oracle 标注、评审与返修", "export": "本地格式导出"}
    out = [
        f"# {total} 场景 Real2Sim 成本（人民币）",
        "",
        f"账本快照 {data['as_of']}。每题一条源轨迹，返修回放次数另计。",
        "",
        "| 数据集 | 阶段 | 普通输入 | 缓存输入 | 输出 | 已知总 token | 缺用量调用 | 已知 API 元 | 每个投入场景元 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    totals = provider.empty_stats()
    dataset_rows = list(data["stages_by_dataset"].items())
    for _, group in dataset_rows:
        for stage, row in totals.items():
            for key in row:
                row[key] += group[stage][key]
    provider.with_price(totals, data["rates_cny_per_million"])
    for family, group in dataset_rows + [("all", totals)]:
        count = sum(s["dataset"] == family for s in scenes) if family != "all" else total
        for stage, row in group.items():
            out.append(
                f"| {titles.get(family, '全部')} | {stages[stage]} | {row['input_tokens'] - row['cached_input_tokens']:,} | "
                f"{row['cached_input_tokens']:,} | {row['output_tokens']:,} | {row['total_tokens']:,} | {row['unknown_usage_calls']} | "
                f"{row['known_cost_cny']:.4f} | {row['known_cost_cny'] / count:.4f} |"
            )
    out += [
        "",
        "| 数据集 | 投入 | 终局 | 已导出 | 独立重放 | 全片解码 | 动作验收 | 可交付率（通过全部检查/投入） | 新规平均已评审轮数 | 平均已知元/投入场景 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in [*data["stages_by_dataset"], "all"]:
        rows = [s for s in scenes if s["dataset"] == family or family == "all"]
        n = len(rows)
        nums = [
            sum(s[k] for s in rows)
            for k in ("terminal", "exported", "reproduced", "decoded", "qualified", "retained")
        ]
        out.append(
            f"| {titles.get(family, '全部')} | {n} | {nums[0]} | {nums[1]} | {nums[2]} | {nums[3]} | {nums[4]} | "
            f"{nums[5]}/{n} ({nums[5] / n:.1%}) | {sum(s['rounds'] for s in rows) / n:.2f} | {sum(s['known_cny'] for s in rows) / n:.4f} |"
        )
    out += [
        "",
        "| 场景 | 新规已评审轮数 | 历史评审轮数 | 首次通过轮次（新规） | 状态 | 累计已知 API 元 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for s in scenes:
        label = (
            "通过"
            if s["retained"]
            else "动作通过，交付复核中"
            if s["qualified"]
            else "已结束，未通过"
            if s["terminal"]
            else "进行中"
        )
        out.append(
            f"| {s['id']} | {s['rounds']} | {s['previous_rounds']} | {s['rounds'] if s['qualified'] else '—'} | {label} | {s['known_cny']:.4f} |"
        )
    if data["retired_scenes"]:
        retired_cost = sum(s["known_cny"] for s in data["retired_scenes"])
        out += ["", f"已作废的 EgoDex／G1 实验共 {len(data['retired_scenes'])} 题，历史已知支出 {retired_cost:.4f} 元，单独归档。上表只计当前配置。"]
    known = sum(s["known_cny"] for s in scenes)
    accepted = sum(s["retained"] for s in scenes)
    qualified = [s for s in scenes if s["qualified"]]
    terminal = sum(s["terminal"] for s in scenes)
    rate = data["rates_cny_per_million"]
    avg = known / total
    out += [
        "",
        f"已知 API 总计 {known:.4f} 元，每个投入场景平均 {avg:.4f} 元。已结束 {terminal}/{total}，"
        f"已结束场景的可交付率为 {accepted}/{terminal}。"
        if terminal
        else f"已知 API 总计 {known:.4f} 元，每个投入场景平均 {avg:.4f} 元，目前无终局。",
        f"普通输入、缓存输入、输出分别按 {rate['input']}、{rate['cached_input']}、{rate['output']} 元/百万 token。缺失及待回传的用量未计入金额。",
    ]
    if qualified:
        out.append(
            f"动作验收通过场景的平均首次通过轮次为 {sum(s['rounds'] for s in qualified) / len(qualified):.2f}。"
        )
    else:
        out.append("尚无动作验收通过场景，首次通过平均轮数暂无实测值。")
    if accepted:
        out.append(f"把全部投入摊到当前可交付场景，已知 API 下限为 {known / accepted:.2f} 元/可交付场景。")
    else:
        out.append("当前可交付场景为零，实测每个可交付场景的成本无法估算。")
    done_first = [s for s in scenes if s["first_attempt_complete"]]
    if done_first:
        first = sum(s["first_attempt_known_cny"] for s in done_first)
        all_spend = sum(s["known_cny"] for s in done_first)
        out += [
            "",
            f"已有 {len(done_first)} 题完成首次评审。这组首轮与准备费用合计 {first:.4f} 元，"
            f"其余重新评审、调整等已知费用合计 {all_spend - first:.4f} 元。"
        ]
        if first > 0:
            out.append(
                f"按同一组场景算术合计，返修后的已知费用 ÷ 首轮已知费用 = {all_spend/first:.3f} 倍。"
                "尚在运行的场景会继续改变该比值。"
            )
    out += [
        "",
        "## 10,000 题报价模板（Rollout ×1）",
        "",
        "| 项目 | 用户预算口径 | 按给定公式 |",
        "|---|---:|---:|",
        "| API | 约 50 元成本，100 元报价分项 | 20.8 ÷ 0.62 × 1 × 1.5 = 50.32 元 |",
        "| 机器 | 18 元 | 3,000 × 30 ÷ 10,000 = 9 元 |",
        "| 人力 | 25 元 | 50,000 × 3 ÷ 10,000 = 15 元 |",
        "| 合计成本 | API 约 50 元，按预算分摊的全成本为 93.32 元 | 50.32 + 9 + 15 = 74.32 元 |",
        "| 对外报价 | 150 元 | 80% 底价 120 元 |",
        "",
        "62% 是预算留存率。实测留存以通过任务动作且完成独立回放和解码的场景数除以全部投入计算。",
        f"将当前三步实耗均值 {avg:.4f} 元（含已发生的返修）代入假设的 62% 留存率，折合 {avg / 0.62:.2f} 元/留存题；"
        f"若另预留 1.5 倍未来损耗，则为 {avg / 0.62 * 1.5:.2f} 元。进行中或用量缺失时，这是阶段性情景测算。",
    ]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, nargs="+", required=True)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    data = summarize_batch(args.batch)
    report = markdown(data)
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
        provider.save(args.save / "cost.json", data)
        tmp = args.save / "cost.md.tmp"
        tmp.write_text(report)
        tmp.replace(args.save / "cost.md")
    print(report, end="")


if __name__ == "__main__":
    main()
