"""Console accounting for the fresh USD/Newton campaign and its separate Astra rollouts."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from .astra_recording import generation_evidence


STAGES=("assets","oracle","export","astra","rollout_review")
LABELS=("资产","Oracle 与返修","USD 导出","Astra 轨迹","轨迹复核")


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def totals():
    return dict(input=0,cached=0,output=0,reasoning=0,cny=0.,known=0,missing=0,pending=0,rejected=0)


def charge(t, usage, rates, status):
    if not isinstance(usage,dict) or not all(type(usage.get(k))==int for k in ("input_tokens","output_tokens")):
        if status=="pending":t["pending"]+=1
        elif status in (400,401,403,404,429):t["rejected"]+=1
        else:t["missing"]+=1
        return
    prompt,out=usage["input_tokens"],usage["output_tokens"]
    cached=(usage.get("input_tokens_details") or {}).get("cached_tokens",0)
    t["known"]+=1;t["input"]+=prompt;t["output"]+=out;t["cached"]+=cached
    t["reasoning"]+=(usage.get("output_tokens_details") or {}).get("reasoning_tokens",0)
    t["cny"]+=((prompt-cached)*rates["input"]+cached*rates["cached_input"]+out*rates["output"])/1e6


def astra_receipts(archive):
    """Recover billed usage even if a worker stopped after archiving the response."""
    index=archive/"index.jsonl"
    entries={row["n"]:row for row in map(json.loads,index.read_text().splitlines())} if index.is_file() else {}
    for request in sorted(archive.glob("*.request.json")):
        n=int(request.name.split(".")[0])
        response=request.with_name(request.name.replace(".request.",".response."))
        row=entries.get(n,{})
        usage=row.get("usage")
        if not usage and response.is_file():
            try:
                usage=read(response).get("usage")
            except (ValueError,UnicodeError):
                pass
        yield usage,row.get("status","unknown" if response.is_file() else "pending")


def scene_cost(root, rates, astra_rates, *, through_round=None):
    stages={stage:totals() for stage in STAGES}
    asset_requests,oracle_repairs=totals(),totals()
    oracle_by_round={}
    for p in root.glob("usage/*.json"):
        row=read(p)
        number=row.get("round_index") or 0
        if through_round is not None and number>through_round:
            continue
        status=row.get("http_status") or row["status"]
        charge(stages[row["stage"]],row.get("usage"),rates,status)
        if row["stage"]=="assets" and row.get("asset"):
            charge(asset_requests,row.get("usage"),rates,status)
        if row["stage"]=="oracle" and number>1:
            charge(oracle_repairs,row.get("usage"),rates,status)
            if through_round is not None:
                if number not in oracle_by_round:
                    oracle_by_round[number]=totals()
                charge(oracle_by_round[number],row.get("usage"),rates,status)
    for p in (*root.glob("astra/attempt-*/usage/*.json"), *root.glob("astra-delivery/attempt-*/usage/*.json")):
        row=read(p)
        charge(stages["rollout_review"],row.get("usage"),rates,row.get("http_status") or row["status"])
    delivered=read(root/"delivery/manifest.json")
    accepted=False
    qualification_error=None
    if delivered.get("status")=="accepted":
        from .native_gallery import qualified
        try:
            qualified(root)
            accepted=True
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            qualification_error=str(exc)
    final_work=root/"astra-delivery"
    work=final_work if (final_work/"binding.json").is_file() else root/"astra"
    trial_status=read(work/"status.json")
    attempt=trial_status.get("attempt",1)
    final_result=read(work/f"attempt-{attempt:02d}"/"result.json")
    final_physics=read(work/f"attempt-{attempt:02d}"/"output/physics.json")
    valid_rollout=(trial_status.get("status")=="passed" and final_result.get("passed") is True
                   and final_result.get("full_decode") is True and final_result.get("execution") is True
                   and final_physics.get("finite") is True and final_physics.get("steps",0)>0)
    attempts=[]
    evidence_labels={"initial":"初次生成","decoder":"解码器报错","solver":"Newton 物理失败","comparison":"实拍与仿真评审","unknown":"尚无可核实的生成回执"}
    for trial in sorted((root/"astra").glob("attempt-*")):
        subtotals=totals()
        for usage,status in astra_receipts(trial/"astra_trajectory"):
            charge(subtotals,usage,astra_rates,status)
            charge(stages["astra"],usage,astra_rates,status)
        final_trial=final_work/trial.name
        for receipt in (*trial.glob("usage/*.json"), *final_trial.glob("usage/*.json")):
            row=read(receipt)
            charge(subtotals,row.get("usage"),rates,row.get("http_status") or row["status"])
        current=final_trial if work==final_work else trial
        result=read(current/"result.json")
        physics=read(current/"output/physics.json")
        completed_physics=physics.get("finite") is True and physics.get("steps",0)>0
        response_id=read(trial/"action.json").get("response")
        evidence="unknown"
        encrypted=False
        summary=False
        if response_id:
            request=trial/"astra_trajectory"/(response_id+".request.json")
            response=read(trial/"astra_trajectory"/(response_id+".response.json"))
            items=[item for item in response.get("output",[]) if item.get("type")=="reasoning"]
            encrypted=any(item.get("encrypted_content") for item in items)
            summary=any(item.get("summary") for item in items)
            if request.is_file():
                evidence=generation_evidence(read(request))
        attempts.append(dict(sampled=bool(response_id),encrypted=encrypted,summary=summary,generation_feedback=evidence_labels[evidence],number=int(trial.name.split("-")[-1]), cost=subtotals["cny"],
                             executed=completed_physics or bool(result.get("execution")),
                             completed_physics=completed_physics, full_decode=bool(result.get("full_decode")),
                             passed=bool(result.get("passed"))))
    binding=read(work/f"attempt-{attempt:02d}"/"scene-binding.json") or read(work/"binding.json")
    same_scene=False
    if accepted and valid_rollout:
        from r2s_newton.contract import digest, inventory
        same_scene=binding.get("program_sha256")==digest(inventory(root/"delivery/solution"))
    source_checks = read(root/"source_checks.json").get("checks", [])
    unsupported = sum(row.get("outcome")=="unsupported" or not row.get("observations") for row in source_checks)
    native = read(root/"rollout-status.json")
    compared={p.parent for p in root.glob("round-*/comparison.json")}
    physics_only={p.parent for p in root.glob("round-*/failed-physics.json")}-compared
    rounds={int(folder.name.split("-",1)[1]) for folder in compared|physics_only
            if folder.name.split("-",1)[1].isdigit()}
    if through_round is not None:
        rounds={number for number in rounds if number <= through_round}
    return dict(id=root.name,stages=stages,reviewed=len(compared)+len(physics_only),
                compared=len(compared),physics_only=len(physics_only),attempt_breakdown=attempts,accepted=int(accepted),
                qualification_error=qualification_error,asset_requests=asset_requests,oracle_repairs=oracle_repairs,
                asset_count=len(list((root/"assets").glob("*.json"))), source_unsupported=unsupported,
                native_status=native.get("status","pending"), native_round=native.get("round",0),
                trial_status=trial_status.get("status","waiting_for_first_native_replay"),
                valid_rollout=int(valid_rollout),retained=int(same_scene),attempts=len(list(root.glob("astra/attempt-*/action.json"))),
                completed_rounds=rounds, oracle_round_cny={n: t["cny"] for n,t in oracle_by_round.items()})


def estimate_rounds(group, through_round):
    """Estimate only the unpaid part of incomplete rounds using this dataset's completed repairs."""
    completed_costs, incomplete_costs = [], []
    for scene in group:
        complete = scene["completed_rounds"]
        cost = scene["oracle_round_cny"]
        if 1 not in complete:
            # The repair average cannot estimate a missing initial Oracle capture.
            return None, None
        last = through_round
        if scene["accepted"] and scene["native_round"]:
            last = min(last, scene["native_round"])
        for number in range(2, last+1):
            bucket = completed_costs if number in complete else incomplete_costs
            bucket.append(cost.get(number,0.))
    if not incomplete_costs:
        return 0, 0.
    if not completed_costs:
        return len(incomplete_costs), None
    mean = sum(completed_costs)/len(completed_costs)
    return len(incomplete_costs), sum(max(0.,mean-cost) for cost in incomplete_costs)


def report_round_cost(batch, through_round):
    rates=read(batch/"rates-cny.json")
    astra_rates=read(batch/"astra-rates-cny.json")
    scenes=[scene_cost(batch/name,rates,astra_rates,through_round=through_round)
            for name in read(batch/"selected-scenes.json")]
    print(datetime.now().astimezone().isoformat(timespec="seconds"), f"前 {through_round} 轮成本，含首轮。")
    print("初始化只计一次。USD 导出为本地执行。Astra 轨迹及复核按本批已知回执计入。")
    print("未完成轮次按各数据集已完成的第 2 轮起的 Oracle 均价补估，扣除该轮已发生费用。")
    print("留存率按 62%，损耗系数 1.5。机器 18 元、人力 25 元。缓存输入包含在输入列。")
    groups={}
    for scene in scenes:
        groups.setdefault(scene["id"].split("_",1)[0],[]).append(scene)
    estimates={dataset:estimate_rounds(group,through_round) for dataset,group in groups.items()}
    estimates["全部"]=(
        None if any(n is None for n,_ in estimates.values()) else sum(n for n,_ in estimates.values()),
        None if any(c is None for _,c in estimates.values()) else sum(c for _,c in estimates.values()),
    )
    groups["全部"]=scenes
    for dataset,group in groups.items():
        if not group:
            continue
        missing,forecast=estimates[dataset]
        count=len(group)
        print(f"\n{dataset}，{count} 个场景，已结论 {sum(len(s['completed_rounds']) for s in group)} 轮，"
              f"最终制造验收 {sum(s['accepted'] for s in group)}/{count}。")
        print("阶段 | 输入 token | 缓存输入 | 输出 token | 已知费用 | 单场已知均价 | 已知/缺用量/待回执")
        stages={}
        for stage,label in zip(STAGES,LABELS):
            t=Counter()
            for scene in group:
                t.update(scene["stages"][stage])
            stages[stage]=t
            print(f"{label} | {t['input']:,} | {t['cached']:,} | {t['output']:,} | {t['cny']:.4f} | "
                  f"{t['cny']/count:.4f} | {t['known']}/{t['missing']}/{t['pending']}")
        build=sum(stages[s]["cny"] for s in STAGES[:3])
        roll=sum(stages[s]["cny"] for s in STAGES[3:])
        print(f"已知费用 {build+roll:.4f} 元，平均 {(build+roll)/count:.4f} 元/场，"
              f"其中 Astra 轨迹及复核 {roll/count:.4f} 元/场。")
        if forecast is not None:
            mean=(build+forecast+roll)/count
            api=mean/.62*1.5
            print(f"补估 {missing} 轮，共 {forecast:.4f} 元。三步重建 {(build+forecast)/count:.4f} 元/场，"
                  f"含 Astra 的 API 原价 {mean:.4f} 元/场。")
            print(f"折算 API {api:.4f} 元/留存题，含机器和人力 {api+43:.4f} 元/留存题。"
                  f"报价 150 和 120 元的差额为 {150-api-43:.4f} 和 {120-api-43:.4f} 元。")
        else:
            print("已完成的同类轮次不足，无法补估前述成本。")
        print("场景 | 已结论轮次 | 三步重建已知费用 | Astra 已知费用")
        for scene in group:
            costs=scene["stages"]
            print(f"{scene['id']} | {len(scene['completed_rounds'])} | "
                  f"{sum(costs[s]['cny'] for s in STAGES[:3]):.4f} | {sum(costs[s]['cny'] for s in STAGES[3:]):.4f}")


def report(batch):
    rates=read(batch/"rates-cny.json")
    astra_rates=read(batch/"astra-rates-cny.json")
    scenes=[scene_cost(batch/name,rates,astra_rates) for name in read(batch/"selected-scenes.json")]
    print(datetime.now().astimezone().isoformat(timespec="seconds"),"人民币参考折算，缓存输入包含在输入列。")
    for dataset in ("agibot","egodex","droid","全部"):
        group=[r for r in scenes if dataset=="全部" or r["id"].startswith(dataset+"_")]
        print(f"\n{dataset}，{len(group)} 个场景\n阶段                  输入      缓存      输出   已知费用(元)   元/选中场景   单场平均token(输入/缓存/输出)   已知/缺用量/待回执")
        for stage,label in zip(STAGES,LABELS):
            t=Counter()
            for r in group:t.update(r["stages"][stage])
            print(f"{label:<14} {t['input']:>9} {t['cached']:>9} {t['output']:>9} {t['cny']:>11.4f} {t['cny']/len(group):>12.4f}"
                  f"   {t['input']/len(group):.1f}/{t['cached']/len(group):.1f}/{t['output']/len(group):.1f}"
                  f"   {t['known']}/{t['missing']}/{t['pending']}")
        num_assets=sum(r["asset_count"] for r in group)
        assets=Counter()
        repairs=Counter()
        for r in group:
            assets.update(r["asset_requests"])
            repairs.update(r["oracle_repairs"])
        if num_assets:
            print(f"逐资产生成共 {num_assets} 件，平均每件输入 {assets['input']/num_assets:.1f} token，"
                  f"其中缓存 {assets['cached']/num_assets:.1f}，输出 {assets['output']/num_assets:.1f}，"
                  f"费用 {assets['cny']/num_assets:.4f} 元。场景清单费用另计入资产阶段。")
        print(f"第二轮及以后 Oracle 调用合计 {repairs['cny']:.4f} 元，首轮失败后提出修改的调用计入首轮。")
        build=sum(r["stages"][stage]["cny"] for r in group for stage in STAGES[:3])
        roll=sum(r["stages"][stage]["cny"] for r in group for stage in STAGES[3:])
        total=build+roll
        print(f"资产、Oracle 及返修、USD 导出三步合计 {build:.4f} 元，平均每个选中场景 {build/len(group):.4f} 元。"
              f"额外的 Astra 轨迹及复核合计 {roll:.4f} 元，平均 {roll/len(group):.4f} 元。")
        qualified_count=sum(r["accepted"] for r in group)
        print(f"合计 {total:.4f} 元，平均 {total/len(group):.4f} 元。"
              f" 制造验收 {qualified_count}/{len(group)}（{qualified_count/len(group):.1%}），"
              f"Astra 执行并通过 {sum(r['valid_rollout'] for r in group)}/{len(group)}，"
              f"同版交付留存 {sum(r['retained'] for r in group)}/{len(group)}。")
        finished_trials=[a for r in group for a in r["attempt_breakdown"] if a["completed_physics"] or a["executed"]]
        decoded=sum(a["full_decode"] for a in finished_trials)
        run_scenes=sum(any(a["executed"] for a in r["attempt_breakdown"]) for r in group)
        print(f"Astra 已有物理执行证据的场景 {run_scenes}/{len(group)}。"
              f"在有执行记录的 {len(finished_trials)} 次尝试中，"
              f"已确认完整解码 {decoded} 次，操作验收通过 {sum(a['passed'] for a in finished_trials)} 次。")
        print(f"USD 编译和导出在本地执行。当前通过交付复核的场景包 {qualified_count}/{len(group)}。")
        sampled=[trial for r in group for trial in r["attempt_breakdown"] if trial["sampled"]]
        if sampled:
            print(f"Astra 已归档动作 {len(sampled)} 次，其中 {sum(t['encrypted'] for t in sampled)} 次含 API 加密推理记录，"
                  f"{sum(t['summary'] for t in sampled)} 次含 API 返回的可读摘要。")
        missing=[r for r in group if r["source_unsupported"]]
        if missing:
            print(f"其中 {len(missing)} 个场景有 {sum(r['source_unsupported'] for r in missing)} 条原视频验收记录标为不可观察或当前物理表示不支持。")
        accepted_rounds=[r["reviewed"] for r in group if r["accepted"]]
        reviewed=sum(r["reviewed"] for r in group)
        print(f"已有结论 {reviewed} 轮（完成视频对照 {sum(r['compared'] for r in group)}，"
              f"物理失败 {sum(r['physics_only'] for r in group)}），平均 {reviewed/len(group):.2f} 轮/选中场景。"
              + (f" 已验收场景平均 {sum(accepted_rounds)/len(accepted_rounds):.2f} 轮。"
                 if accepted_rounds else " 已验收场景的平均轮数暂无分母。"))
    print("\n逐场景，每步顺序为输入 token、其中缓存 token、输出 token、人民币费用。")
    for r in scenes:
        total=sum(t["cny"] for t in r["stages"].values())
        if r["qualification_error"]:
            print(f"  {r['id']} 的交付复核未通过，原因是 {r['qualification_error']}")
        print(f"{r['id']:<34} 已有结论 {r['reviewed']:2d} 轮（视频对照 {r['compared']}，物理失败 {r['physics_only']}）"
              f"   Astra 生成次数 {r['attempts']}   回执费用 {total:.4f} 元")
        print(f"  重建 {r['native_status']}（第 {r['native_round']} 轮），"
              f"Astra {r['trial_status']}，原始验收记录受限 {r['source_unsupported']} 条。")
        for stage, label in zip(STAGES,LABELS):
            t=r["stages"][stage]
            print(f"  {label:<14} {t['input']:>9} {t['cached']:>9} {t['output']:>9} {t['cny']:>10.4f}")
        for trial in r["attempt_breakdown"]:
            print(f"  Astra 第 {trial['number']} 次，生成依据为{trial['generation_feedback']}，生成及评审 {trial['cost']:.4f} 元，"
                  f"已执行仿真 {int(trial['executed'])}，物理跑完 {int(trial['completed_physics'])}，"
                  f"评审确认完整解码 {int(trial['full_decode'])}，通过 {int(trial['passed'])}。")
    spent=sum(t["cny"] for r in scenes for t in r["stages"].values())
    overall=Counter()
    for r in scenes:
        for t in r["stages"].values():overall.update(t)
    n=len(scenes); manufactured=sum(r["accepted"] for r in scenes); kept=sum(r["retained"] for r in scenes)
    print(f"已有结论的迭代平均 {sum(r['reviewed'] for r in scenes)/n:.2f} 轮/选中场景。"
          f" 已知回执 {overall['known']}，拒绝且无用量 {overall['rejected']}，其余缺用量 {overall['missing']}，待回执 {overall['pending']}。")
    print(f"实测制造验收率 {manufactured}/{n}。同版 Rollout 及解码通过率 "+
          (f"{kept}/{manufactured}。" if manufactured else "暂无已验收分母。"))
    bill=read(batch/"key-billing-reconciliation.json")
    if bill:
        from decimal import Decimal
        fx=Decimal(str(read(batch/"pricing-source.json")["exchange_rate"]))
        entries=bill["rows"]
        usd=sum((Decimal(v["usd_display"].lstrip("$")) for v in entries.values()),Decimal(0))
        print(f"代理账单逐笔核对 {len(entries)}/{overall['known']} 笔，账单显示合计 {usd:.4f} 美元，折合 {usd*fx:.4f} 元。"
              "单笔显示金额经过舍入，与按 token 计算的金额可能有尾差。")
        for file,v in bill.get("possible_timeouts",{}).items():
            amount=Decimal(v["usd_display"].lstrip("$"))*fx
            print(f"另有一次本地超时（{file.split('/')[0]}），同一密钥的账单中有一笔约 {amount:.4f} 元，"
                  "时间及输入量与重试吻合，缺少原调用回执，单列备查。")
    print("API 折算含已发生的返修和轨迹重试。")
    mean=spent/n
    budget_api=mean/.62*1.5
    print(f"按模板预设 62% 留存率，Rollout ×1，采用本批截至当前的三步重建及轨迹均价，"
          f"{mean:.4f} ÷ 0.62 × 1.5 = {budget_api:.2f} 元/留存题。"
          f"在此假设下，10,000 道留存题的 API 预算为 {budget_api*10000:,.0f} 元。")
    if kept:
        retention=kept/n
        api=mean/retention*1.5
        print(f"Rollout ×1、以 10,000 题计。按当前样本，单题轨迹及三步重建均价 {mean:.4f} 元，"
              f"留存率 ({manufactured}/{n}) × ({kept}/{manufactured}) = {retention:.2%}。"
              f"API 折合 {mean:.4f} ÷ {retention:.4f} × 1.5 = {api:.2f} 元/留存题。")
        print(f"沿用模板机器 18 元、人力 25 元，含这两项的成本为 {api+43:.2f} 元/留存题。")
    else:
        print("当前留存为零，每个成功场景的 API 成本暂不可估。")
    print("按 10,000 题估算，20.8 ÷ 62% × 1.5 = 50.32 元，模板 API 报 100 元。"
          " 机器与人力按模板报价为 18 和 25 元，按所列算式分别为 9 和 15 元。"
          " 模板对外 150 元，八折下限 120 元，约 50 元为示例 API 成本。")


def finished(batch):
    from .astra_rollout import final_replay_needed
    return all(read(batch/name/"rollout-status.json").get("status") in ("accepted","round_limit")
               and read(batch/name/"astra/status.json").get("status") in ("passed","attempt_limit")
               and (not final_replay_needed(batch/name) or
                    read(batch/name/"astra-delivery/status.json").get("status") in ("passed","attempt_limit"))
               for name in read(batch/"selected-scenes.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--watch",action="store_true",help="Refresh the private console report until all scenes have finished")
    parser.add_argument("--through-round",type=int,choices=range(1,31),metavar="N",
                        help="Show costs for the first N native rounds and estimate incomplete rounds by dataset")
    args=parser.parse_args()

    def print_report():
        if args.through_round is None:
            report(args.out)
        else:
            report_round_cost(args.out,args.through_round)

    if not args.watch:
        print_report()
    else:
        from contextlib import redirect_stdout
        import os
        import tempfile
        import time
        filename = ("cost-console.txt" if args.through_round is None else
                    f"cost-{args.through_round}-rounds-console.txt")
        while True:
            with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=args.out,prefix=".cost-console-",delete=False) as stream:
                with redirect_stdout(stream):
                    print_report()
            os.replace(stream.name,args.out/filename)
            if finished(args.out):
                break
            time.sleep(60)
