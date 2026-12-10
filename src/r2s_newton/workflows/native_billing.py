"""Match local token receipts to caller-supplied billing rows."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from .provider import save

def receipts(batch):
    for pattern in ("*/usage/*.json","*/astra/attempt-*/usage/*.json","*/astra-delivery/attempt-*/usage/*.json"):
        for path in batch.glob(pattern):
            yield path, json.loads(path.read_text())
    for path in batch.glob("*/astra/attempt-*/astra_trajectory/*.response.json"):
        try:
            record=json.loads(path.read_text())
        except (ValueError,UnicodeError):
            continue
        if record.get("usage"):
            yield path,record|{"model":"gpt-6-astra","response_id":record.get("id")}


def reconcile(batch,rows):
    store=batch/"key-billing-reconciliation.json"
    old=json.loads(store.read_text()) if store.is_file() else {}
    matches={k:v for k,v in old.get("rows",{}).items() if "ledger_id_hash" in v}
    files={str(p.relative_to(batch)):r for p,r in receipts(batch)}
    stamps={p:r.get("received_at_unix", (batch/p).stat().st_mtime) for p,r in files.items()}
    def key(r):
        t=r["usage"]
        return r["model"],t["input_tokens"],t["output_tokens"],(t.get("input_tokens_details") or {}).get("cached_tokens",0)
    groups=defaultdict(list)
    for p,r in files.items():
        if r.get("usage"):
            groups[key(r)].append(p)
    available={v["id"] for v in rows}
    def preserved(p, v):
        if p not in files or not files[p].get("usage"):
            return False
        group=groups[key(files[p])]
        if len(group)==1:
            return True
        return (v["ledger_id_hash"] not in available and v.get("response_id") and v["response_id"] == files[p].get("response_id")
                and v.get("server_completed_at") is not None
                and [s for s in group if abs(stamps[s]-v["server_completed_at"])<=5]==[p])
    matches={p:v for p,v in matches.items() if preserved(p,v)}
    used={r["ledger_id_hash"] for r in matches.values()}
    timed=defaultdict(list)
    for p,r in files.items():
        if not r.get("usage") or p in matches:
            continue
        model,prompt,out,cached=key(r)
        candidates=[v for v in rows if v["model"]==model and v["out"]==out and v["cached"]==cached
                    and prompt in (v["prompt"],v["prompt"]+cached)]
        if len(groups[(model,prompt,out,cached)])==1 and len(candidates)==1 and candidates[0]["id"] not in used:
            v=candidates[0]
            matches[p]=dict(ledger_id_hash=v["id"],usd_display=v["usd"],created_at=v["ts"])
            used.add(v["id"])
        elif r.get("response_id"):
            # Legacy receipt timestamps were written immediately after reading the API response.
            for v in candidates:
                if v.get("latency_ms") is None:
                    continue
                end=v["ts"]+v["latency_ms"]/1000
                if abs(stamps[p]-end)<=5:
                    timed[p].append((v,end))
    owners=Counter(v["id"] for options in timed.values() for v,_ in options)
    for p,options in timed.items():
        if len(options)!=1:
            continue
        v,end=options[0]
        if owners[v["id"]]==1 and v["id"] not in used:
            matches[p]=dict(ledger_id_hash=v["id"],usd_display=v["usd"],created_at=v["ts"],
                            server_completed_at=end,response_id=files[p]["response_id"])
            used.add(v["id"])
    possible={p:v for p,v in old.get("possible_timeouts",{}).items() if p in files and v.get("ledger_id_hash") not in used}
    for p,r in files.items():
        if r.get("error")!="TimeoutError" or not r.get("asset") or r.get("usage"):
            continue
        # Without a response ID a candidate remains an estimate. Keep it outside confirmed charges.
        retry_prompts={q["usage"]["input_tokens"] for other,q in files.items() if
                      Path(other).parent==Path(p).parent and q.get("asset")==r["asset"] and q.get("usage")
                      and stamps[other]>=stamps[p]}
        candidates=[v for v in rows if v["id"] not in used and v["model"]==r["model"] and
                    v["prompt"]+v["cached"] in retry_prompts and stamps[p]-305<=v["ts"]<=stamps[p]+10]
        if len(candidates)==1:
            v=candidates[0]
            possible[p]=dict(usd_display=v["usd"],input=v["prompt"],cached=v["cached"],output=v["out"],
                             seconds_before_timeout=round(stamps[p]-v["ts"]),ledger_id_hash=v["id"])
    unmatched=sorted(p for p,r in files.items() if r.get("usage") and p not in matches)
    save(store,dict(updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
         method="model, effort and exact input/cache/output tokens; duplicate signatures require a unique server completion within five seconds of receipt, in both directions",
         display_currency="USD",rows=matches,unmatched_local_receipts=unmatched,possible_timeouts=possible))
