"""Record model calls, actions and usage in a private episode directory."""
import base64
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from . import api_routes

MODEL = "gpt-6-astra"


def reserve_request(batch):
    # One rolling 5-RPM lane for all scene processes using this account.
    with (batch / ".astra-rpm").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        previous = float(lock.read() or 0)
        wait = max(0., previous + 12.05 - time.time())
        if wait:
            time.sleep(wait)
        lock.seek(0)
        lock.truncate()
        lock.write(str(time.time()))
        return wait


def atomic_bytes(path, content):
    temp = path.with_suffix(".part")
    temp.write_bytes(content)
    temp.replace(path)


def generation_evidence(request):
    """Classify only the user-supplied feedback in the archived generation request."""
    messages=request.get("input",[])
    if not messages or messages[-1].get("role")!="user":
        return "unknown"
    text=next((item["text"] for item in messages[-1]["content"] if item["type"]=="input_text"),"")
    feedback=text.split("\n",2)[-1]
    if feedback.startswith("Previous generated actions could not execute"):
        return "decoder"
    if feedback.startswith("Physical rollout failed"):
        return "solver"
    if feedback.startswith("{"):
        try:
            data=json.loads(feedback)
        except ValueError:
            return "unknown"
        if "measured" in data:
            return "comparison"
        return "unknown"
    if not feedback.strip() or feedback.startswith("No complete prior simulation"):
        return "initial"
    return "unknown"


def submit(archive, batch, prompt, images, previous=None, *, model=MODEL, effort="high", proxy=None):
    archive.mkdir(parents=True, exist_ok=True)
    turns = [] if previous is None else [
        item for item in previous["output"]
        if item.get("type") == "message" or (item.get("type") == "reasoning" and item.get("encrypted_content"))
    ]
    content = [{"type":"input_text","text":prompt}]
    for label, jpeg in images.items():
        content.extend([{"type":"input_text","text":label}, {"type":"input_image","detail":"high",
            "image_url":"data:image/jpeg;base64,"+base64.b64encode(jpeg).decode()}])
    proxy = os.environ if proxy is None else proxy
    payload = dict(model=model, reasoning={"effort":effort,"summary":"auto"}, service_tier="default", store=False,
                   include=["reasoning.encrypted_content"], input=[*turns, {"role":"user","content":content}],
                   text={"format":{"type":"json_object"}})
    for retry in range(5):
        req = api_routes.request(proxy,payload)
        protocol = proxy.get("protocol","responses")
        body = req.data
        seq = 1 + max((int(p.name.split(".")[0]) for p in archive.glob("*.request.json")),default=0)
        stem = f"{seq:04d}"
        wait = reserve_request(batch)
        atomic_bytes(archive/(stem+".request.json"),json.dumps(payload).encode() if protocol!="responses" else body)
        if protocol!="responses":
            atomic_bytes(archive/(stem+".wire-request.json"),body)
        start = time.monotonic()
        code = 0
        result = {}
        try:
            with urllib.request.urlopen(req,timeout=360) as response:
                code,raw = response.status,response.read()
        except urllib.error.HTTPError as exc:
            code,raw = exc.code,exc.read()
        except (OSError,TimeoutError) as exc:
            raw=json.dumps({"error":{"message":type(exc).__name__}}).encode()
        atomic_bytes(archive/(stem+".response.json"),raw)
        try:
            result=json.loads(raw)
        except (ValueError,UnicodeError):
            pass
        if code == 200 and protocol != "responses":
            atomic_bytes(archive/(stem+".provider.json"),raw)
            try:
                result = api_routes.normalize(protocol,result)
            except (KeyError,IndexError,TypeError,ValueError):
                result = {"status":"malformed","usage":None}
            atomic_bytes(archive/(stem+".response.json"),json.dumps(result).encode())
        row=dict(n=seq,t=datetime.now().astimezone().isoformat(timespec="seconds"),tag=f"{model}-{effort}",
                 path=api_routes.PATHS[protocol],profile=proxy.get("profile"),status=code,wait_s=round(wait,2),latency_s=round(time.monotonic()-start,2),
                 usage=result.get("usage"))
        with (archive/"index.jsonl").open("a") as stream:
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
        if code == 200 and result.get("status")=="completed":
            return result,stem
        error=result.get("error") or {}
        if (protocol=="responses" and code==400 and retry<4 and not result.get("usage") and "summary" in payload["reasoning"]
                and isinstance(error,dict)
                and (error.get("param")=="reasoning.summary" or "reasoning.summary" in str(error.get("message","")))):
            del payload["reasoning"]["summary"]
            continue
        if code not in (0,408,429,500,502,503,504) or retry==4:
            raise RuntimeError(f"Astra response {stem} returned HTTP {code}, status {result.get('status')}")
        time.sleep(min(120,10*2**retry))


def action_json(response):
    message = "".join(part["text"] for item in response["output"] if item["type"]=="message"
                      for part in item["content"] if part["type"]=="output_text")
    value=json.loads(message)
    if not isinstance(value,dict):
        raise ValueError("Expected a JSON action object")
    return value
