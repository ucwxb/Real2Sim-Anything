"""Role-based vision API routing. Keep credentials out of run manifests and request bodies."""

import json
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit
from urllib.request import Request

PATHS = {"responses": "/responses", "chat": "/chat/completions", "messages": "/messages"}


def profile(config, role):
    if not config:
        return None
    data = tomllib.loads(Path(config).read_text())
    name = data.get("roles", {}).get(role)
    if not name:
        return None
    row = data["providers"][name]
    protocol = row["protocol"]
    if protocol not in PATHS:
        raise ValueError(f"Unknown API protocol for {role}: {protocol}")
    if "codex_config" in row:
        from .provider import codex_proxy_environment

        if "base_url" in row or "key_env" in row or protocol != "responses":
            raise ValueError("A Codex profile uses its own Responses endpoint and credentials")
        env = codex_proxy_environment(Path(row["codex_config"]).expanduser())
    else:
        url = urlsplit(row["base_url"])
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError(f"Invalid base_url in profile {name}")
        env = {"R2S_BASE_URL": row["base_url"], "R2S_API_KEY": os.environ[row["key_env"]]}
    return {
        **env,
        "protocol": protocol,
        "profile": name,
        "model": row["model"],
        "effort": row.get("effort", ""),
        "max_tokens": int(row.get("max_tokens", 4096)),
    }


def request(proxy, payload):
    protocol = proxy.get("protocol", "responses")
    headers = {"Content-Type": "application/json"}
    token = proxy["R2S_API_KEY"]
    if protocol == "messages":
        headers.update({"x-api-key": token, "anthropic-version": "2023-06-01"})
    else:
        headers["Authorization"] = "Bearer " + token
    if protocol == "responses":
        headers["X-OpenAI-Actor-Authorization"] = proxy.get("R2S_ACTOR_AUTHORIZATION", "proxy-managed")
        wire = dict(payload)
        if "profile" in proxy:
            wire["max_output_tokens"] = proxy["max_tokens"]
        if "profile" in proxy and not proxy["effort"]:
            wire.pop("reasoning", None)
            wire.pop("include", None)
    else:
        messages = []
        for turn in payload["input"]:
            if turn.get("role") not in ("user", "assistant"):
                continue
            content = []
            for part in turn["content"]:
                if part["type"] in ("input_text", "output_text"):
                    content.append({"type": "text", "text": part["text"]})
                elif part["type"] == "input_image":
                    image = part["image_url"]
                    if protocol == "chat":
                        content.append({"type": "image_url", "image_url": {"url": image}})
                    else:
                        mime, data = image.split(";base64,", 1)
                        content.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": mime.removeprefix("data:"),
                                    "data": data,
                                },
                            }
                        )
            messages.append({"role": turn["role"], "content": content})
        if protocol == "messages" and messages[0]["role"] == "assistant":
            messages.insert(
                0,
                {
                    "role": "user",
                    "content": "The following assistant message records the preceding decision.",
                },
            )
        wire = {"model": payload["model"], "messages": messages}
        fmt = payload.get("text", {}).get("format", {})
        if protocol == "chat":
            wire["max_completion_tokens"] = proxy["max_tokens"]
            if proxy["effort"]:
                wire["reasoning_effort"] = proxy["effort"]
            if fmt.get("type") == "json_schema":
                wire["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {k: v for k, v in fmt.items() if k != "type"},
                }
            elif fmt:
                wire["response_format"] = fmt
        else:
            wire["max_tokens"] = proxy["max_tokens"]
            if fmt.get("type") in ("json_schema", "json_object"):
                wire["tools"] = [
                    {
                        "name": "submit_result",
                        "description": "Return the requested result",
                        "input_schema": fmt.get("schema", {"type": "object", "additionalProperties": True}),
                    }
                ]
                wire["tool_choice"] = {"type": "tool", "name": "submit_result"}
    return Request(
        proxy["R2S_BASE_URL"].rstrip("/") + PATHS[protocol],
        data=json.dumps(wire, ensure_ascii=False).encode(),
        headers=headers,
    )


def normalize(protocol, body):
    if protocol == "responses" or body.get("error"):
        return body
    usage = body.get("usage")
    if protocol == "chat":
        choice = body["choices"][0]
        text = choice["message"].get("content") or ""
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if p.get("type") == "text")
        completed = choice.get("finish_reason") == "stop"
        if usage is not None:
            usage = dict(
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                input_tokens_details=usage.get("prompt_tokens_details") or {},
                output_tokens_details=usage.get("completion_tokens_details") or {},
            )
    else:
        text = "".join(p["text"] for p in body["content"] if p["type"] == "text")
        tool = next(
            (p for p in body["content"] if p["type"] == "tool_use" and p.get("name") == "submit_result"),
            None,
        )
        if tool:
            text = json.dumps(tool["input"])
        completed = body.get("stop_reason") in ("end_turn", "stop_sequence") or (
            bool(tool) and body.get("stop_reason") == "tool_use"
        )
        if usage is not None:
            read = usage.get("cache_read_input_tokens", 0)
            write = usage.get("cache_creation_input_tokens", 0)
            usage = dict(
                input_tokens=usage["input_tokens"] + read + write,
                output_tokens=usage["output_tokens"],
                input_tokens_details=dict(cached_tokens=read, cache_write_tokens=write),
            )
    if usage is not None:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return {
        "id": body.get("id"),
        "model": body.get("model"),
        "status": "completed" if completed else "incomplete",
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
        ],
        "usage": usage,
    }


def identity(route):
    return {
        key: route[key] for key in ("profile", "protocol", "model", "effort", "max_tokens", "R2S_BASE_URL")
    }
