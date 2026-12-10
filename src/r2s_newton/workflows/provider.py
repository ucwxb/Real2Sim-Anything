"""Responses API receipts. A failed or interrupted request can have unknown usage."""

import base64
import hashlib
import json
import os
import random
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from . import api_routes

MODEL = "gpt-6.2-astra"
EFFORT = "medium"
LEGACY_REVIEW_PROFILE = ("gpt-6.2-sol", "medium")
BUCKETS = ("assets", "oracle", "export")


def model_settings():
    return os.environ.get("R2S_MODEL") or MODEL, os.environ.get("R2S_REASONING_EFFORT") or EFFORT


def review_cache_stamp():
    model, effort = model_settings()
    route=api_routes.profile(os.environ.get("R2S_API_CONFIG"),"judge")
    if route:
        return {"api_route":api_routes.identity(route),"model":route["model"],"effort":route["effort"]}
    # Untagged historical reviews were produced with this exact Sol profile.
    return {} if (model, effort) == LEGACY_REVIEW_PROFILE else {"model": model, "effort": effort}


def review_cache_path(path):
    stamp=review_cache_stamp()
    key = hashlib.sha256(json.dumps(stamp if "api_route" in stamp else model_settings()).encode()).hexdigest()[:12]
    return path.with_name(f"{path.stem}-{key}{path.suffix}")


class ReplyValidationError(ValueError):
    """The service returned a reply that could not be used after validation."""


def retryable(error):
    if isinstance(error, urllib.error.HTTPError):
        return error.code in {408, 429, 500, 502, 503, 504}
    return isinstance(error, (ReplyValidationError, urllib.error.URLError, TimeoutError, ConnectionError))


def codex_proxy_environment(path):
    """Read an explicitly selected Responses proxy without persisting its credentials."""
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    profile = config.get("model_providers", {}).get(config.get("model_provider"), {})
    base = profile.get("base_url", "")
    url = urlsplit(base)
    if (profile.get("wire_api", "responses") != "responses" or url.scheme not in ("http", "https")
            or not url.hostname or url.username or url.password or url.query or url.fragment):
        raise ValueError("Codex config needs an active custom Responses provider with a plain base URL")
    if profile.get("requires_openai_auth"):
        raise ValueError("The active Codex provider uses login credentials instead of a proxy API key")
    key = os.environ.get(profile.get("env_key", "")) or profile.get("experimental_bearer_token")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("The active Codex proxy needs an environment key or configured bearer token")
    result = {"R2S_API_KEY": key, "R2S_BASE_URL": base}
    for header, value in profile.get("http_headers", {}).items():
        if header.lower() == "x-openai-actor-authorization":
            result["R2S_ACTOR_AUTHORIZATION"] = value
    return result


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def request(root, stage, prompt, images, *, asset=None, round_index=None, response_schema=None, api_profile=None, before_attempt=None):
    for attempt in range(7):
        try:
            if before_attempt is not None:
                before_attempt()
            return _request(root, stage, prompt, images, asset, round_index, response_schema, api_profile)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if getattr(exc, "provider_code", None) == "usage_limit_reached":
                raise
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == 6:
                raise
            delay = min(120, 5 * 2**attempt) + random.uniform(0, 5)
            if isinstance(exc, urllib.error.HTTPError):
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, min(300, int(retry_after)))
            time.sleep(delay)


def _request(root, stage, prompt, images, asset, round_index, response_schema=None, api_profile=None):
    config_path = os.environ.get("R2S_CODEX_CONFIG")
    route = api_profile or (api_routes.profile(os.environ.get("R2S_API_CONFIG"), "judge" if stage=="oracle" else "assets"))
    proxy = route or (codex_proxy_environment(Path(config_path)) if config_path else os.environ)
    if not proxy.get("R2S_BASE_URL"):
        raise ValueError("Set R2S_BASE_URL or configure a provider profile")
    model, effort = (route["model"],route["effort"]) if route else model_settings()
    content = [{"type": "input_text", "text": "Return one JSON object.\n" + prompt}]
    for label, image in images.items():
        data = base64.b64encode(image).decode()
        content.extend(
            [
                {"type": "input_text", "text": label},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}", "detail": "high"},
            ]
        )
    payload = {
        "model": model,
        "reasoning": {"effort": effort},
        "service_tier": "default",
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_object"}},
    }
    if response_schema:
        payload["text"]["format"] = {"type": "json_schema", "name": "real2sim_review",
                                     "strict": True, "schema": response_schema}
    req = api_routes.request(proxy,payload)
    path = root / "usage" / (uuid4().hex + ".json")
    path.parent.mkdir(exist_ok=True)
    entry = dict(
        stage=stage,
        round_index=round_index,
        asset=asset,
        model=model,
        reasoning_effort=effort,
        billing_profile=f"{model}-{effort}",
        api_profile=proxy.get("profile"), protocol=proxy.get("protocol","responses"),
        usage=None,
        status="pending",
    )
    save(path, entry)
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            result = api_routes.normalize(proxy.get("protocol","responses"),json.load(response))
        entry.update(
            received_at_unix=time.time(),
            response_id=result.get("id"),
            response_model=result.get("model"),
            usage=result.get("usage"),
            status=result.get("status"),
        )
        if entry["status"] != "completed":
            raise ValueError(f"Responses API status {entry['status']}")
        text = "".join(
            c["text"]
            for item in result["output"]
            if item["type"] == "message"
            for c in item["content"]
            if c["type"] == "output_text"
        )
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value
    except Exception as exc:
        entry.update(error=type(exc).__name__, status="error")
        if isinstance(exc, urllib.error.HTTPError):
            entry["http_status"] = exc.code
            try:
                error = json.loads(exc.read(4096)).get("error", {})
                entry["provider_code"] = error.get("code")
                exc.provider_code = entry["provider_code"]
                entry["provider_param"] = error.get("param")
            except (ValueError, AttributeError, UnicodeError):
                pass
        if isinstance(exc, ValueError):
            raise ReplyValidationError(str(exc)) from exc
        raise
    finally:
        save(path, entry)


def empty_stats():
    return {
        s: dict(
            calls=0,
            unknown_usage_calls=0,
            input_tokens=0,
            cached_input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )
        for s in BUCKETS
    }


def stats(root, *, through_round=None, receipt_names=None):
    totals = empty_stats()
    for path in sorted((root / "usage").glob("*.json")):
        if receipt_names is not None and path.name not in receipt_names:
            continue
        row = json.loads(path.read_text())
        if through_round is not None and (row.get("round_index") or 0) > through_round:
            continue
        dst = totals[row["stage"]]
        dst["calls"] += 1
        usage = row["usage"] or {}
        if not all(type(usage.get(k)) is int for k in ("input_tokens", "output_tokens", "total_tokens")):
            dst["unknown_usage_calls"] += 1
            continue
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            dst[key] += usage[key]
        dst["cached_input_tokens"] += (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return totals


def with_price(totals, rates):
    if rates is None:
        return totals
    for row in totals.values():
        cached = row["cached_input_tokens"]
        amount = (
            (row["input_tokens"] - cached) * rates["input"]
            + cached * rates["cached_input"]
            + row["output_tokens"] * rates["output"]
        ) / 1_000_000
        row["known_cost_cny"] = round(amount, 9)
    return totals


def asset_stats(root):
    rows = {}
    for receipt in sorted((root / "usage").glob("*.json")):
        row = json.loads(receipt.read_text())
        if row["stage"] != "assets":
            continue
        key = row["asset"] or "(scene planning)"
        total = rows.setdefault(key, {"known_tokens": 0, "unknown_usage_calls": 0, "calls": 0})
        total["calls"] += 1
        usage = row.get("usage") or {}
        if isinstance(usage.get("total_tokens"), int):
            total["known_tokens"] += usage["total_tokens"]
        else:
            total["unknown_usage_calls"] += 1
    return rows
