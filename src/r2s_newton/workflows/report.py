"""Reprice completed reconstructions from saved Responses receipts, without new API calls."""

import json
import math

from .sources import catalog


def read_rates(path):
    if path is None:
        return None
    rates = json.loads(path.read_text())
    if (
        not isinstance(rates, dict)
        or set(rates) != {"input", "cached_input", "output"}
        or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in rates.values())
    ):
        raise ValueError(
            "Expected finite nonnegative CNY prices per million input, cached_input and output tokens"
        )
    return rates


def selected_ids(out):
    path = out / "selected-scenes.json"
    return json.loads(path.read_text()) if path.is_file() else [s[0] for s in catalog()]
