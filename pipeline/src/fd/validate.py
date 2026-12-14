"""Is one answer valid? The single rule for our pipeline and the cluster runner.

Standard library only: the same file is copied into the run package as `validate.py`
(fd.batch export), so cluster/run.py decides on retries with exactly the rule we use.

An answer is valid if
  - it was not cut off (finish_reason "length"),
  - it holds a JSON object (first "{" to last "}"; text or a code fence around it is fine;
    a leading "+" before a number is accepted),
  - every expected key is there and is a number (nested keys written as "group.key"),
  - every value lies in its range (personas: the item's scale; forecasts: an effect can be
    at most the width of the outcome's scale in either direction),
  - personas: every value is a whole number, as the survey's answer options are (sliders 0-100,
    whole dollars 0-10, newsletter 0/1).
Otherwise it is requested again with a new seed (RETRIES times at most); see fd.pipelines.
"""
from __future__ import annotations

import json
import math
import re

RETRIES = 3                    # an invalid answer is requested again up to 3 times
RETRY_SEED_STEP = 1_000_000    # attempt k uses seed + k * RETRY_SEED_STEP (base seeds differ by less)
FAILED_SHARE = 0.05            # a setting with more invalid answers after retries is reported as failed

_PLUS = re.compile(r'([:\[,]\s*)\+(?=\.?\d)')
_FENCE = re.compile(r"```[A-Za-z]*")


def _visible(s: str) -> int:
    return len(re.sub(r"\s", "", _FENCE.sub("", s)))


def chars_before_json(text: str | None) -> int:
    """Visible text before the JSON object (whitespace and code-fence markers not counted). A proxy:
    above 0 the model wrote something first, reasoning or only a short remark."""
    t = text or ""
    i = t.find("{")
    return _visible(t if i < 0 else t[:i])


def chars_after_json(text: str | None) -> int:
    """Visible text after the JSON object (last "}"), counted as chars_before_json."""
    t = text or ""
    i = t.rfind("}")
    return 0 if i < 0 else _visible(t[i + 1:])


def check(text: str | None, finish_reason: str | None, keys: list[str],
          lo: list[float] | None = None, hi: list[float] | None = None,
          integer: list[bool] | None = None) -> tuple[dict | None, str]:
    """Return (values, "ok") or (None, reason). reason: cut_off, no_json, bad_json, missing:<key>,
    not_number:<key>, out_of_range:<key>, not_integer:<key>."""
    if finish_reason == "length":
        return None, "cut_off"
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None, "no_json"
    try:
        obj = json.loads(_PLUS.sub(r"\1", m.group(0)))
    except json.JSONDecodeError:
        return None, "bad_json"
    vals = {}
    for i, k in enumerate(keys):
        v = obj
        try:
            for part in k.split("."):
                v = v[part]
        except (KeyError, TypeError, IndexError):
            return None, f"missing:{k}"
        if isinstance(v, bool):
            return None, f"not_number:{k}"
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None, f"not_number:{k}"
        if math.isnan(v) or math.isinf(v):
            return None, f"not_number:{k}"
        if lo is not None and hi is not None and not (lo[i] <= v <= hi[i]):
            return None, f"out_of_range:{k}"
        if integer is not None and integer[i] and v != int(v):
            return None, f"not_integer:{k}"
        vals[k] = v
    return vals, "ok"
