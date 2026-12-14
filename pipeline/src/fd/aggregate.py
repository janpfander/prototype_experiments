"""From parsed answers to the 16 x 13 effect table (and condition means where available)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def question_column(cell) -> str:
    """Forecasts: the column that identifies one question (one prompt asked answers_per_prompt times)."""
    return "outcome" if cell.variant == "forecast_outcome" else "condition"


def first_valid(parsed: pd.DataFrame, cell, n: int) -> pd.DataFrame:
    """Forecasts: the first n valid answers of every question, in the order of the preset seeds
    (draw 0, 1, ...). `parsed` holds valid answers only, so an answer that stayed invalid after its
    retries is skipped and the next draw takes its place."""
    return parsed.sort_values("draw", kind="stable").groupby(question_column(cell), sort=False).head(n)


def _agg(values: pd.Series, how: str) -> float:
    if how == "median":
        return float(values.median())
    if how == "trimmed20":
        from scipy.stats import trim_mean
        return float(trim_mean(values, 0.2))
    return float(values.mean())


def persona_outcomes(rows: pd.DataFrame, m: dict) -> pd.DataFrame:
    """rows: one row per (persona, condition) with item columns -> one row per respondent with 13 outcomes."""
    out = rows[["condition", "persona_id", "model"] + list(m["moderators"])].copy()
    items = rows.copy()
    if "funding_perceptions" in items:
        items["funding_perceptions"] = 100 - items["funding_perceptions"]   # funding_5 reversed, as in clean.R
    for o in m["outcomes"]:
        out[o["outcome"]] = items[o["items"]].mean(axis=1)
    return out


def effects_from_means(means: pd.DataFrame) -> pd.DataFrame:
    """means: condition, outcome, mean -> condition, outcome, ate (intervention minus control)."""
    ctrl = means[means.condition == "control"].set_index("outcome")["mean"]
    t = means[means.condition != "control"].copy()
    t["ate"] = t["mean"] - t["outcome"].map(ctrl)
    return t[["condition", "outcome", "ate"]].reset_index(drop=True)


def aggregate(cell, parsed: pd.DataFrame, m: dict, how: str) -> dict:
    """Return {'ate': DataFrame, 'means': DataFrame|None, 'respondents': DataFrame|None}."""
    outcomes = [o["outcome"] for o in m["outcomes"]]
    if cell.approach == "forecast":   # forecast_outcome arrives reshaped per condition (fd.run)
        long = parsed.melt(id_vars=["condition", "model", "draw"], value_vars=outcomes, var_name="outcome", value_name="v")
        ate = long.groupby(["condition", "outcome"])["v"].apply(lambda s: _agg(s, how)).rename("ate").reset_index()
        return {"ate": ate, "means": None, "respondents": None}
    resp = persona_outcomes(parsed, m)
    means = resp.melt(id_vars=["condition"], value_vars=outcomes, var_name="outcome", value_name="v") \
                .groupby(["condition", "outcome"])["v"].mean().rename("mean").reset_index()
    return {"ate": effects_from_means(means), "means": means, "respondents": resp}


def clip_to_range(df: pd.DataFrame, cols: list[str], ranges: dict) -> tuple[pd.DataFrame, int]:
    n = 0
    for c in cols:
        lo, hi = ranges[c]
        bad = (df[c] < lo) | (df[c] > hi)
        n += int(bad.sum())
        df[c] = df[c].clip(lo, hi)
    return df, n
