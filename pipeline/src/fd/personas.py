"""Persona samples: real GSS 2024 respondents (data/persona_pool.csv, built by
tools/build_persona_pool.py from public data).

The profile is the respondent's answers to the study's six demographic questions.

Whole respondents, drawn to the study's quotas (raked GSS weight); new people per condition
(the caller passes a new seed); attributes drawn jointly, not one by one; home state drawn
within the respondent's GSS region.
"""
from __future__ import annotations

import csv
import random
from functools import lru_cache

from fd.materials import MODERATORS
from fd.paths import FD

POOL = FD / "data" / "persona_pool.csv"
STATES = FD / "data" / "census" / "NST-EST2024-ALLDATA.csv"
# Census names -> the names in the questionnaire's state list (weather text)
STATE_NAMES = {"District of Columbia": "Washington D.C."}


@lru_cache
def pool() -> tuple[list[dict], list[float]]:
    rows = list(csv.DictReader(POOL.open(encoding="utf-8")))
    for r in rows:
        r["age"] = int(r["age"])
    return rows, [float(r["weight"]) for r in rows]


@lru_cache
def states_by_region() -> dict[str, tuple[list[str], list[int]]]:
    """GSS public data has only the census region (1-4). The home state is drawn within it by
    the Census Bureau's 2024 population estimate."""
    out: dict[str, tuple[list[str], list[int]]] = {}
    for r in csv.DictReader(STATES.open(encoding="utf-8")):
        if r["SUMLEV"] == "040" and r["REGION"] != "X":
            names, pops = out.setdefault(r["REGION"], ([], []))
            names.append(STATE_NAMES.get(r["NAME"], r["NAME"]))
            pops.append(int(r["POPESTIMATE2024"]))
    return out


def sample(n: int, seed: int) -> list[dict]:
    """n respondents drawn with replacement, probability = raked weight."""
    rows, weights = pool()
    rng = random.Random(seed)
    picked = rng.choices(rows, weights=weights, k=n)
    out = []
    for i, r in enumerate(picked):
        p = {"persona_id": f"p{i:04d}", "gss_id": r["gss_id"]}
        p |= {m: r[m] for m in MODERATORS}
        p["age"] = r["age"]
        names, pops = states_by_region()[r["region"]]
        p["state"] = random.Random(f"{seed}-state-{i}").choices(names, pops)[0]
        out.append(p)
    return out


# The study's own demographic questions (questionnaire.txt, DEMOGRAPHICS), so the profile reads as
# answers the respondent already gave (question-answer pairs).
QUESTIONS = {
    "gender": "What is your gender?",
    "year_birth": "What is your year of birth?",
    "race": "Please select which race / ethnicity you most identify as.",
    "education": "What is the highest level of school that you have completed?",
    "income": "What is your total yearly family/household income before taxes?",
    "party": "Generally speaking, do you usually think of yourself as a Republican, a Democrat, an Independent, or what?",
}
SURVEY_YEAR = 2026


def describe(p: dict) -> str:
    """Profile as question-answer pairs (Q: … (options) / A: …)."""
    out = []
    for key, q in QUESTIONS.items():
        if key == "year_birth":
            out += [f"Q: {q}", f"A: {SURVEY_YEAR - p['age']}"]
        else:
            out += [f"Q: {q} ({', '.join(MODERATORS[key])})", f"A: {p[key]}"]
    return "\n".join(out)

