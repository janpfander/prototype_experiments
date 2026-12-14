"""Render prompts from prompts/spec.yaml and check the spec's rules.

The spec is the single source of every text a model sees. This module assembles the
messages for one call and checks, before anything is rendered:
  - information parity: at each level of effect information, every variant of both
    approaches gets the same set of information categories (prompt parts + context + pipeline);
  - result-related categories only in `context`, never at level `none`;
  - every {slot} is known;
  - if prompts/provenance.yaml is present (internal documentation of where each part's
    wording comes from; not part of the public release): every part has an entry there.
"""
from __future__ import annotations

import re
from functools import lru_cache
from string import Formatter

import yaml

from fd.paths import FD, MATERIALS

SPEC = FD / "prompts" / "spec.yaml"
PROVENANCE = FD / "prompts" / "provenance.yaml"
VARIANTS = {"forecast": ["forecast_direct", "forecast_outcome"], "persona": ["persona_demo"]}
LEVELS = ["none", "general", "outcome_specific"]   # effect information
SLOTS = {"background", "transition", "control_texts", "intervention_text", "outcome_definitions",
         "n_outcomes", "persona", "stimulus", "items", "interventions"}


@lru_cache
def spec() -> dict:
    sp = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    problems = check(sp)
    if problems:
        raise ValueError("prompts/spec.yaml fails its checks:\n- " + "\n- ".join(problems))
    return sp


def _active(entry: dict, approach: str, variant: str, level: str) -> bool:
    if entry.get("approach", approach) != approach:
        return False
    return variant in entry.get("variants", VARIANTS[approach]) and level in entry.get("levels", LEVELS)


def parts(sp: dict, approach: str, variant: str, level: str) -> list[dict]:
    return [p for p in sp["parts"] if _active(p, approach, variant, level)]


def context_entries(sp: dict, level: str) -> list[dict]:
    return [c for c in sp["context"] if level in c["levels"]]


def info_set(sp: dict, approach: str, variant: str, level: str) -> set[str]:
    s = {i for p in parts(sp, approach, variant, level) for i in p["info"]}
    s |= {i for c in context_entries(sp, level) for i in c["info"]}
    s |= {e["info"] for e in sp["pipeline"].get(approach, [])}
    return s


def check(sp: dict) -> list[str]:
    problems = []
    cats, rr = set(sp["info_categories"]), set(sp["result_related"])
    ids = [p["id"] for p in sp["parts"]] + [c["id"] for c in sp["context"]]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    problems += check_provenance(sp)
    for p in sp["parts"] + sp["context"]:
        for i in p["info"]:
            if i not in cats:
                problems.append(f"{p['id']}: unknown info category {i}")
    for p in sp["parts"]:
        if set(p["info"]) & rr:
            problems.append(f"{p['id']}: result-related info outside `context`")
        slots = {f for _, f, _, _ in Formatter().parse(p["text"]) if f}
        if slots - SLOTS:
            problems.append(f"{p['id']}: unknown slots {sorted(slots - SLOTS)}")
    for c in sp["context"]:
        if "none" in c["levels"]:
            problems.append(f"{c['id']}: context at level none")
    for e in [e for es in sp["pipeline"].values() for e in es]:
        if e["info"] in rr:
            problems.append(f"pipeline {e['info']}: result-related")
    for level in LEVELS:
        sets = {(a, v): info_set(sp, a, v, level) for a, vs in VARIANTS.items() for v in vs}
        ref = sets[("forecast", "forecast_direct")]
        for key, s in sets.items():
            if s != ref:
                problems.append(f"parity at level {level}: {key[1]} differs from forecast_direct "
                                f"(only here: {sorted(s - ref)}; missing: {sorted(ref - s)})")
        if level == "none" and ref & rr:
            problems.append("result-related info at level none")
    return problems


def check_provenance(sp: dict) -> list[str]:
    """Internal documentation (prompts/provenance.yaml), checked only where the file exists:
    one entry per part and context id, each with decision, status and source."""
    if not PROVENANCE.exists():
        return []
    pv = yaml.safe_load(PROVENANCE.read_text(encoding="utf-8"))
    problems = []
    for sec in ("parts", "context"):
        ids, documented = [e["id"] for e in sp[sec]], set(pv.get(sec) or {})
        problems += [f"{i}: not in provenance.yaml" for i in ids if i not in documented]
        problems += [f"provenance.yaml: {i} is not in spec.yaml" for i in documented - set(ids)]
        for i in set(ids) & documented:
            e = pv[sec][i]
            problems += [f"{i}: no {f} in provenance.yaml" for f in ("decision", "source", "status") if not e.get(f)]
            if e.get("source") == "own" and not e.get("changes"):
                problems.append(f"{i}: source 'own' needs a reason in `changes` (provenance.yaml)")
    return problems


def _slug(condition: str) -> str:
    return re.sub(r"\W+", "_", condition or "").strip("_").lower()


def background(study: str, level: str, condition: str | None) -> str:
    """The shared context text: identical for every approach (information parity)."""
    out = []
    for c in context_entries(spec(), level):
        for cand in c["file"].split("|"):
            f = FD / cand.strip().format(study=study, condition_slug=_slug(condition))
            if f.exists():
                out.append(f.read_text(encoding="utf-8").strip())
                break
        else:
            raise FileNotFoundError(f"{c['id']}: none of {c['file']}")
    return "\n\n".join(out)


def transition(study: str) -> str:
    return (MATERIALS / study / "context" / "transition.md").read_text(encoding="utf-8").strip()


def render(approach: str, variant: str, level: str, slots: dict, annotate: bool = False) -> list[dict]:
    """Messages for one call. With annotate=True every part is preceded by its id (for review)."""
    msgs = {}
    for p in parts(spec(), approach, variant, level):
        text = p["text"].format(**slots)
        if annotate:
            text = f"⟦{p['id']} · {', '.join(p['info']) or '–'}⟧\n{text}"
        role = p["role"]
        if role not in msgs:
            msgs[role] = text
        else:
            msgs[role] += ("\n" if p.get("attach") and not annotate else "\n\n") + text
    return [{"role": r, "content": msgs[r]} for r in ("system", "user") if r in msgs]
