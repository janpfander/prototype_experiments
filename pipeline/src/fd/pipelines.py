"""Pipeline variants: build the requests of one setting for one model and run; parse answers.

forecast_direct   one prompt per intervention -> 13 predicted effects (forecast prototype)
persona_demo      one prompt per (persona, condition) -> answers to all 44 items (persona prototype)
forecast_outcome  one prompt per outcome, all 16 interventions -> 16 effects (experiment 2)

Forecasts: k answers per question from one model (different seeds). Personas: every persona
answered by the job's model. Ensembles (several models or runs) are combined afterwards.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from fd import personas as P
from fd import prompts as PR
from fd import validate as V
from fd.client import Request
from fd.materials import state_adaptive_text
from fd.paths import MATERIALS


@lru_cache
def materials(study: str) -> dict:
    d = MATERIALS / study
    m = {n: json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in ("conditions", "outcomes", "items", "moderators")}
    rng = {o["outcome"]: o["range"] for o in m["outcomes"]}
    for it in m["items"]:
        it["range"] = rng[it["outcome"]]
    return m


def _outcome_definitions(m: dict, only: str | None = None) -> str:
    """Forecaster view of the outcomes: every item of a composite with wording and scale,
    reverse coding stated, the newsletter offer page shown (personas see it too: information
    parity). Cleaning notes in brackets are dropped."""
    def clean(q: str) -> str:
        q = re.sub(r"\s*\((?:reverse-coded|recoded)[^)]*\)", "", q).strip()
        return q if q[-1:] in ".?!\"”" else q + "."
    lines = []
    for o in m["outcomes"]:
        if only and o["outcome"] != only:
            continue
        its = [it for it in m["items"] if it["outcome"] == o["outcome"]]
        lo, hi = o["range"]
        head = f"- {o['outcome']} [{lo} to {hi}]"
        if len(its) == 1:
            lines.append(f"{head}: {clean(its[0]['question'])} Scale: {its[0]['scale']}.")
        else:
            lines.append(f"{head}: mean of {len(its)} items.")
            lines += [f"  - {clean(it['question'])} Scale: {it['scale']}." for it in its]
        for it in its:
            if it.get("reverse"):
                lines.append(f"  Scored reversed: outcome = {hi} - answer, so a high outcome value means the {lo}-end of this answer scale.")
            if it["survey"].get("preface"):
                lines.append("  Shown on the page before this question:")
                lines += [f"    {ln}" if ln.strip() else "" for ln in it["survey"]["preface"].splitlines()]
    return "\n".join(lines)


def _control_texts(c0: dict) -> str:
    """All filler texts of the control condition, each labelled with its title."""
    return "\n\n".join(f"CONTROL VERSION {i} ({t}):\n{x}"
                       for i, (t, x) in enumerate(zip(c0["filler_titles"], c0["texts"]), 1))


def forecast_stimulus(c: dict, study: str) -> str:
    """The intervention text a forecaster gets. The state-adaptive text (extreme weather): its four
    participant-facing versions with the rule that assigned them (materials/<study>/context/
    state_versions.md), without the survey's authoring notes and undisplayed references."""
    a = c.get("adaptive")
    if not a:
        return c["texts"][0]
    cases = list(a["cases"].values())
    assignment = "\n".join(
        f"- Version {i}: {x['label']} ({', '.join(x['states'])})" if x["label"]
        else f'- Version {i}: participants who chose "Prefer not to say"' for i, x in enumerate(cases, 1))
    versions = "\n\n".join(f"VERSION {i}\n{x['text']}" for i, x in enumerate(cases, 1))
    tpl = (MATERIALS / study / "context" / "state_versions.md").read_text(encoding="utf-8").strip()
    return tpl.format(assignment=assignment, intro_state=a["intro_state"], intro_generic=a["intro_generic"],
                      versions=versions)


def forecast_slots(m: dict, c: dict, study: str, level: str) -> dict:
    return dict(background=PR.background(study, level, c["condition"]), transition=PR.transition(study),
                control_texts=_control_texts(m["conditions"][0]), intervention_text=forecast_stimulus(c, study),
                outcome_definitions=_outcome_definitions(m), n_outcomes=len(m["outcomes"]))


def labels(m: dict) -> dict:
    """forecast_outcome: numbers "1".."16" -> condition, in the fixed study order (numbers, not
    names: condition names are researcher labels that respondents never saw)."""
    return {str(i): c["condition"] for i, c in enumerate(m["conditions"][1:], 1)}


def _all_interventions_slots(m: dict, study: str, level: str) -> dict:
    texts = "\n\n".join(f"### {lab}\n{forecast_stimulus(c, study)}" for lab, c in zip(labels(m), m["conditions"][1:]))
    return dict(background=PR.background(study, level, None), transition=PR.transition(study),
                control_texts=_control_texts(m["conditions"][0]), interventions=texts,
                outcome_definitions=_outcome_definitions(m), n_outcomes=len(m["outcomes"]) * (len(m["conditions"]) - 1))


def forecast_outcome_slots(m: dict, study: str, level: str, outcome: str) -> dict:
    """All 16 interventions, one outcome (experiment 2)."""
    return _all_interventions_slots(m, study, level) | {"outcome_definitions": _outcome_definitions(m, outcome),
                                                   "n_outcomes": len(m["conditions"]) - 1}


def persona_slots(m: dict, c: dict, study: str, level: str, person: dict, stim: str) -> dict:
    return dict(background=PR.background(study, level, c["condition"]), transition=PR.transition(study),
                persona=P.describe(person), stimulus=stim,
                items=_item_list(m))


def _item_list(m: dict) -> str:
    """Items as respondents saw them: survey order, grouped by block with the block's
    instruction, scale labels from the survey, newsletter offer page before its item.
    Fixed order, survey wording."""
    lines, last_block, last_intro = [], None, None
    for it in sorted(m["items"], key=lambda x: x["survey"]["order"]):
        s = it["survey"]
        if s["block"] != last_block:
            if s.get("preface"):
                lines += ["", "Next page:", s["preface"], ""]
            if s["intro"] and s["intro"] != last_intro:
                lines += ["", s["intro"]]
            elif not s["intro"]:
                lines.append("")
            last_block, last_intro = s["block"], s["intro"]
        lines.append(f"- {it['item']}: {s['text']}  ({s['scale_text']})")
    return "\n".join(lines).strip()


def max_tokens(cell, design: dict) -> int:
    s = design["settings"]
    return s["max_tokens"].get(cell.variant, 1500) + (s["reasoning_tokens"] if cell.thinking else 0)


def build_requests(cell, design: dict, model: str, run: int) -> list[Request]:
    """All calls of one setting on one model in one run. The seeds depend on the run only, so
    every model gets the same seeds and (for personas) the same people in run r."""
    s, study = design["settings"], design["study"]
    m = materials(study)
    base_seed = design["seed"] + 1000 * run
    reqs = []
    common = dict(model=model, temperature=s["temperature"], max_tokens=max_tokens(cell, design), thinking=cell.thinking)

    if cell.variant == "forecast_outcome":
        for o in m["outcomes"]:
            msgs = PR.render("forecast", cell.variant, cell.context, forecast_outcome_slots(m, study, cell.context, o["outcome"]))
            for j in range(s["answers_per_prompt"]):
                reqs.append(Request(seed=base_seed + j, **common, messages=msgs,
                                    meta={"task": "forecast_outcome", "condition": "all", "outcome": o["outcome"],
                                          "draw": j, "outcomes": [o], "labels": labels(m)}))
        return reqs

    if cell.approach == "forecast":
        for c in m["conditions"][1:]:   # one call per intervention
            # prompts/spec.yaml; weather: all 4 versions
            msgs = PR.render("forecast", cell.variant, cell.context, forecast_slots(m, c, study, cell.context))
            for j in range(s["answers_per_prompt"]):
                reqs.append(Request(seed=base_seed + j, **common, messages=msgs,
                                    meta={"task": cell.variant, "condition": c["condition"], "draw": j,
                                          "outcomes": m["outcomes"]}))
        return reqs

    n = s["personas_per_condition"]
    for ci, c in enumerate(m["conditions"]):
        pseed = base_seed if s["same_personas_all_conditions"] else base_seed + 7919 * ci   # new people per condition
        people = P.sample(n, pseed)
        for i, p in enumerate(people):
            if c.get("adaptive"):                          # weather: only the persona's own state version
                stim = state_adaptive_text(c["adaptive"], p["state"])
            else:
                stim = c["texts"][i % len(c["texts"])]      # control: rotate the 3 filler texts
            msgs = PR.render("persona", cell.variant, cell.context,
                             persona_slots(m, c, study, cell.context, p, stim))   # prompts/spec.yaml
            reqs.append(Request(seed=base_seed + i, **common, messages=msgs,
                                meta={"task": "persona", "condition": c["condition"], "persona": p, "items": m["items"]}))
    return reqs


def expected_keys(cell, m: dict) -> list[str]:
    """Keys a parsed answer must have. Nested JSON keys are written as 'group.outcome'."""
    outcomes = [o["outcome"] for o in m["outcomes"]]
    if cell.approach == "persona":
        return [it["item"] for it in m["items"]]
    if cell.variant == "forecast_outcome":
        return list(labels(m))
    return outcomes


def expected_ranges(cell, m: dict) -> dict | None:
    """Valid range per key: a persona answer must lie on the item's scale;
    a forecast effect can be at most the scale's width in either direction. None for
    forecast_outcome: the range depends on the call's outcome (check_spec)."""
    rng = {o["outcome"]: o["range"] for o in m["outcomes"]}
    if cell.approach == "persona":
        return {it["item"]: it["range"] for it in m["items"]}
    if cell.variant == "forecast_outcome":
        return None
    out = {}
    for k in expected_keys(cell, m):
        lo, hi = rng[k.split(".")[-1]]
        out[k] = [lo - hi, hi - lo]
    return out


def check_spec(cell, m: dict, meta: dict) -> dict:
    """What a valid answer to one call holds: keys and their ranges (fd.validate.check)."""
    keys = expected_keys(cell, m)
    ranges = expected_ranges(cell, m)
    if ranges is None:   # forecast_outcome: every key is an effect on the call's outcome
        lo, hi = next(o["range"] for o in m["outcomes"] if o["outcome"] == meta["outcome"])
        ranges = {k: [lo - hi, hi - lo] for k in keys}
    return {"keys": keys, "lo": [ranges[k][0] for k in keys], "hi": [ranges[k][1] for k in keys],
            "integer": [cell.approach == "persona"] * len(keys)}   # survey answers are whole numbers


def retries(req: Request) -> list[Request]:
    """Retry 1..RETRIES of one call: same prompt, seed + k * RETRY_SEED_STEP."""
    return [Request(model=req.model, messages=req.messages, temperature=req.temperature,
                    seed=req.seed + k * V.RETRY_SEED_STEP, max_tokens=req.max_tokens, thinking=req.thinking,
                    meta=req.meta | {"attempt": k}) for k in range(1, V.RETRIES + 1)]


def check(rec: dict, spec: dict) -> tuple[dict | None, str]:
    """Validity of one answer record (fd.validate, the same rule as on the cluster)."""
    return V.check(rec.get("text"), rec.get("finish_reason"), spec["keys"], spec["lo"], spec["hi"], spec.get("integer"))
