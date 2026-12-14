"""Build structured study materials from the vendored submission template.

Output (materials/megastudy/):
  conditions.json   17 conditions (control + 16), stimulus text(s), interactive flags
  outcomes.json     13 scored outcomes: the survey items behind each, scale, composite rule
  items.json        every post-treatment item a simulated respondent answers
  moderators.json   6 moderators and their exact levels

Run:  .venv/bin/python -m fd.materials   (from the pipeline folder, with PYTHONPATH=src)
"""
from __future__ import annotations

import json
import re

import pandas as pd

from fd.paths import MATERIALS, TEMPLATE

STUDY = "megastudy"

# The 13 scored outcomes, in the template's order (submission_spec.R).
# `items` are the target_labels from codebook.csv whose mean forms the outcome.
OUTCOMES = {
    "trust_multidimensional": [f"trust_{s}_{i}" for s in ("competence", "integrity", "benevolence", "openness") for i in (1, 2, 3)],
    "trust_post": ["trust_post"],
    "distrust_post": ["distrust_post"],
    "funding_perceptions": ["funding_perceptions"],
    "policy_role_mean": [f"policy_role_{i}" for i in range(1, 5)],
    "inst_trust_mean": ["inst_trust_epa", "inst_trust_nasa", "inst_trust_noaa", "inst_trust_universities", "inst_trust_federal_gov"],
    "belief_post": ["belief_post"],
    "concern_mean": [f"concern_{i}" for i in range(1, 4)],
    "policy_general": ["policy_general"],
    "policy_specific_mean": [f"policy_specific_{i}" for i in range(1, 8)],
    "behavior_mean": [f"behavior_{b}" for b in ("meat", "transport", "solar", "fly", "talk", "donate")],
    "donation_ams": ["donation_ams"],
    "newsletter_signup": ["newsletter_signup"],
}
OUTCOME_RANGE = {"donation_ams": (0, 10), "newsletter_signup": (0, 1)}  # all others 0-100

MODERATORS = {
    "gender": ["Male", "Female", "Other"],
    "age_band": ["18-29", "30-44", "45-59", "60+"],
    "race": ["White / Caucasian", "Black / African American", "Hispanic / Latino", "Asian / Asian American", "Other"],
    "education": ["Less than high school", "High school diploma / GED", "Some college or Associate's degree",
                  "Bachelor's degree", "Master's degree / Professional degree", "Doctorate degree / Ph.D."],
    "income": ["Less than $30,000", "$30,000 to $55,999", "$56,000 to $99,999", "$100,000 to $167,999", "$168,000 or more"],
    "party": ["Republican", "Democrat", "Independent", "Other"],
}

# Conditions whose stimulus is not plain text.
INTERACTIVE = {
    "Funding": "respondent answers 4 agreement sliders inside the stimulus",
    "High public trust": "respondent first estimates a percentage, then sees the real figure",
    "Consensus": "respondent estimates scientific agreement on 3 statements",
    "Extreme weather predictions": "state-adaptive: text depends on the respondent's home state (4 cases)",
}


def parse_conditions(qtext: str) -> list[dict]:
    """Split the CONDITION section of questionnaire.txt at '### ' headers."""
    start = qtext.index("### control — filler text 1")
    end = qtext.index("POST-TREATMENT OUTCOMES")
    block = qtext[start:end]
    block = block[: block.rfind("----------------------------------------------------------------------\nTRANSITION")]
    parts = re.split(r"^### (.+)$", block, flags=re.M)[1:]
    filler, conds = [], []
    for title, body in zip(parts[0::2], parts[1::2]):
        body = body.strip()
        if title.startswith("control"):
            filler.append({"title": title.split(":", 1)[1].strip(), "text": body})
        else:
            conds.append({"condition": title.strip(), "texts": [body],
                          "interactive": INTERACTIVE.get(title.strip())})
    return [{"condition": "control", "texts": [f["text"] for f in filler],
             "filler_titles": [f["title"] for f in filler], "interactive": None}] + conds


def parse_state_adaptive(text: str) -> dict:
    """Split the 'Extreme weather predictions' block into what participants actually saw:
    a state -> case mapping, two intros (with / without a state) and four case texts.
    References and risk-category notes (not displayed to participants) are dropped."""
    norm = lambda s: s.replace("Washington, D.C.", "Washington D.C.").strip()
    start = text.index("I. STIMULUS CASE ASSIGNMENT LOGIC")
    sec1 = text[start:text.index("\nII. STIMULUS", start)]
    cases = {}
    for num, label, states in re.findall(r"^Case (\d) – [“”\"](.+?)[“”\"]\s*\n(.+?)$", sec1, flags=re.M):
        cases[num] = {"label": label.strip(), "states": [norm(s) for s in states.split(",")]}
    assert set(cases) == {"1", "2", "3"}, cases
    cases["4"] = {"label": None, "states": ["Prefer not to say"]}
    intro_generic = re.search(r"IF state=.+?:\n(.+?)\n\s*\nELSE:", text, flags=re.S).group(1).strip()
    intro_state = re.search(r"ELSE:\n(.+?)\n\s*\nIntervention page 3", text, flags=re.S).group(1).strip()
    page3 = text[text.index("Intervention page 3"):text.index("References [not displayed")]
    parts = re.split(r"^Case (\d)\s*$", page3, flags=re.M)[1:]
    for num, body in zip(parts[0::2], parts[1::2]):
        cases[num]["text"] = body.strip()
    assert all("text" in c for c in cases.values()), cases.keys()
    return {"intro_state": intro_state, "intro_generic": intro_generic, "cases": cases}


def state_adaptive_text(adaptive: dict, state: str) -> str:
    """The stimulus as a participant from `state` saw it (intro page + one case page)."""
    for c in adaptive["cases"].values():
        if state in c["states"]:
            if c["label"] is None:
                return adaptive["intro_generic"] + "\n\n" + c["text"]
            intro = adaptive["intro_state"].replace("[STATE]", state).replace("[CASE]", c["label"])
            return intro + "\n\n" + c["text"]
    raise KeyError(state)


def parse_survey_items(qtext: str, codebook: pd.DataFrame) -> dict:
    """Respondent-facing wording of every scored item, from the POST-TREATMENT section of
    questionnaire.txt: block intro, item text, scale labels, and the newsletter offer page.
    Returns {target_label: {...}}. Annotations meant for teams ('(Cleaning: …)') are dropped."""
    sec = qtext[qtext.index("POST-TREATMENT OUTCOMES"):qtext.index("END OF SURVEY")]
    q2t = dict(zip(codebook.qualtrics_label, codebook.target_label))
    out, block, block_items, section_intro, block_intro = {}, None, [], None, None
    offer, in_offer, comment_buf = [], False, []

    def close_block(scale=None):
        for lab in block_items:
            if scale and not out[lab]["scale_text"]:
                out[lab]["scale_text"] = scale

    lines = sec.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("--- offer page"):
            in_offer = True
        elif s.startswith("--- end offer page"):
            in_offer = False
        elif in_offer:
            offer.append(s)
        elif s.startswith("## "):
            close_block()
            block, block_items, block_intro = re.sub(r" — sliders.*", "", s[3:]), [], None
        elif s.startswith("# ") and not s.startswith("## "):
            comment_buf.append(s[2:])
            joined = " ".join(comment_buf)
            m = re.search(r'Intro[^"]*"([^"]+)"', joined)
            if m:
                if block is None or s.startswith("# Intro shown") or "OUTCOME" in joined.split("Intro")[0]:
                    section_intro = m.group(1)
                else:
                    block_intro = m.group(1)
                comment_buf = []
            elif re.match(r"^[A-Z ]+OUTCOMES?\b", s[2:]):
                section_intro = None if "PRIMARY" not in s else section_intro
                block = None
                comment_buf = [s[2:]]
        elif s.startswith("["):
            comment_buf = []
            m = re.match(r"\[(\w+) · [^\]]*\]\s*(.*)", s)
            var, text = m.group(1), m.group(2).strip()
            scale = None
            j = i + 1
            while j < len(lines) and lines[j].startswith("    ") and not lines[j].strip().startswith("["):
                t = lines[j].strip()
                if re.match(r"^\d+ =", t):
                    scale = t
                elif not t.startswith("(Cleaning"):
                    text = (text + " " + t).strip()
                j += 1
            lab = q2t[var]
            text = re.sub(r"\s*\(Choices in \$1 increments from \$0 to \$10\.\)", "", text)
            out[lab] = {"qualtrics_var": var, "order": len(out), "block": block,
                        "intro": block_intro or section_intro, "text": text, "scale_text": scale}
            if var == "donation":
                out[lab]["scale_text"] = "$0 to $10, in whole dollars"
            if var == "newsletter":
                out[lab]["scale_text"] = "1 = Yes, 0 = No"
            block_items.append(lab)
            i = j - 1
            # a scale line after several items applies to the whole block
            if scale and len(block_items) > 1 and all(not out[b]["scale_text"] for b in block_items[:-1]):
                close_block(scale)
        i += 1
    close_block()
    offer_text = "\n".join(offer).strip()
    out["newsletter_signup"]["preface"] = offer_text.replace("[ Open Talking Climate newsletter (opens in a new tab) ]",
                                                             "[Link: Open Talking Climate newsletter]")
    return out


def build() -> None:
    out = MATERIALS / STUDY
    out.mkdir(parents=True, exist_ok=True)
    qtext = (TEMPLATE / "survey" / "questionnaire.txt").read_text(encoding="utf-8")
    codebook = pd.read_csv(TEMPLATE / "codebook.csv")

    conditions = parse_conditions(qtext)
    assert len(conditions) == 17, len(conditions)
    for c in conditions:   # weather: personas see their state's case; forecasters the raw block
        if c["condition"] == "Extreme weather predictions":
            c["adaptive"] = parse_state_adaptive(c["texts"][0])   # c["texts"] stays the questionnaire block

    measured = codebook[codebook.section.str.startswith("A.")].set_index("target_label")
    survey = parse_survey_items(qtext, codebook[codebook.section.str.startswith("A.")])
    items = []
    for outcome, labels in OUTCOMES.items():
        for lab in labels:
            row = measured.loc[lab]
            # question/scale: codebook wording (for forecasters; includes cleaning notes)
            # survey: what respondents saw (for personas).
            items.append({"item": lab, "outcome": outcome, "question": row.question_text,
                          "scale": row.response_options, "survey": survey[lab]})
    missing = [it["item"] for it in items if not it["survey"]["scale_text"]]
    assert not missing, f"no scale text parsed for {missing}"
    # funding_perceptions is asked as funding_5 and reversed in cleaning (100 - x).
    for it in items:
        if it["item"] == "funding_perceptions":
            it["reverse"] = True
            it["note"] = "asked as funding_5 (100 = far too much); outcome = 100 - answer"
        if it["item"] == "newsletter_signup":
            it["scale"] = "1 = subscribed, 0 = did not subscribe (after an offer page)"

    outcomes = [{"outcome": o, "items": labs, "range": OUTCOME_RANGE.get(o, (0, 100)),
                 "rule": "mean of items" if len(labs) > 1 else "single item"}
                for o, labs in OUTCOMES.items()]

    for name, obj in [("conditions", conditions), ("outcomes", outcomes), ("items", items),
                      ("moderators", MODERATORS)]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"materials/{STUDY}: {len(conditions)} conditions, {len(outcomes)} outcomes, {len(items)} items")


if __name__ == "__main__":
    build()
