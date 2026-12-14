"""Write one job as a submission bundle and validate it with the template's checker.

Tier 3 (every job): the 16 x 13 effects, predictions/<team>_T3_primary_v1.csv.
Tier 1 (persona jobs): one row per synthetic respondent, as the persona submissions delivered it.
  raw_data_deposit/<team>_raw.csv holds the persona's answers under the study's item names plus
  the profile (year of birth and the demographic answers given in the prompt); the template's own
  clean_submission() turns it into predictions/<team>_T1_primary_v1.csv (recodes, composites,
  age_band), exactly as `make clean` does for a team. The composites it builds are compared with
  the pipeline's own (fd.aggregate.persona_outcomes); a difference stops the export.
"""
from __future__ import annotations

import hashlib
import json
import subprocess

import pandas as pd

from fd.paths import TEMPLATE
from fd.personas import SURVEY_YEAR

LIB = TEMPLATE / "scripts" / "lib"
DEMOGRAPHICS = ["gender", "race", "education", "income", "party"]   # as answered in the profile; age_band is built by the template


def _team(cell, design: dict, model: str, run: int) -> str:
    return f"{design['export']['team_prefix']}-{cell.code}-{model}-run{run}"


def _write_metadata(out_dir, cell, team: str, tier: int, fname: str, model: str, run: int) -> None:
    sha = hashlib.sha256((out_dir / "predictions" / fname).read_bytes()).hexdigest()
    meta = {
        "team_id": team,
        "team_name": "Factorial design (core team)",
        "contact": "core-team",
        "creators": [],
        "abstract": f"Factorial setting {cell.code}: variant={cell.variant}, effect information={cell.context}, "
                    f"reasoning={cell.reasoning}; model {model}, run {run}.",
        "license": "CC-BY-4.0",
        "tier": tier,
        "entry": "primary",
        "approach_family": cell.approach,
        "models": [model],
        "code_repository": None,
        "code_doi": None,
        "disclosure_class": "A",
        "escrow_doi": None,
        "zenodo_doi": None,
        "prediction_files": [{"file": f"predictions/{fname}", "sha256": sha}],
        "coverage": {"interventions": 16, "outcomes": 13},
        "blinding_attestation": True,                 # required by the template's check
        "factorial_cell": cell.as_dict() | {"model": model, "run": run},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_bundle(cell, ate: pd.DataFrame, design: dict, out_dir, model: str, run: int) -> str:
    """Tier 3: condition, outcome, ate."""
    team = _team(cell, design, model, run)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{team}_T3_primary_v1.csv"
    ate = ate.sort_values(["condition", "outcome"])
    ate.assign(ate=ate["ate"].round(4)).to_csv(pred_dir / fname, index=False)
    _write_metadata(out_dir, cell, team, 3, fname, model, run)
    return fname


def profile_ids(parsed: pd.DataFrame, m: dict) -> pd.Series:
    """Unique respondent id within a job: condition number (study order, 00 = control) + persona id.
    The persona id alone repeats across conditions (new people per condition, numbered from 0)."""
    num = {c["condition"]: i for i, c in enumerate(m["conditions"])}
    return parsed["condition"].map(lambda c: f"c{num[c]:02d}") + "-" + parsed["persona_id"].astype(str)


def raw_export(parsed: pd.DataFrame, m: dict) -> pd.DataFrame:
    """The persona answers as a raw Tier-1 export (target item names; clean_submission accepts them)."""
    items = [it["item"] for it in m["items"]]
    raw = pd.DataFrame({"profile_id": profile_ids(parsed, m), "condition": parsed["condition"],
                        "year_birth": SURVEY_YEAR - parsed["age"].astype(int)})
    for k in DEMOGRAPHICS:
        raw[k] = parsed[k]
    return pd.concat([raw, parsed[items].reset_index(drop=True).set_axis(raw.index)], axis=1)


def write_tier1_bundle(cell, parsed: pd.DataFrame, respondents: pd.DataFrame, design: dict, out_dir,
                       model: str, run: int, m: dict) -> str:
    """Tier 1 for a persona job: raw export -> template's clean_submission() -> predictions file."""
    team = _team(cell, design, model, run)
    raw_dir, pred_dir = out_dir / "raw_data_deposit", out_dir / "predictions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_path, fname = raw_dir / f"{team}_raw.csv", f"{team}_T1_primary_v1.csv"
    raw_export(parsed, m).to_csv(raw_path, index=False)
    r_code = (f'suppressPackageStartupMessages({{library(jsonlite); source("{LIB}/clean_lib.R")}}); '
              f'invisible(clean_submission("{raw_path}", "{pred_dir / fname}"))')
    p = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, cwd=LIB)   # clean_lib.R sources submission_spec.R relative to it
    if p.returncode != 0:
        raise RuntimeError(f"clean_submission() failed for {team}:\n{p.stderr}")
    _compare_with_pipeline(pd.read_csv(pred_dir / fname), respondents, m, team)
    _write_metadata(out_dir, cell, team, 1, fname, model, run)
    return fname


def _compare_with_pipeline(t1: pd.DataFrame, respondents: pd.DataFrame, m: dict, team: str) -> None:
    """The template's composites must equal the pipeline's (the effects are computed from the latter)."""
    ours = respondents.assign(profile_id=profile_ids(respondents, m)).set_index("profile_id")
    theirs = t1.set_index("profile_id").reindex(ours.index)
    problems = []
    if theirs.isna().all(axis=1).any():
        problems.append(f"{int(theirs.isna().all(axis=1).sum())} respondents missing in the Tier-1 file")
    for o in (x["outcome"] for x in m["outcomes"]):
        a, b = theirs[o].astype(float), ours[o].astype(float)
        n_na = int((a.isna() != b.isna()).sum())          # missing on one side only (e.g. set to NA by clean.R)
        if n_na:
            problems.append(f"{o}: missing in {n_na} rows on one side only")
        d = (a - b).abs().max()                           # NaN only if both sides are missing everywhere
        if not (d <= 1e-9 or (a.isna() & b.isna()).all()):
            problems.append(f"{o}: max difference {d}")
    for k in ["condition"] + list(m["moderators"]):
        if not (theirs[k].astype(str) == ours[k].astype(str)).all():
            problems.append(f"{k} differs")
    if problems:
        raise ValueError(f"Tier-1 file of {team} disagrees with the pipeline: " + "; ".join(problems))


def check_bundle(out_dir) -> tuple[bool, str]:
    """Run the template's check_submission() on the bundle. Returns (passed, report)."""
    r_code = (f'suppressMessages({{source("{LIB}/submission_spec.R"); source("{LIB}/check_lib.R")}}); '
              f'res <- check_submission("metadata.json", dir = "{out_dir}"); print(res)')
    p = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, cwd=out_dir)
    report = p.stdout + p.stderr
    (out_dir / "check_report.txt").write_text(report, encoding="utf-8")
    return ("FAIL" not in report and p.returncode == 0), report
