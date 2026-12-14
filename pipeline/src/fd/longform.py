"""Long files for scoring and analysis: one file per kind,
one column per factor, every job of the design (setting x model x run) stacked.

  python -m fd.longform [--store NAME]       reads runs/<study>/<store>/gen/, writes runs/<study>/<store>/for_analysis/

  predictions.csv.gz       one row per job x intervention x outcome x prediction: the predicted effect
                           (ATE) of the job (forecasts: median of the answers, D-AGG; personas: condition
                           mean minus control mean). prediction = main (forecasts: the first main_answers
                           valid answers per question in draw order; personas: all persons) | all_answers
                           (forecasts only: all answers_per_prompt answers, secondary noise analysis).
                           208 rows per persona job, 2 x 208 per forecast job.
  forecast_answers.csv.gz  every single forecast answer before combining: one row per job x
                           intervention x outcome x draw (draw = the j-th of answers_per_prompt answers;
                           in_main = among the first main_answers valid answers of its question in draw
                           order, the answers behind the main prediction).
  persona_answers.csv.gz   every persona's raw answers: one row per job x condition x person, the
                           person's profile (GSS respondent id, age, state, the six demographics), then one
                           column per survey item (D-PER).
  jobs.csv                 one row per job: factors, calls, invalid first answers, answers valid after a
                           retry, invalid after all retries, failed (> 5% invalid), tokens.

  attempt (answer files): 0 = the call itself, k = its k-th retry with a new seed.
  Reasoning diagnostics. Answer files (the accepted answer): chars_before_json / chars_after_json =
  visible characters before / after the JSON object (whitespace and code fences not counted), a proxy
  for visible reasoning (it can also be a short remark); reasoning_chars = length of the reasoning the
  runner split off (thinking tags), which can occur with reasoning off too. jobs.csv:
  valid_with_text_before_json (accepted answers with chars_before_json > 0); over every attempt
  (calls and retries): n_attempts, attempts_text_before_json, attempts_text_after_json,
  attempts_reasoning (attempts with split-off reasoning).

Factor columns (all files): setting, approach, call_structure, effect_info, reasoning, model,
model_size, run. call_structure: one_intervention (prototype, one intervention x 13 outcomes per
call) | one_outcome (16 interventions x one outcome per call) | persona.
"""
from __future__ import annotations

import argparse

import pandas as pd

from fd import aggregate as A
from fd import validate as V
from fd.design import gen_cells, jobs, load
from fd.paths import out_root
from fd.pipelines import labels, materials

DIAG = ["attempt", "chars_before_json", "chars_after_json", "reasoning_chars"]   # per accepted answer
CALL = {"forecast_direct": "one_intervention", "forecast_outcome": "one_outcome", "persona_demo": "persona"}


def factor_cols(cell, model: str, size: str, run: int) -> dict:
    return {"setting": cell.code, "approach": cell.approach, "call_structure": CALL.get(cell.variant, cell.variant),
            "effect_info": cell.context, "reasoning": cell.reasoning, "model": model, "model_size": size, "run": run}


def forecast_answers(cell, parsed: pd.DataFrame, m: dict) -> pd.DataFrame:
    outcomes = [o["outcome"] for o in m["outcomes"]]
    if cell.variant == "forecast_outcome":      # one row per call: outcome + keys "1".."16"
        labs = labels(m)
        long = parsed.melt(id_vars=["outcome", "draw", *DIAG], value_vars=[c for c in labs if c in parsed],
                           var_name="lab", value_name="answer")
        long["condition"] = long.pop("lab").map(labs)
    else:                                         # one row per call: condition + 13 outcome columns
        long = parsed.melt(id_vars=["condition", "draw", *DIAG], value_vars=[o for o in outcomes if o in parsed],
                           var_name="outcome", value_name="answer")
    return long[["condition", "outcome", "draw", *DIAG, "answer"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=None, help="result store (default: design.yaml)")
    ap.add_argument("--design", default=None)
    a = ap.parse_args()
    design = load(a.design)
    if a.store:
        design["store"] = a.store
    m = materials(design["study"])
    root = out_root(design)
    size = {x["alias"]: x.get("group", "") for x in design["models"]}
    items = [it["item"] for it in m["items"]]
    n_main = design["settings"].get("main_answers")

    preds, fc, pe, jl, missing = [], [], [], [], []
    for cell in gen_cells(design):
        for model, r in jobs(design):
            d = root / "gen" / cell.code / model / f"run{r}"
            if not (d / "calls.csv").exists():
                missing.append(f"{cell.code} {model} run{r}")
                continue
            f = factor_cols(cell, model, size[model], r)
            calls = pd.read_csv(d / "calls.csv")
            if "first_status" not in calls:     # jobs run before retries existed
                calls["first_status"], calls["attempt"] = calls["status"], 0
            n_inv = int((calls.status != "ok").sum())
            jl.append(f | {"calls": len(calls), "invalid_first_answer": int((calls.first_status != "ok").sum()),
                           "valid_after_retry": int(((calls.attempt > 0) & (calls.status == "ok")).sum()),
                           "invalid_after_retries": n_inv, "failed": n_inv > V.FAILED_SHARE * len(calls),
                           "valid_with_text_before_json": int(((calls.status == "ok") & (calls.get("chars_before_json", 0) > 0)).sum()),
                           **{c: int(calls[c].sum()) if c in calls else None for c in
                              ("n_attempts", "attempts_text_before_json", "attempts_text_after_json", "attempts_reasoning")},
                           "prompt_tokens": int(calls.prompt_tokens.sum()),
                           "completion_tokens": int(calls.completion_tokens.sum())})
            if not (d / "ate_raw.csv").exists():   # no valid answer at all: in jobs.csv only (failed)
                continue
            preds.append(pd.read_csv(d / "ate_raw.csv").assign(**f, prediction="main"))
            if (d / "ate_all.csv").exists():
                preds.append(pd.read_csv(d / "ate_all.csv").assign(**f, prediction="all_answers"))
            parsed = pd.read_csv(d / "parsed.csv")
            if "attempt" not in parsed:          # jobs run without retries
                parsed["attempt"] = 0
            for c in DIAG:                       # jobs evaluated before a column existed
                if c not in parsed:
                    parsed[c] = pd.NA
            if cell.approach == "persona":
                prof = [c for c in parsed.columns if c not in items and c != "model"]
                pe.append(parsed[prof + [i for i in items if i in parsed]].assign(**f))
            else:
                fa = forecast_answers(cell, parsed, m)
                if n_main:   # the same selection as the main prediction (fd.aggregate.first_valid)
                    q = A.question_column(cell)
                    main = set(map(tuple, A.first_valid(parsed, cell, n_main)[[q, "draw"]].values))
                    fa["in_main"] = [(a, d) in main for a, d in zip(fa[q], fa.draw)]
                else:
                    fa["in_main"] = True
                fc.append(fa.assign(**f))

    if not jl:
        raise SystemExit(f"no finished jobs under {root / 'gen'}")
    out = root / "for_analysis"
    out.mkdir(parents=True, exist_ok=True)
    fcols = list(factor_cols(gen_cells(design)[0], "", "", 0))

    def write(frames, name, rest):
        if not frames:
            return
        df = pd.concat(frames, ignore_index=True)
        df = df[fcols + [c for c in rest if c in df] + [c for c in df.columns if c not in fcols and c not in rest]]
        df.to_csv(out / name, index=False)
        print(f"{name:26s} {len(df):>10,} rows")

    write(preds, "predictions.csv.gz", ["prediction", "condition", "outcome", "ate"])
    write(fc, "forecast_answers.csv.gz", ["condition", "outcome", "draw", "in_main", *DIAG, "answer"])
    write(pe, "persona_answers.csv.gz", ["condition", "persona_id", "gss_id", "age", "state", *m["moderators"], *DIAG, *items])
    pd.DataFrame(jl).to_csv(out / "jobs.csv", index=False)
    print(f"jobs.csv                   {len(jl):>10,} jobs   -> {out}")
    if missing:
        print(f"\n{len(missing)} jobs of the design not (yet) run, left out:", *missing[:20], sep="\n  ")


if __name__ == "__main__":
    main()
