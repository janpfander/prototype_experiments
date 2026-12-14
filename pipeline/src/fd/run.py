"""Run the factorial design: settings x models x runs.

  python -m fd.run plan [--personas N]           settings, calls and token estimates (no calls)
  python -m fd.run run [--only CODE ..] [--models ALIAS ..] [--runs R ..] [--personas N] [--no-check]
                                                 answers -> parse -> aggregate -> export -> check

The answers come from the result store (filled by fd.batch import); jobs whose answers are
not all there are skipped and listed.

Outputs per job (setting x model x run):  runs/<study>/<store>/gen/<code>/<model>/run<r>/
    calls.csv  parsed.csv  ate_raw.csv  [means.csv  respondents.csv]
Submission bundle per job:                runs/<study>/<store>/cells/<code>/<model>/run<r>/
    metadata.json  predictions/<team>_T3_primary_v1.csv  check_report.txt
Tier-1 bundle per persona job:            runs/<study>/<store>/cells_tier1/<code>/<model>/run<r>/
    metadata.json  raw_data_deposit/<team>_raw.csv  predictions/<team>_T1_primary_v1.csv  check_report.txt
Run log:                                  runs/<study>/<store>/run_log.csv
Long files for analysis (fd.longform):    runs/<study>/<store>/for_analysis/
"""
from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fd import aggregate as A
from fd import export
from fd import validate as V
from fd.client import MissingResult, make_client
from fd.design import gen_cells, jobs, load
from fd.paths import out_root
from fd.pipelines import build_requests, check, check_spec, labels, materials, retries


class PendingRetries(Exception):
    """Some invalid answers still lack retries the cluster has not made yet: the job is not
    complete and is not evaluated (export again to get the missing retries)."""


class NoValidAnswer(Exception):
    """Every call of a job stayed invalid after its retries: the job is failed, no prediction."""


def select_cells(design: dict, only: list[str] | None):
    return [c for c in gen_cells(design) if not only or c.code in only]


def plan(design: dict) -> pd.DataFrame:
    rows = []
    for c in gen_cells(design):
        try:
            reqs = build_requests(c, design, model="m", run=1)
        except FileNotFoundError as e:
            print(f"{c.code}: cannot build ({e})")
            continue
        tin = sum(sum(len(x["content"]) for x in r.messages) for r in reqs) // 4
        rows.append({"code": c.code, "variant": c.variant, "context": c.context, "reasoning": c.reasoning,
                     "calls_per_run": len(reqs), "approx_prompt_tokens_per_run": tin})
    df = pd.DataFrame(rows)
    n_runs = sum(m["runs"] for m in design["models"])
    print(df.to_string(index=False))
    print(f"\n{len(df)} settings x {n_runs} model runs = {len(df) * n_runs} prediction sets; "
          f"{df.calls_per_run.sum():,} calls per run, {df.calls_per_run.sum() * n_runs:,} in total; "
          f"~{df.approx_prompt_tokens_per_run.sum() * n_runs / 1e9:.2f}B prompt tokens in total.")
    return df


def _explode_outcome(parsed: pd.DataFrame, m: dict) -> pd.DataFrame:
    """forecast_outcome: one row per call (one outcome, keys "1".."16") -> one row per
    (condition, draw) with the 13 outcomes as columns."""
    labs = labels(m)
    long = parsed.melt(id_vars=["model", "draw", "outcome"], value_vars=list(labs), var_name="lab", value_name="v")
    long["condition"] = long["lab"].map(labs)
    return long.pivot_table(index=["condition", "model", "draw"], columns="outcome", values="v").reset_index()


def answer(client, req, spec: dict) -> dict:
    """The first valid of the call and its retries: the call itself, then up to
    RETRIES new seeds. Offline, a retry the cluster did not make (its answer is missing) ends
    the attempts."""
    rec = client.complete(req)
    vals, status = check(rec, spec)
    first, attempt, used, missing = status, 0, rec, False
    seen = [rec]                                   # every attempt, for the reasoning diagnostics
    if vals is None:
        for rq in retries(req):
            try:
                r = client.complete(rq)
            except MissingResult:
                missing = True
                break
            seen.append(r)
            v, st = check(r, spec)
            attempt, used, status = rq.meta["attempt"], r, st
            if v is not None:
                vals = v
                break
    return {"rec": used, "vals": vals, "status": status, "first_status": first,
            "attempt": attempt, "retry_missing": missing, "n_attempts": len(seen),
            "attempts_text_before_json": sum(V.chars_before_json(x.get("text")) > 0 for x in seen),
            "attempts_text_after_json": sum(V.chars_after_json(x.get("text")) > 0 for x in seen),
            "attempts_reasoning": sum(bool(x.get("reasoning")) for x in seen)}


def run_job(cell, design: dict, model: str, run: int, client, workers: int) -> dict:
    m = materials(design["study"])
    reqs = build_requests(cell, design, model, run)
    specs = [check_spec(cell, m, q.meta) for q in reqs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(lambda qs: answer(client, *qs), zip(reqs, specs)))
    n_pending = sum(o["retry_missing"] for o in outs)
    if n_pending:
        raise PendingRetries(n_pending)

    is_persona = cell.approach == "persona"
    rows, calls = [], []
    for req, o in zip(reqs, outs):
        rec = o["rec"]
        calls.append({"key": req.key, "model": req.model, "seed": req.seed, "condition": req.meta["condition"],
                      "status": o["status"], "first_status": o["first_status"], "attempt": o["attempt"],
                      "retry_missing": o["retry_missing"], "finish_reason": rec.get("finish_reason"),
                      "chars_before_json": V.chars_before_json(rec.get("text")),
                      **{k: o[k] for k in ("n_attempts", "attempts_text_before_json", "attempts_text_after_json",
                                          "attempts_reasoning")},
                      "cache_hit": rec.get("cache_hit"), "prompt_tokens": rec.get("prompt_tokens"),
                      "completion_tokens": rec.get("completion_tokens"), "latency_s": rec.get("latency_s")})
        if o["vals"] is None:
            continue   # invalid after all retries: left out and counted
        base = {"condition": req.meta["condition"], "model": req.model, "attempt": o["attempt"],
                "chars_before_json": V.chars_before_json(rec.get("text")),
                "chars_after_json": V.chars_after_json(rec.get("text")),
                "reasoning_chars": len(rec.get("reasoning") or "")}
        if is_persona:
            p = req.meta["persona"]
            base |= {"persona_id": p["persona_id"], "gss_id": p.get("gss_id"), "age": p.get("age"), "state": p.get("state"),
                     **{k: p[k] for k in m["moderators"]}}
        else:
            base |= {"draw": req.meta["draw"]}
            if "outcome" in req.meta:
                base["outcome"] = req.meta["outcome"]
        rows.append(base | o["vals"])

    calls, parsed = pd.DataFrame(calls), pd.DataFrame(rows)
    d = out_root(design) / "gen" / cell.code / model / f"run{run}"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.csv"):        # no outputs of an earlier run of this job may stay behind
        f.unlink()
    calls.to_csv(d / "calls.csv", index=False)
    log = {"n_calls": len(calls), "cache_hits": int(calls.cache_hit.fillna(False).sum()),
           "invalid_first": int((calls.first_status != "ok").sum()), "retried_ok": int(((calls.attempt > 0) & (calls.status == "ok")).sum()),
           "invalid_final": int((calls.status != "ok").sum()), "retry_missing": int(calls.retry_missing.sum()),
           "truncated_first": int((calls.first_status == "cut_off").sum()),
           "prompt_tokens": int(calls.prompt_tokens.sum()), "completion_tokens": int(calls.completion_tokens.sum())}
    log["failed"] = log["invalid_final"] > V.FAILED_SHARE * len(calls)     # setting reported as failed
    if parsed.empty:
        raise NoValidAnswer(log)
    shape = {"forecast_outcome": _explode_outcome}.get(cell.variant, lambda p, _: p)
    how, n_main = design["settings"]["aggregate"], design["settings"].get("main_answers")
    res_all = None
    if cell.approach == "forecast" and n_main and n_main < design["settings"]["answers_per_prompt"]:
        res = A.aggregate(cell, shape(A.first_valid(parsed, cell, n_main), m), m, how)   # main: first n_main valid answers
        res_all = A.aggregate(cell, shape(parsed, m), m, how)                            # secondary: all valid answers
    else:
        res = A.aggregate(cell, shape(parsed, m), m, how)

    parsed.to_csv(d / "parsed.csv", index=False)
    res["ate"].to_csv(d / "ate_raw.csv", index=False)
    if res_all is not None:
        res_all["ate"].to_csv(d / "ate_all.csv", index=False)
    if res["means"] is not None:
        res["means"].to_csv(d / "means.csv", index=False)
    if res["respondents"] is not None:
        res["respondents"].to_csv(d / "respondents.csv", index=False)
    return {"res": res, "log": log, "parsed": parsed}


def run(design: dict, only, models, runs, check: bool, workers: int) -> None:
    client = make_client(design)
    log, missing = [], []
    try:
        for cell in select_cells(design, only):
            for model, r in jobs(design, models, runs):
                try:
                    keys = [q.key for q in build_requests(cell, design, model, r)]
                except FileNotFoundError as e:
                    missing.append((cell.code, model, r, f"cannot build: {e}", ""))
                    continue
                n_have = len(client.store.has(keys))
                if n_have < len(keys):
                    missing.append((cell.code, model, r, len(keys) - n_have, len(keys)))
                    continue
                try:
                    g = run_job(cell, design, model, r, client, workers)
                except MissingResult:
                    missing.append((cell.code, model, r, "?", "?"))
                    continue
                except PendingRetries as e:
                    missing.append((cell.code, model, r, f"retries pending for {e.args[0]} calls", len(keys)))
                    continue
                except NoValidAnswer as e:   # failed job: logged, no bundle, the run goes on
                    log.append({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                **cell.as_dict(), "model": model, "run": r, **e.args[0], "check_passed": False})
                    print(f"{cell.code:6s} {model:20s} run{r}  calls={e.args[0]['n_calls']:6d}  no valid answer  FAILED")
                    continue
                out = out_root(design) / "cells" / cell.code / model / f"run{r}"
                export.write_bundle(cell, g["res"]["ate"], design, out, model, r)
                ok, _ = export.check_bundle(out) if check else (None, "")
                ok1 = None
                if cell.approach == "persona" and design["export"].get("tier1_personas"):
                    out1 = out_root(design) / "cells_tier1" / cell.code / model / f"run{r}"
                    export.write_tier1_bundle(cell, g["parsed"], g["res"]["respondents"], design, out1, model, r,
                                              materials(design["study"]))
                    ok1, _ = export.check_bundle(out1) if check else (None, "")
                    ok = ok and ok1 if check else ok
                log.append({"time": dt.datetime.now().isoformat(timespec="seconds"),
                            **cell.as_dict(), "model": model, "run": r, **g["log"], "check_passed": ok})
                print(f"{cell.code:6s} {model:20s} run{r}  calls={g['log']['n_calls']:6d}  "
                      f"invalid={g['log']['invalid_first']}->{g['log']['invalid_final']}  "
                      f"{'FAILED  ' if g['log']['failed'] else ''}"
                      f"check={'PASS' if ok else ('skipped' if ok is None else 'FAIL')}"
                      f"{'' if ok1 is None else ' (Tier 3 + Tier 1)'}")
    finally:
        client.close()
    if log:
        path = out_root(design) / "run_log.csv"
        new = pd.DataFrame(log)
        if path.exists():
            new = pd.concat([pd.read_csv(path), new])
        new.to_csv(path, index=False)
        print(f"\nlog: {path}")
    if missing:
        print(f"\n{len(missing)} jobs skipped, answers missing (code, model, run, missing, total):")
        for x in missing:
            print("  ", *x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--design", default=None)
    ap.add_argument("--only", nargs="*", help="setting codes, e.g. FDn0 PDg0")
    ap.add_argument("--models", nargs="*", help="model aliases")
    ap.add_argument("--runs", nargs="*", type=int)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--personas", type=int, default=None,
                    help="override personas_per_condition (test runs only; the frozen design keeps its value)")
    ap.add_argument("--store", default=None, help="result store name (runs/<study>/<store>.sqlite); test runs use their own, e.g. test1")
    a = ap.parse_args()
    design = load(a.design)
    if a.personas:
        design["settings"]["personas_per_condition"] = a.personas
    if a.store:
        design["store"] = a.store
    if a.cmd == "plan":
        plan(design)
    else:
        run(design, a.only, a.models, a.runs, not a.no_check, a.workers)


if __name__ == "__main__":
    main()
