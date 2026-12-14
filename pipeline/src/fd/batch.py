"""Batch route to the cluster: export requests, import answers, check their form.

  python -m fd.batch export --out DIR [--models ..] [--runs ..] [--only ..] [--personas N] [--store S] [--chunk N]
                            [--max-per-setting N]
      Writes DIR/<model>/part-0001.jsonl ... with every call not yet answered in the store
      (one line per call: key, model, messages, temperature, seed, max_tokens, thinking),
      and DIR/manifest.json. Identical calls are written once. --max-per-setting N keeps only
      N calls per setting x model x run, spread evenly over it (smoke test: every setting, few calls).
      --repo PATH: instead, write into the shared run repository (a Git repository
      the cluster reads, cloned at PATH): data/<name>/<model>/<cell>-run<r>[-pNN].jsonl.gz (name = basename of --out),
      plus run.py, run.sbatch, models.json, models.txt, status.py from cluster/.

  python -m fd.batch import FILE_OR_DIR ... [--store S]
      Reads the runner's output JSONL (cluster/run.py; e.g. <repo>/results/<name>) into the store. Lines with an
      error are counted and skipped, so their calls are exported again next time.

  python -m fd.batch report [--models ..] [--runs ..] [--only ..] [--personas N] [--store S]
      FORM ONLY: answered / missing, parse rate, values
      out of range, truncated answers, token counts, per setting x model x run. It never
      computes effects and never looks at the human results.

Test runs use their own store (--store test1), so their answers never mix with the final run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import gzip
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

from fd.client import Store
from fd.design import gen_cells, jobs, load
from fd.paths import FD, RUNS
from fd import validate as V
from fd.pipelines import build_requests, check, check_spec, materials, retries


def _select(design, a):
    cells = [c for c in gen_cells(design) if not a.only or c.code in a.only]
    return cells, list(jobs(design, a.models, a.runs))


def _git_commit() -> str:
    """HEAD commit, with '+uncommitted' if the pipeline code differs from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=FD).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "cluster", "prompts", "design.yaml"],
                               capture_output=True, text=True, cwd=FD).stdout.strip()
        return head + ("+uncommitted" if dirty else "")
    except OSError:
        return ""


def export(design: dict, a) -> None:
    store = Store(design["study"], design.get("store", "results"))
    m = materials(design["study"])
    cells, jl = _select(design, a)
    out = Path(a.out)
    name = out.name
    if a.repo:
        out = Path(a.repo) / "data" / name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a new name per export")
    seen, units, skipped_cells = set(), {}, []
    for cell in cells:
        for model, r in jl:
            try:
                reqs = build_requests(cell, design, model, r)
            except FileNotFoundError as e:
                skipped_cells.append(f"{cell.code}: {e}")
                break
            if a.max_per_setting and cell.code not in (a.full or []):
                reqs = _spread(reqs, a.max_per_setting)
            done = store.has([q.key for q in reqs])
            lines = []
            for q in reqs:
                if q.key in seen:
                    continue
                seen.add(q.key)
                spec = check_spec(cell, m, q.meta)
                todo = [q] + retries(q) if q.key not in done else _pending_chain(store, q, spec)
                if not todo:
                    continue
                # the runner checks every answer with this rule (validate.py) and asks again
                # with the listed seeds; each retry is stored under its own key. A call whose stored
                # answer is invalid and whose retries are incomplete is sent as its next missing retry.
                head, rest = todo[0], todo[1:]
                lines.append(head.batch_line() | {"check": spec,
                                                  "retries": [{"seed": rq.seed, "key": rq.key} for rq in rest]})
            if lines:
                units[(model, f"{cell.code}-run{r}")] = lines
    manifest = {"created": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
                "design_sha256": hashlib.sha256((FD / "design.yaml").read_bytes()).hexdigest(),
                "store": design.get("store", "results"), "personas_per_condition": design["settings"]["personas_per_condition"],
                "max_per_setting": a.max_per_setting, "full": a.full or [], "settings": [c.code for c in cells], "jobs": jl,
                "files": {}, "skipped": sorted(set(skipped_cells))}
    per_model = {}
    for (model, unit), lines in units.items():
        d = out / model
        d.mkdir(parents=True, exist_ok=True)
        parts = [lines[i:i + a.chunk] for i in range(0, len(lines), a.chunk)]
        for j, part in enumerate(parts, 1):
            stem = unit if len(parts) == 1 else f"{unit}-p{j:02d}"
            part = _dedupe(part) if a.repo else part   # cluster/run.py restores the messages
            if a.repo:
                f = d / f"{stem}.jsonl.gz"
                with gzip.open(f, "wt", encoding="utf-8") as fh:
                    fh.writelines(json.dumps(ln, ensure_ascii=False) + "\n" for ln in part)
            else:
                f = d / f"{stem}.jsonl"
                f.write_text("".join(json.dumps(ln, ensure_ascii=False) + "\n" for ln in part), encoding="utf-8")
            manifest["files"][str(f.relative_to(out))] = {"calls": len(part), "thinking_calls": sum(x["thinking"] for x in part),
                                                          "distinct_prompts": sum("messages" in x for x in part)}
        per_model[model] = per_model.get(model, 0) + len(lines)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(per_model.values())
    print(f"exported {total:,} calls in {len(manifest['files'])} files to {out}: "
          + ", ".join(f"{m} {n:,}" for m, n in per_model.items()))
    for s_ in manifest["skipped"]:
        print("  skipped", s_)
    if a.repo:
        for f in REPO_FILES:
            shutil.copy2(FD / "cluster" / f, Path(a.repo) / f)
        shutil.copy2(FD / "src" / "fd" / "validate.py", Path(a.repo) / "validate.py")   # the same rule on both sides
        print(f"copied {', '.join(REPO_FILES)}, validate.py to {a.repo}")


def _pending_chain(store, q, spec: dict) -> list:
    """Stored call: [] if its answer or one of its retries is valid, or all retries are stored
    (finally invalid); otherwise the retries from the first missing one on."""
    chain = [q] + retries(q)
    for i, rq in enumerate(chain):
        rec = store.get(rq.key)
        if rec is None:
            return chain[i:]
        if check(rec, spec)[0] is not None:
            return []
    return []


def _spread(reqs: list, n: int) -> list:
    """n calls spread evenly over a setting (smoke runs). The first n would all be repeats of one
    prompt (answers_per_prompt seeds of the same intervention), so a smoke run would see only one
    prompt per setting; spread, it sees n different interventions, outcomes or conditions."""
    if n >= len(reqs):
        return reqs
    return [reqs[round(i * (len(reqs) - 1) / (n - 1))] for i in range(n)] if n > 1 else reqs[:1]


def _dedupe(lines: list[dict]) -> list[dict]:
    """Messages (and the check rule) equal to the previous line's are written once: see below."""
    lines = _dedupe_messages(lines)
    out, prev = [], None
    for ln in lines:
        if prev is not None and ln.get("check") == prev:
            out.append({k: v for k, v in ln.items() if k != "check"} | {"same_check": True})
        else:
            out.append(ln)
            prev = ln.get("check")
    return out


def _dedupe_messages(lines: list[dict]) -> list[dict]:
    """A call whose messages equal the previous call's in the same file carries
    `same_messages: true` instead of the messages (cluster/run.py restores them). The forecast
    prompts are repeated answers_per_prompt times with different seeds; long prompts (all 16
    texts, ~56 KB) are beyond gzip's 32 KB window, so without this a full run would be ~1.5 GB."""
    out, prev = [], None
    for ln in lines:
        if prev is not None and ln["messages"] == prev:
            out.append({k: v for k, v in ln.items() if k != "messages"} | {"same_messages": True})
        else:
            out.append(ln)
            prev = ln["messages"]
    return out


REPO_FILES = ["run.py", "run.sbatch", "models.json", "models.txt", "status.py"]


def import_(design: dict, a) -> None:
    store = Store(design["study"], design.get("store", "results"))
    n_new = n_dup = n_err = 0
    errors = {}
    files = []
    for p in map(Path, a.paths):
        if p.name.endswith((".tar.gz", ".tgz")):
            dest = p.parent / p.name.split(".tar")[0].split(".tgz")[0]
            with tarfile.open(p) as tar:
                tar.extractall(dest, filter="data")
            p = dest
        files += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        for line in f.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                n_err += 1
                errors[r["error"][:80]] = errors.get(r["error"][:80], 0) + 1
                continue
            rec = {k: r.get(k) for k in ("key", "model", "seed", "thinking", "text", "reasoning", "prompt_tokens",
                                         "completion_tokens", "finish_reason", "latency_s")}
            rec["backend"] = "vllm-offline"
            rec["info"] = {k: r.get(k) for k in ("hf_id", "revision", "vllm_version", "gpu", "host", "job_id", "time")}
            if store.put(rec, replace=a.replace):
                n_new += 1
            else:
                n_dup += 1
    store.commit()
    print(f"imported {n_new:,} answers from {len(files)} files; {n_dup:,} already in the store; {n_err:,} errors")
    for e, n in sorted(errors.items(), key=lambda x: -x[1])[:10]:
        print(f"  {n:6d} x {e}")


def report(design: dict, a) -> pd.DataFrame:
    """Form checks only. No effects, no comparison with human results. Per setting x model x run:
    answered calls, invalid first answers by reason, how many a retry made valid, invalid after
    all retries (and whether the setting failed), cut-offs, token counts."""
    store = Store(design["study"], design.get("store", "results"))
    m = materials(design["study"])
    cells, jl = _select(design, a)
    rows = []
    for cell in cells:
        for model, r in jl:
            try:
                reqs = build_requests(cell, design, model, r)
            except FileNotFoundError:
                break
            if a.max_per_setting and cell.code not in (a.full or []):
                reqs = _spread(reqs, a.max_per_setting)
            n_ans = n_first_bad = n_fixed = n_final_bad = n_trunc = n_no_retry = 0
            status, ctoks, rlen = {}, [], []
            for q in reqs:
                rec = store.get(q.key)
                if rec is None:
                    continue
                n_ans += 1
                n_trunc += rec["finish_reason"] == "length"
                ctoks.append(rec["completion_tokens"] or 0)
                rlen.append(len(rec["reasoning"] or ""))
                spec = check_spec(cell, m, q.meta)
                vals, st = check(rec, spec)
                if vals is not None:
                    continue
                n_first_bad += 1
                status[st.split(":")[0]] = status.get(st.split(":")[0], 0) + 1
                for rq in retries(q):
                    rr = store.get(rq.key)
                    if rr is None:
                        n_no_retry += 1
                        break
                    vals, st = check(rr, spec)
                    if vals is not None:
                        break
                n_fixed += vals is not None
                n_final_bad += vals is None
            s = pd.Series(ctoks, dtype=float)
            rows.append({"code": cell.code, "model": model, "run": r, "calls": len(reqs), "answered": n_ans,
                         "invalid_first": n_first_bad,
                         "first_reasons": ", ".join(f"{k} {v}" for k, v in status.items()),
                         "valid_after_retry": n_fixed, "invalid_final": n_final_bad,
                         "retry_missing": n_no_retry,
                         "failed": n_final_bad > V.FAILED_SHARE * n_ans if n_ans else None,
                         "cut_off_first": n_trunc,
                         "completion_tokens_median": s.median() if len(s) else None,
                         "completion_tokens_p95": s.quantile(0.95) if len(s) else None,
                         "reasoning_chars_median": pd.Series(rlen).median() if rlen else None})
    df = pd.DataFrame(rows)
    out = RUNS / design["study"] / f"form_report_{design.get('store', 'results')}.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(df[df.answered > 0].to_string(index=False) if (df.answered > 0).any() else "no answers in the store yet")
    print(f"\n{df.answered.sum():,} of {df.calls.sum():,} calls answered; report: {out}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import", "report"])
    ap.add_argument("paths", nargs="*", help="import: result files or folders")
    ap.add_argument("--out", help="export: new folder")
    ap.add_argument("--design", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--runs", nargs="*", type=int)
    ap.add_argument("--personas", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=4000, help="export: calls per file (a cell x run is split into parts)")
    ap.add_argument("--repo", default=None, help="export: path of the cloned shared run repository")
    ap.add_argument("--full", nargs="*", help="export and report: these setting codes complete despite --max-per-setting (smoke runs)")
    ap.add_argument("--max-per-setting", type=int, default=None, help="export and report: N calls per setting x model x run, spread evenly over it (smoke runs)")
    ap.add_argument("--replace", action="store_true", help="import: overwrite answers already in the store")
    a = ap.parse_args()
    design = load(a.design)
    if a.store:
        design["store"] = a.store
    if a.personas:
        design["settings"]["personas_per_condition"] = a.personas
    if a.cmd == "export":
        if not a.out:
            raise SystemExit("--out is required")
        export(design, a)
    elif a.cmd == "import":
        import_(design, a)
    else:
        report(design, a)


if __name__ == "__main__":
    main()
