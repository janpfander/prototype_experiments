#!/usr/bin/env python3
"""Offline vLLM inference for the factorial design, one model per call (runs on a Slurm GPU cluster).

Standalone: needs only vLLM and the Python standard library. Run from the repository root:

  python3 run.py --model google/gemma-4-26B-A4B-it --tp 1 --batch smoke1
  python3 run.py --model deepseek-ai/DeepSeek-V4-Flash-0731 --tp 4 --batch final1 --limit 5

--model   Hugging Face id (as in models.txt) or our alias (key of models.json)
--tp      number of GPUs (tensor parallel); default from models.txt
--batch   input folder data/<batch>/; results go to <out>/<batch>/<alias>/
--limit   smoke mode: only the first N calls of every input file
--runs    run only the input files of these runs, e.g. --runs 3 (files <cell>-run3[-pNN]);
          for parallel jobs of one model, one per run. Without it a job takes every file.
--only    run only input files whose name contains one of these strings (write --only=-run3
          if the string starts with a dash)

Input:  data/<batch>/<alias>/<unit>.jsonl.gz, one call per line (key, model, messages,
        temperature, seed, max_tokens, thinking; `same_messages: true` instead of messages =
        the previous line's messages, so each prompt is stored once per file). A unit is one design cell x run, or a part of
        it (at most a few thousand calls), e.g. PDn0-run1-p02.
Output: <out>/<batch>/<alias>/<unit>.jsonl, one answer per line (key, model, seed, thinking,
        text = answer without reasoning, reasoning, reasoning_closed, token counts,
        finish_reason, status = validate.py verdict, ...), or key + error. Retries: every
        answer is checked with the call's `check` rule (validate.py, the same file our pipeline
        uses); an invalid one is asked again with the call's `retries` seeds (at most 3), each
        retry written as its own line with its own key, `attempt` k and `retry_of` = the call's key. A unit file is written only once it is complete
        (via .tmp), so a restarted job skips finished units. <out>/<batch>/<alias>/run-<job>.json
        (one file per job, so parallel jobs don't overwrite each other) records code commit,
        model, revision, vLLM version, sampling settings, Slurm job and the files it took.
Settings per model (revision, engine arguments, reasoning switch and tags): models.json.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from validate import check as check_answer   # noqa: E402  the same rule as fd.validate (copied by fd.batch export)


def load_config(model: str) -> tuple[str, dict]:
    cfgs = {k: v for k, v in json.loads((ROOT / "models.json").read_text(encoding="utf-8")).items()
            if not k.startswith("_")}
    for alias, c in cfgs.items():
        if model in (alias, c["hf_id"]):
            return alias, c
    raise SystemExit(f"{model} is not in models.json")


def default_tp(hf_id: str) -> int | None:
    f = ROOT / "models.txt"
    for line in f.read_text().splitlines() if f.exists() else []:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == hf_id:
            return int(parts[2])
    return None


def read_unit(path: str, alias: str) -> list[dict]:
    """A line with `same_messages: true` has the previous line's messages (written once per file)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        reqs = [json.loads(line) for line in fh if line.strip()]
    prev, prev_check = None, None
    for r in reqs:
        if r["model"] != alias:
            raise SystemExit(f"{path}: request for model {r['model']}, not {alias}")
        if r.pop("same_messages", False):
            if prev is None:
                raise SystemExit(f"{path}: same_messages on the first line")
            r["messages"] = prev
        if r.pop("same_check", False):
            r["check"] = prev_check
        prev, prev_check = r["messages"], r.get("check")
    return reqs


def split_reasoning(text: str, think_start: str, think_end: str, thinking: bool = False,
                    start_in_prompt: bool = False) -> tuple[str, str | None, bool]:
    """Return (answer, reasoning, closed).

    Reasoning runs from think_start to the FIRST think_end after it; the answer is the rest.
    start_in_prompt: the chat template already opened the reasoning (DeepSeek, Qwen, MiniMax), so
    with reasoning on the output starts inside it and holds only the end tag.
    closed=False: reasoning was started but never ended (usually cut off by max_tokens)."""
    start = text.find(think_start) if think_start else -1
    if start < 0 and thinking and start_in_prompt:
        start, think_start = 0, ""                       # reasoning opened by the prompt
    if start >= 0:
        body = text[start + len(think_start):]
        if think_end and think_end in body:
            reasoning, _, answer = body.partition(think_end)
            return _clean(answer), _clean(reasoning), True
        return "", _clean(body), False                   # no end tag: cut off by max_tokens
    return _clean(text), None, True


def _clean(answer: str) -> str:
    """Drop special tokens left in the text (models run with skip_special_tokens false), e.g.
    <|message_model|>, <|content_text|>, <turn|>, <|channel>, <｜end▁of▁sentence｜>."""
    return re.sub(r"<\|[A-Za-z_:]+\|?>|<[A-Za-z_:]+\|>|<｜[^｜>]*｜>", "", answer).strip()


def json_params(enabled: bool):
    """Structured JSON output (only for calls without reasoning; models.json guided_json)."""
    if not enabled:
        return {}
    try:
        from vllm.sampling_params import StructuredOutputsParams     # newer vLLM
        return {"structured_outputs": StructuredOutputsParams(json_object=True)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams        # older vLLM
        return {"guided_decoding": GuidedDecodingParams(json_object=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=None)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--revision", default=None, help="must match models.json if given")
    ap.add_argument("--runs", nargs="+", type=int, default=None, help="only input files of these runs (<cell>-run<r>[-pNN])")
    ap.add_argument("--only", nargs="+", default=None, help="only input files whose name contains one of these")
    a = ap.parse_args()

    alias, cfg = load_config(a.model)
    if a.revision and a.revision != cfg["revision"]:
        raise SystemExit(f"--revision {a.revision} differs from models.json ({cfg['revision']})")
    tp = a.tp or default_tp(cfg["hf_id"]) or cfg["engine"].get("tensor_parallel_size", 1)
    units = sorted(glob.glob(str(ROOT / "data" / a.batch / alias / "*.jsonl.gz")))
    if a.runs:
        units = [u for u in units if re.search(r"-run(%s)(-p\d+)?\.jsonl\.gz$" % "|".join(map(str, a.runs)), Path(u).name)]
    if a.only:
        units = [u for u in units if any(s in Path(u).name for s in a.only)]
    out_dir = Path(a.out) / a.batch / alias
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [u for u in units if not (out_dir / (Path(u).name[:-len(".jsonl.gz")] + ".jsonl")).exists()]
    print(f"[{alias}] batch {a.batch}: {len(units)} input files, {len(units) - len(todo)} done, {len(todo)} to run"
          + (f" (smoke: first {a.limit} calls each)" if a.limit else "")
          + (f" [--runs {' '.join(map(str, a.runs))}]" if a.runs else "")
          + (f" [--only {' '.join(a.only)}]" if a.only else ""), flush=True)
    if not todo:
        return

    os.environ.update(cfg.get("env", {}))               # before vLLM is imported
    import vllm
    from vllm import LLM, SamplingParams
    import torch

    engine = dict(cfg.get("engine", {}), tensor_parallel_size=tp)
    llm = LLM(model=cfg["hf_id"], revision=cfg["revision"], **engine)
    tok = llm.get_tokenizer()
    max_len = llm.llm_engine.model_config.max_model_len
    # the model's own recommended sampling settings (generation_config.json: top_p, top_k, ...);
    # temperature, seed and max_tokens come from each request
    dsp = llm.get_default_sampling_params() if hasattr(llm, "get_default_sampling_params") else None
    defaults = {k: getattr(dsp, k) for k in ("top_p", "top_k", "min_p", "repetition_penalty")
                if dsp is not None and hasattr(dsp, k)}
    meta = {"model": alias, "hf_id": cfg["hf_id"], "revision": cfg["revision"], "vllm_version": vllm.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID")}
    run_info = meta | {"code_commit": os.environ.get("CODE_COMMIT"), "tensor_parallel_size": tp, "engine": engine,
                       "sampling_defaults": defaults, "retry_rule": "validate.py, retries listed per call", "limit": a.limit, "runs": a.runs, "only": a.only, "max_model_len": max_len,
                       "files": [Path(u).name for u in todo],
                       "config": cfg, "python": sys.version, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    job = os.environ.get("SLURM_JOB_ID") or f"local-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    (out_dir / f"run-{job}.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    for u in todo:
        name = Path(u).name[:-len(".jsonl.gz")]
        reqs = read_unit(u, alias)[:a.limit] if a.limit else read_unit(u, alias)
        lines, by_mode = [], {}
        for r in reqs:
            by_mode.setdefault(bool(r["thinking"]), []).append(r)
        t0, n_tok = time.time(), 0

        def generate(group: list[dict], thinking: bool) -> list[tuple[dict, dict]]:
            """Answer a list of calls in one vLLM batch; (call, output line) pairs."""
            nonlocal n_tok
            kwargs = cfg["thinking_kwargs"]["on" if thinking else "off"]
            if kwargs is None:
                return [(r, {"key": r["key"], "error": f"reasoning {'on' if thinking else 'off'} not available for {alias}"})
                        for r in group]
            extra = json_params(cfg.get("guided_json", False) and not thinking)
            out, convs, params, keep = [], [], [], []
            for r in group:
                try:
                    n_prompt = len(tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True, **kwargs))
                except Exception:                     # tokenizer without a chat template (DeepSeek V4): vLLM checks itself
                    n_prompt = 0
                if n_prompt + r["max_tokens"] > max_len:
                    out.append((r, {"key": r["key"], "error": f"prompt_too_long: {n_prompt} + {r['max_tokens']} > {max_len}"}))
                    continue
                convs.append(r["messages"])
                params.append(SamplingParams(temperature=r["temperature"], seed=r["seed"], max_tokens=r["max_tokens"],
                                             skip_special_tokens=cfg.get("skip_special_tokens", True), **defaults, **extra))
                keep.append(r)
            if not keep:
                return out
            t1 = time.time()
            res = llm.chat(convs, sampling_params=params, use_tqdm=False, chat_template_kwargs=kwargs)
            dt = (time.time() - t1) / len(keep)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            for r, o in zip(keep, res):
                c = o.outputs[0]
                answer, reasoning, closed = split_reasoning(c.text, cfg.get("think_start", "<think>"),
                                                            cfg.get("think_end", "</think>"), thinking,
                                                            cfg.get("think_start_in_prompt", False))
                n_tok += len(c.token_ids)
                out.append((r, {"key": r["key"], "model": alias, "seed": r["seed"], "thinking": thinking, "text": answer,
                                "reasoning": reasoning, "reasoning_closed": closed,
                                "prompt_tokens": len(o.prompt_token_ids or []), "completion_tokens": len(c.token_ids),
                                "finish_reason": c.finish_reason, "latency_s": round(dt, 4), **meta, "time": stamp}))
            return out

        def status(r: dict, line: dict) -> str | None:
            """validate.check on one answer; None if the call carries no rule (older batches)."""
            ck = r.get("check")
            if ck is None or "error" in line:
                return None
            return check_answer(line["text"], line["finish_reason"], ck["keys"], ck.get("lo"), ck.get("hi"), ck.get("integer"))[1]

        n_retry = n_fixed = 0
        for thinking, group in by_mode.items():
            todo_now = group
            for attempt in range(0, 1 + max((len(r.get("retries") or []) for r in group), default=0)):
                if not todo_now:
                    break
                if attempt:                                # retry k: same prompt, the k-th listed seed and key
                    todo_now = [dict(r, seed=r["retries"][attempt - 1]["seed"], key=r["retries"][attempt - 1]["key"],
                                     _orig=r.get("_orig", r["key"]))
                                for r in todo_now if len(r.get("retries") or []) >= attempt]
                    n_retry += len(todo_now)
                again = []
                for r, line in generate(todo_now, thinking):
                    st = status(r, line)
                    if st is not None:
                        line["status"] = st
                    if attempt:
                        line["attempt"], line["retry_of"] = attempt, r["_orig"]
                    lines.append(line)
                    if st is not None and st != "ok":
                        again.append(r)
                    elif attempt and st == "ok":
                        n_fixed += 1
                todo_now = again
        tmp = out_dir / (name + ".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for ln in lines:
                fh.write(json.dumps(ln, ensure_ascii=False) + "\n")
        os.replace(tmp, out_dir / (name + ".jsonl"))
        el = time.time() - t0
        print(f"[{alias}] {name}: {len(lines)} answers ({n_retry} retries, {n_fixed} made valid) in {el:.0f} s "
              f"({n_tok / max(el, 1e-9):.0f} output tok/s)", flush=True)


if __name__ == "__main__":
    main()
