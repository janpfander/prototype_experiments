#!/usr/bin/env python3
"""How far is a batch? From the repository root (plain python3):

  python3 status.py <batch> [--out results]

Per model: input files and calls (data/<batch>/<model>/), finished files and answers
(<out>/<batch>/<model>/), error lines. A file counts as finished once its result file exists.
"""
import argparse
import glob
import gzip
import json
import os


def count(path, opener):
    n = err = 0
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
                err += '"error"' in line and bool(json.loads(line).get("error"))
    return n, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    base = os.path.join("data", a.batch)
    if not os.path.isdir(base):
        raise SystemExit(f"no folder {base}")
    print(f"{'model':20} {'files':>6} {'done':>6} {'calls':>9} {'answers':>9} {'errors':>7}")
    for model in sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))):
        ins = sorted(glob.glob(os.path.join(base, model, "*.jsonl.gz")))
        calls = sum(count(f, gzip.open)[0] for f in ins)
        done = ans = err = 0
        for f in ins:
            res = os.path.join(a.out, a.batch, model, os.path.basename(f)[:-len(".gz")])
            if os.path.exists(res):
                n, e = count(res, open)
                done, ans, err = done + 1, ans + n, err + e
        print(f"{model:20} {len(ins):6} {done:6} {calls:9,} {ans:9,} {err:7,}")


if __name__ == "__main__":
    main()
