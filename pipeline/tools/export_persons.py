"""Write the simulated persons of the persona prototype, before the first call.

  PYTHONPATH=src python tools/export_persons.py [--run 1] [--out data/drawn_persons_run1.csv]

One row per condition x person, in the order of the calls: 17 conditions x personas_per_condition
(design.yaml). The persons come from the same code that builds the requests (fd.pipelines), so the
file is exactly what the persona calls get. They depend on the run only: every persona setting and
every model gets the same persons in run r; the script checks this.
Columns: condition_no (0 = control), condition, person_no (0-based within the condition),
persona_id, gss_id (GSS 2024 respondent), the six demographics as shown in the prompt, age, state
(home state, decides the version of the extreme-weather text), control_text (1-3: which neutral
control text the person reads; empty outside control), seed.
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd

from fd.design import gen_cells, load
from fd.paths import FD
from fd.pipelines import build_requests, materials


def persons(cell, design: dict, model: str, run: int, m: dict) -> pd.DataFrame:
    num = {c["condition"]: i for i, c in enumerate(m["conditions"])}
    n_texts = {c["condition"]: len(c["texts"]) for c in m["conditions"]}
    rows, seen = [], {}
    for req in build_requests(cell, design, model, run):
        c = req.meta["condition"]
        i = seen.get(c, 0)
        seen[c] = i + 1
        p = req.meta["persona"]
        rows.append({"condition_no": num[c], "condition": c, "person_no": i, **p,
                     "control_text": (i % n_texts[c]) + 1 if c == "control" else None, "seed": req.seed})
    df = pd.DataFrame(rows)
    df["control_text"] = df["control_text"].astype("Int64")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    design = load()
    m = materials(design["study"])
    cells = [c for c in gen_cells(design) if c.approach == "persona"]
    models = [x["alias"] for x in design["models"]]
    ref = persons(cells[0], design, models[0], a.run, m)
    for cell in cells:
        for model in models:
            if not persons(cell, design, model, a.run, m).equals(ref):
                raise SystemExit(f"persons differ in {cell.code} {model}: not one file for all settings")
    out = FD / (a.out or f"data/drawn_persons_run{a.run}.csv")
    ref.to_csv(out, index=False)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{len(ref):,} persons ({ref.condition.nunique()} conditions), the same in "
          f"{len(cells)} settings x {len(models)} models -> {out}\nsha256 {sha}")


if __name__ == "__main__":
    main()
