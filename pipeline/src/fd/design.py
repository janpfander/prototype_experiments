"""Expand design.yaml into settings and runs.

A *setting* fixes everything that changes the prompt or the call (variant, context, reasoning).
A *job* is one setting on one model in one run: it gives one prediction set (16 x 13 effects).
Combining models, runs or answers (aggregation, RQ4) is done afterwards from the stored answers.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict

import yaml

from fd.paths import FD

FACTORS = ["variant", "context", "reasoning"]

ABBR = {"forecast_direct": "FD", "forecast_outcome": "FO", "persona_demo": "PD",
        "none": "n", "general": "g", "outcome_specific": "o", "off": "0", "on": "1"}


def load(path=None) -> dict:
    return yaml.safe_load(open(path or FD / "design.yaml", encoding="utf-8"))


@dataclass(frozen=True)
class Cell:
    variant: str
    context: str
    reasoning: str = "off"

    @property
    def approach(self) -> str:
        return self.variant.split("_")[0]

    @property
    def thinking(self) -> bool:
        return self.reasoning == "on"

    @property
    def gen_code(self) -> str:
        """e.g. FDg1 = forecast, one intervention per call, general effect information, reasoning on."""
        return "".join(ABBR[getattr(self, f)] for f in FACTORS)

    @property
    def code(self) -> str:
        return self.gen_code

    def as_dict(self) -> dict:
        return asdict(self) | {"approach": self.approach, "code": self.code}


def _excluded(d: dict, design: dict) -> bool:
    return any(all(d.get(k) == v for k, v in ex.items()) for ex in design.get("exclude", []))


def gen_cells(design: dict) -> list[Cell]:
    """Every setting: the factor combinations without the excluded ones."""
    f = design["factors"]
    out = []
    for combo in itertools.product(*(f[n] for n in FACTORS)):
        c = Cell(**dict(zip(FACTORS, combo)))
        if not _excluded(c.as_dict(), design):
            out.append(c)
    return out


cells = gen_cells


def models(design: dict) -> list[dict]:
    return design["models"]


def jobs(design: dict, only_models: list[str] | None = None, only_runs: list[int] | None = None):
    """(model alias, run) pairs of the design."""
    for m in design["models"]:
        if only_models and m["alias"] not in only_models:
            continue
        for r in range(1, m["runs"] + 1):
            if only_runs and r not in only_runs:
                continue
            yield m["alias"], r
