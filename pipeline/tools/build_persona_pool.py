"""Build the persona pool from the GSS 2024 and the census quota targets.

  python -I tools/build_persona_pool.py      (from the pipeline folder, after tools/fetch_data.sh)

Writes data/persona_pool.csv (one row per usable GSS respondent) and data/persona_pool.md
(mappings, quota targets, raking result). Both come from public data only.

Personas are real, whole GSS respondents, drawn to the study's quotas (within cells by survey
weight); the home state is drawn within the GSS region.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd

FD = Path(__file__).resolve().parents[1]
GSS = FD / "data" / "gss" / "raw" / "2024" / "GSS2024.dta"
CENSUS_NAT = FD / "data" / "census" / "nc-est2024-alldata-h-file10.csv"
CENSUS_STATES = FD / "data" / "census" / "NST-EST2024-ALLDATA.csv"
OUT = FD / "data" / "persona_pool.csv"
REPORT = FD / "data" / "persona_pool.md"
SURVEY_YEAR = 2026
SEED = 20261204

# ---- the study's answer options (materials/megastudy/moderators.json) ----------------------
AGE_BANDS = [("18-29", 18, 29), ("30-44", 30, 44), ("45-59", 45, 59), ("60+", 60, 200)]
RACES = ["White / Caucasian", "Black / African American", "Hispanic / Latino", "Asian / Asian American", "Other"]
INCOMES = ["Less than $30,000", "$30,000 to $55,999", "$56,000 to $99,999", "$100,000 to $167,999", "$168,000 or more"]


def gender(sex):
    return {1: "Male", 2: "Female"}.get(sex)   # GSS has no third option; "Other" never occurs


def race(hispanic, racecen1):
    """Hispanic origin first (the study's single-choice list has Hispanic / Latino as a race
    option), else the first race mentioned. Census targets are built the same way (alone, not
    Hispanic); multiracial respondents count by their first mention (GSS has no 'two or more')."""
    if pd.isna(hispanic) or pd.isna(racecen1):
        return None
    if hispanic >= 2 or racecen1 == 16:
        return "Hispanic / Latino"
    return {1: "White / Caucasian", 2: "Black / African American"}.get(
        int(racecen1), "Asian / Asian American" if 4 <= racecen1 <= 10 else "Other")


def education(degree, educ):
    """GSS DEGREE has no 'some college, no degree' and no doctorate: high-school graduates with
    13+ years of school count as some college; all graduate degrees as Master's / Professional."""
    if pd.isna(degree):
        return None
    d = int(degree)
    if d == 1 and not pd.isna(educ) and educ >= 13:
        return "Some college or Associate's degree"
    return ["Less than high school", "High school diploma / GED", "Some college or Associate's degree",
            "Bachelor's degree", "Master's degree / Professional degree"][d]


# INCOME16 bins (2024 dollars) -> study bins. Three GSS bins straddle a study threshold; the
# respondent is placed below it with the share of the bin below it (uniform within the bin).
INCOME_SPLIT = {19: (1, 2, 0.6),    # $50,000-59,999: 56k
                22: (2, 3, 0.5),    # $90,000-109,999: 100k
                25: (3, 4, 0.9)}    # $150,000-169,999: 168k


def income(code, rng):
    if pd.isna(code):
        return None
    c = int(code)
    if c in INCOME_SPLIT:
        lo, hi, p = INCOME_SPLIT[c]
        return INCOMES[lo if rng.random() < p else hi]
    if c <= 15:
        return INCOMES[0]           # up to $29,999
    if c <= 18:
        return INCOMES[1]           # $30,000-49,999
    if c <= 21:
        return INCOMES[2]           # $60,000-89,999
    if c <= 24:
        return INCOMES[3]           # $110,000-149,999
    return INCOMES[4]               # $170,000 or over


def party(partyid):
    """The GSS PARTYID stem is the study's question word for word ("Generally speaking, do you
    usually think of yourself as a Republican, Democrat, Independent, or what?"); the study
    asks only the first stage, so leaners count as Independent."""
    if pd.isna(partyid):
        return None
    p = int(partyid)
    return "Democrat" if p <= 1 else "Republican" if 5 <= p <= 6 else "Independent" if p <= 4 else "Other"


def age_band(age):
    return next(b for b, lo, hi in AGE_BANDS if lo <= age <= hi)


# ---- quota targets: census household population 18+, 1 July 2024 -----------------------------
def census_targets() -> tuple[dict, dict]:
    c = pd.read_csv(CENSUS_NAT)
    c = c[(c.UNIVERSE == "H") & (c.MONTH == 7) & (c.YEAR == 2024) & (c.AGE >= 18) & (c.AGE != 999)]
    ga, gr = {}, {}
    for sex, g in (("MALE", "Male"), ("FEMALE", "Female")):
        for b, lo, hi in AGE_BANDS:
            ga[(g, b)] = c.loc[c.AGE.between(lo, hi), f"TOT_{sex}"].sum()
        nh = c[f"NH_{sex}"].sum()
        parts = {"White / Caucasian": c[f"NHWA_{sex}"].sum(), "Black / African American": c[f"NHBA_{sex}"].sum(),
                 "Hispanic / Latino": c[f"H_{sex}"].sum(), "Asian / Asian American": c[f"NHAA_{sex}"].sum()}
        parts["Other"] = nh - parts["White / Caucasian"] - parts["Black / African American"] - parts["Asian / Asian American"]
        gr.update({(g, r): v for r, v in parts.items()})
    tot = sum(ga.values())
    return {k: v / tot for k, v in ga.items()}, {k: v / sum(gr.values()) for k, v in gr.items()}


def rake(df: pd.DataFrame, targets: list[tuple[list[str], dict]], iters: int = 200) -> pd.Series:
    """Iterative proportional fitting of the GSS weight to the quota margins."""
    w = df.weight_gss / df.weight_gss.sum()
    for _ in range(iters):
        for cols, tgt in targets:
            key = pd.Series(list(zip(*(df[c] for c in cols))), index=df.index)
            cur = w.groupby(key).sum()
            w = w * key.map(lambda k: tgt[k] / cur[k])
    return w / w.sum()


def main() -> None:
    gss = pd.read_stata(GSS, convert_categoricals=False)
    gss = gss[gss.wtssps.notna()].copy()            # the cross-section (weighted cases)
    n_all = len(gss)
    rng = random.Random(SEED)
    rows = []
    for _, r in gss.iterrows():
        p = dict(gss_id=int(r.id), year_birth=None if pd.isna(r.cohort) else int(r.cohort),
                 gender=gender(r.sex), race=race(r.hispanic, r.racecen1),
                 education=education(r.degree, r.educ), income=income(r.income16, rng),
                 party=party(r.partyid), region=None if pd.isna(r.region) else int(r.region),
                 weight_gss=float(r.wtssps))
        rows.append(p)
    pool = pd.DataFrame(rows)
    need = ["year_birth", "gender", "race", "education", "income", "party", "region"]
    missing = {c: int(pool[c].isna().sum()) for c in need}
    pool = pool.dropna(subset=need)
    pool["year_birth"] = pool.year_birth.astype(int)
    pool["region"] = pool.region.astype(int)
    pool["age"] = SURVEY_YEAR - pool.year_birth
    pool["age_band"] = pool.age.map(age_band)

    t_ga, t_gr = census_targets()
    pool["weight"] = rake(pool, [(["gender", "age_band"], t_ga), (["gender", "race"], t_gr)])
    cols = ["gss_id", "gender", "year_birth", "age", "age_band", "race", "education", "income", "party",
            "region", "weight_gss", "weight"]
    pool[cols].to_csv(OUT, index=False)

    # ---- report ---------------------------------------------------------------------------
    def table(cols, tgt):
        w0 = pool.weight_gss / pool.weight_gss.sum()
        lines = ["| cell | census | GSS weight | raked |", "|---|---|---|---|"]
        for k in sorted(tgt):
            m = (pool[cols[0]] == k[0]) & (pool[cols[1]] == k[1])
            lines.append(f"| {' × '.join(k)} | {tgt[k]:.3f} | {w0[m].sum():.3f} | {pool.weight[m].sum():.3f} |")
        return "\n".join(lines)
    eff_n = 1 / (pool.weight ** 2).sum()
    REPORT.write_text(f"""# Persona pool (built by `tools/build_persona_pool.py`)

Source: GSS 2024 cross-section (release 3a, weighted cases: {n_all}); quota targets from the
Census Bureau's Vintage 2024 estimates, household population 18+, 1 July 2024. Public data only.

**Pool: {len(pool)} respondents.** Dropped: missing one of the profile answers
({', '.join(f'{k} {v}' for k, v in missing.items() if v)}; a respondent can miss several).
The GSS degree has no separate doctorate, so nobody is in the survey's "Doctorate" category.
Three GSS income brackets that straddle a threshold of the survey's brackets are split at random,
in proportion to the part below the threshold (`INCOME_SPLIT`).

Ages are ages in {SURVEY_YEAR} (birth year from GSS `cohort`), so nobody is 18 or 19; the
raking gives the 20–29-year-olds the weight of the 18–29 band.

Effective sample size of the raked weights: {eff_n:.0f}.

## Quota margins (share of adults)

{table(["gender", "age_band"], t_ga)}

{table(["gender", "race"], t_gr)}
""", encoding="utf-8")
    print(f"{OUT.relative_to(FD)}: {len(pool)} respondents; report {REPORT.relative_to(FD)}")


if __name__ == "__main__":
    sys.exit(main())
