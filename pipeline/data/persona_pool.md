# Persona pool (built by `tools/build_persona_pool.py`)

Source: GSS 2024 cross-section (release 3a, weighted cases: 3309); quota targets from the
Census Bureau's Vintage 2024 estimates, household population 18+, 1 July 2024. Public data only.

**Pool: 2796 respondents.** Dropped: missing one of the profile answers
(year_birth 133, gender 19, race 80, education 3, income 378, party 41; a respondent can miss several).
The GSS degree has no separate doctorate, so nobody is in the survey's "Doctorate" category.
Three GSS income brackets that straddle a threshold of the survey's brackets are split at random,
in proportion to the part below the threshold (`INCOME_SPLIT`).

Ages are ages in 2026 (birth year from GSS `cohort`), so nobody is 18 or 19; the
raking gives the 20–29-year-olds the weight of the 18–29 band.

Effective sample size of the raked weights: 1354.

## Quota margins (share of adults)

| cell | census | GSS weight | raked |
|---|---|---|---|
| Female × 18-29 | 0.095 | 0.071 | 0.095 |
| Female × 30-44 | 0.132 | 0.139 | 0.132 |
| Female × 45-59 | 0.118 | 0.133 | 0.118 |
| Female × 60+ | 0.167 | 0.157 | 0.167 |
| Male × 18-29 | 0.097 | 0.080 | 0.097 |
| Male × 30-44 | 0.132 | 0.128 | 0.132 |
| Male × 45-59 | 0.114 | 0.115 | 0.114 |
| Male × 60+ | 0.145 | 0.175 | 0.145 |

| cell | census | GSS weight | raked |
|---|---|---|---|
| Female × Asian / Asian American | 0.036 | 0.031 | 0.036 |
| Female × Black / African American | 0.065 | 0.067 | 0.065 |
| Female × Hispanic / Latino | 0.092 | 0.082 | 0.092 |
| Female × Other | 0.014 | 0.008 | 0.014 |
| Female × White / Caucasian | 0.306 | 0.314 | 0.306 |
| Male × Asian / Asian American | 0.032 | 0.027 | 0.032 |
| Male × Black / African American | 0.055 | 0.057 | 0.055 |
| Male × Hispanic / Latino | 0.092 | 0.078 | 0.092 |
| Male × Other | 0.013 | 0.009 | 0.013 |
| Male × White / Caucasian | 0.295 | 0.327 | 0.295 |
