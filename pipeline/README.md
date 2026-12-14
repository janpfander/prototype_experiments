# Simulation pipeline

The pipeline that produces the model answers of the prototype experiments: it builds every prompt
of the design, runs the five models offline with vLLM on a Slurm GPU cluster, checks each answer,
combines the answers into predicted effects and writes them in the format of the Silicon Sample
Benchmark. The preregistration and the analysis code are in the root of this repository
(`../preregistration.qmd`, `../R/`).

| | |
|---|---|
| Preregistration | <https://janpfander.github.io/prototype_experiments/> |
| Target study | the megastudy on trust in climate scientists (16 text interventions, 13 outcomes, U.S. adults) |
| Submission template and study materials | [janpfander/silicon-sample-submission](https://github.com/janpfander/silicon-sample-submission) (copy in `vendor/submission_template/`) |
| Model answers and outputs | [TODO after the run: Zenodo DOI] |

## What is fixed before the first call

| What | File | SHA-256 |
|---|---|---|
| Every prompt text, with its information categories | `prompts/spec.yaml`; study texts in `materials/megastudy/`; example prompts as the models get them in `prompts/rendered/` | in `SHA256SUMS` |
| The design: settings, numbers, seeds, token budgets | `design.yaml` | in `SHA256SUMS` |
| Persona pool: 2,796 GSS 2024 respondents, raked to census quotas | `data/persona_pool.csv` | `fe889a79a4087156224d012852a69892855ad2f4e135680a086dfd1e3f18e799` |
| The 17,000 simulated persons (17 conditions × 1,000), the same in every persona setting and model | `data/drawn_persons_run1.csv` | `06a75dfe8822439369034a55291d42718af54c03f5db4558d77b3d1607a3f8f9` |
| Models: Hugging Face id, pinned revision (last commit before 2026-09-02), engine settings | `cluster/models.json`, `cluster/models.txt` | in `SHA256SUMS` |
| Validity rule and retries | `src/fd/validate.py` (the same file runs on the cluster) | in `SHA256SUMS` |

`SHA256SUMS` lists every file of this folder. Software: Python 3.13 (`requirements.lock.txt`),
vLLM 0.35.0 on the cluster, R with `jsonlite`, `digest`, `tidyverse` for the template's checks.

## Design

| Prototype | One call | Answer | Combined to an effect by |
|---|---|---|---|
| **Forecast** | one intervention: the model predicts its effect on all 13 outcomes | 13 effects (JSON) | median of the answers |
| **Persona** | one simulated person (a GSS 2024 respondent's demographics) reads one text and answers the survey | 44 item answers (JSON) | condition mean minus control mean |

| Factor | Levels | Applies to |
|---|---|---|
| Effect information | none · general · outcome-specific (the same text for both prototypes) | both |
| Model | DeepSeek V4 Flash · MiniMax M3 · Inkling · Qwen3.8 27B · Gemma 4 26B-A4B | both |
| Reasoning | off · on | forecasts only (personas: off) |

| | Forecast | Persona | Total |
|---|---|---|---|
| Settings | 6 (3 information × 2 reasoning) | 3 (3 information) | 9 |
| Calls per setting and model | 16 interventions × 120 answers = 1,920 | 17 conditions × 1,000 persons = 17,000 | |
| Calls per model | 11,520 | 51,000 | 62,520 |
| Calls, 5 models | | | **312,600** |

Setting codes: prototype (`FD` forecast, `PD` persona) + effect information (`n` none, `g` general,
`o` outcome-specific) + reasoning (`0` off, `1` on), e.g. `FDg1`, `PDo0`.

Forecasts: each question is asked 120 times (draws 0–119; seed = `seed` of `design.yaml` + 1,000 × run + draw). The main prediction
is the median of the first 12 valid answers in draw order; all 120 serve the analysis of the number
of answers. An invalid answer (cut off, no readable JSON, a missing number, a value out of range; for
personas also a value that is not a whole number, as the survey's answer options are) is asked again
with a new preset seed (seed + k × 1,000,000), up to 3 times, and the first valid retry takes its
place. An answer that stays invalid is left out; for forecasts the next draw then enters the main
prediction. A setting with more than 5% invalid answers after retries is reported as failed. A job
whose retries are not all back yet is not evaluated; the next export sends the missing retries.

Both prototypes get the same information at each level (*information parity*); this is checked in
code whenever prompts are built (`fd.prompts.check`).

## How it works

```
materials/        study texts, outcomes, items (from the template)
data/             persona pool and drawn persons
prompts/spec.yaml every prompt text
design.yaml       factors, models, numbers
      │
      ▼  fd.batch export            one request per call, each with a hash key
data/<batch>/<model>/*.jsonl.gz ──► cluster/run.py (vLLM, offline, Slurm; one job per model)
      │                             checks each answer, asks invalid ones again (max. 3)
      ▼  fd.batch import            answers into runs/<study>/<store>.sqlite, matched by key
      ▼  fd.batch report            form checks only: complete, valid, not cut off
      ▼  fd.run run
runs/.../gen/          parsed answers, effects per job
runs/.../cells/        Tier-3 bundle per job (template format, checked by check_submission())
runs/.../cells_tier1/  Tier-1 bundle per persona job (one row per simulated person)
      ▼  fd.longform
runs/.../for_analysis/ the files the analysis in ../R/ reads
```

## Reproduce

All commands from this folder.

| Route | Steps | GPUs |
|---|---|---|
| **Re-analyse** the published model answers | 1 → import the downloaded answers → 4 | no |
| **Re-run** the models | 1 → 3 → 4 | yes (step 3) |

Answers are matched to their prompts by a hash of the request, so the pipeline rebuilds every
prompt on both routes, from the files in this folder.

```bash
# 1. environment
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
Rscript -e 'install.packages(c("jsonlite", "digest", "tidyverse"))'
export PYTHONPATH=src

# 2. optional: rebuild the persona pool, the drawn persons and the materials (all are included)
bash tools/fetch_data.sh                          # GSS 2024 (NORC) and census files
.venv/bin/python -I tools/build_persona_pool.py   # data/persona_pool.csv (+ .md report)
.venv/bin/python tools/export_persons.py          # data/drawn_persons_run1.csv
.venv/bin/python -m fd.materials                  # materials/megastudy/*.json from the template

# 3. model runs (GPU cluster; details in cluster/README.md)
.venv/bin/python -m fd.batch export --out final1 --repo <run repository>
#    on the cluster, per model:  sbatch run.sbatch <HF id> <GPUs> --batch final1
.venv/bin/python -m fd.batch import <run repository>/results/final1
#    re-analyse route instead:   .venv/bin/python -m fd.batch import <downloaded answers>

# 4. evaluation
.venv/bin/python -m fd.batch report               # form checks: complete, valid, not cut off
.venv/bin/python -m fd.run run                    # effects per job, Tier-3 and Tier-1 bundles
.venv/bin/python -m fd.longform                   # long files for the analysis
```

`.venv/bin/python -m fd.run plan` prints settings, calls and tokens; `tools/render_prompts.py`
rewrites `prompts/rendered/`. Requirements of step 3: vLLM 0.35.0; GPUs per model in
`cluster/models.txt` (1 for the small models, 4–8 for the large ones), about 55 GPU-hours in all;
model weights 52–167 GB (Gemma, Qwen, DeepSeek), 592 GB (Inkling), 854 GB (MiniMax).

### Check that you reproduce the run

| Check | How | Expected |
|---|---|---|
| Same files | `shasum -a 256 -c SHA256SUMS` | all OK |
| Same persons | `tools/export_persons.py` | prints the SHA-256 above |
| Same prompts | `fd.batch export` writes `data/<batch>/manifest.json` | [TODO after the run: hash of the final export] |
| Answers complete | `fd.batch report` | 312,600 of 312,600 answered |
| Bundles | step 4 | every job `check=PASS` (Tier 3 and Tier 1) |

## Output files (`runs/<study>/<store>/for_analysis/`)

Factor columns in every file: `setting`, `approach`, `call_structure`, `effect_info`, `reasoning`,
`model`, `model_size`, `run`.

| File | One row per | Main columns |
|---|---|---|
| `predictions.csv.gz` | job × intervention × outcome × prediction | `prediction` (`main`: forecasts draws 0–11, personas all persons; `all_answers`: forecasts, all 120), `condition`, `outcome`, `ate` (intervention minus control, in outcome units) |
| `forecast_answers.csv.gz` | single forecast answer: job × intervention × outcome × draw | `draw` (0–119), `in_main` (among the first 12 valid answers), `attempt` (0 = the call, k = k-th retry), `chars_before_json`, `chars_after_json`, `reasoning_chars`, `answer` |
| `persona_answers.csv.gz` | simulated person: job × condition × person | `persona_id`, `gss_id`, `age`, `state`, the six demographics, `attempt`, `chars_before_json`, `chars_after_json`, `reasoning_chars`, one column per survey item |
| `jobs.csv` | job | calls, invalid first answers, valid after a retry, invalid after all retries, `failed`, `valid_with_text_before_json`; over every attempt: `n_attempts`, `attempts_text_before_json`, `attempts_text_after_json`, `attempts_reasoning`; tokens |

Reasoning diagnostics: `chars_before_json` and `chars_after_json` count visible characters before and
after the JSON object (whitespace and code fences not counted). They are a proxy: above 0, the model
wrote reasoning or only a short remark. `reasoning_chars` is the length of the reasoning the runner
split off by its tags, which a model can produce with reasoning off too.

## Notes and limitations

- Reasoning "off" closes the models' hidden reasoning, but a model can still reason in its visible
  answer or open a reasoning block; the diagnostics above measure how often it did.
- Three interventions (Funding, High public trust, Consensus) ask participants questions during the
  treatment and then give feedback. Both prototypes get each intervention as one text, feedback
  included; a simulated person does not answer these questions before seeing the feedback.
- The extreme-weather intervention has four versions by home state. A simulated person reads the
  version for its state; a forecaster gets all four with the rule that assigned them
  (`materials/megastudy/context/state_versions.md`).
- Persona pool: ages are ages in 2026 from the GSS birth cohort, so the pool has nobody aged 18 or 19
  (the raking gives the 20–29-year-olds the weight of the 18–29 band); the GSS degree has no separate
  doctorate, so nobody is in the survey's "Doctorate" category; three GSS income brackets that straddle a
  threshold of the survey's brackets are split at random, in proportion to the part below it
  (`tools/build_persona_pool.py`, report in `data/persona_pool.md`).
- Model checkpoints are pinned to their last commit before 2026-09-02, the first public presentation
  of the human results.
- The prompt wording was taken from submissions to the benchmark, deposited before the human results
  were public; see the preregistration.

## License

[TODO]
