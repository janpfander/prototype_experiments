# Prototype experiments

Experimental follow-up to the Silicon Sample Benchmark. A forecast prototype and a persona prototype predict the results of a megastudy, with the model, the effect information and reasoning made equal.

**Status: preregistration, version of 2026-12-14.** The registered run has not started. The registered version is release v1.0.0 of this repository, archived on Zenodo: <https://doi.org/10.5281/zenodo.25213789>.

## Contents

- `preregistration.qmd`: the preregistration. Render with `quarto render preregistration.qmd`.
- `docs/index.html`: the rendered preregistration, to read in a browser at <https://janpfander.github.io/prototype_experiments/>.
- `R/functions.R`, `R/01_analysis.R`: the registered analysis. `Rscript R/01_analysis.R [run_dir] [human_inputs] [out_dir]`, from the root of the repository.
- `R/00_export_human_inputs.R`: exports the human side of the analysis (observed effects and the redraws of the participants) from the repository of the benchmark.
- `R/02_illustration.R`: builds a simulated data set in the format of a run and makes the illustration figures of the preregistration from it. The data are random numbers.
- `tests/01_check_scoring_against_benchmark.R`: checks that the scoring code reproduces the scores and intervals of the benchmark.
- `tests/02_smoke_test.R`: runs the analysis on the output of a technical test run of the pipeline, with the human effects put in a random order, so that no test run is scored against the real human results.
- `pipeline/`: the simulation pipeline with its prompts, the texts of the study, the persons and the settings of the models. Its own `README.md` describes it.
- `figures/`: Figure 1 with its script, and the illustration figures.
- `data_checksums.txt`: SHA-256 checksum of the file with the human data that the analysis reads. `software_versions.txt`: R and package versions.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0), except for the data of the General Social Survey (see below).

## Data

The persons of the persona prototype (`pipeline/data/persona_pool.csv`, `pipeline/data/drawn_persons_run1.csv`) are respondents of the General Social Survey 2024. These data remain under the terms of the General Social Survey. Citation: Davern, Michael; Bautista, Rene; Freese, Jeremy; Herd, Pamela; and Morgan, Stephen L. General Social Survey 1972-2024. [Machine-readable data file]. Principal Investigator, Michael Davern; Co-Principal Investigators, Rene Bautista, Jeremy Freese, Pamela Herd, and Stephen L. Morgan. NORC ed. Chicago, 2026. 1 datafile and 1 codebook (2024 Release 3a).

The data are not part of this repository: the human effects of the megastudy and the output of the simulation pipeline live in `data/`, which is not tracked. Without them, `R/02_illustration.R` still runs, because it simulates all of its data.
