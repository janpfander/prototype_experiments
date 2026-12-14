## Functions of the analysis of the prototype experiments.
## Sourced by R/01_analysis.R and by the scripts in tests/.

suppressMessages(library(tidyverse))

# ---------------------------------------------------------------------------
# The registered design
# ---------------------------------------------------------------------------

design <- tribble(
  ~setting, ~approach,  ~effect_info,       ~reasoning,
  "FDn0",   "forecast", "none",             "off",
  "FDg0",   "forecast", "general",          "off",
  "FDo0",   "forecast", "outcome_specific", "off",
  "FDn1",   "forecast", "none",             "on",
  "FDg1",   "forecast", "general",          "on",
  "FDo1",   "forecast", "outcome_specific", "on",
  "PDn0",   "persona",  "none",             "off",
  "PDg0",   "persona",  "general",          "off",
  "PDo0",   "persona",  "outcome_specific", "off"
)
models <- c("deepseek-v4-flash", "minimax-m3", "inkling", "qwen3.8-27b", "gemma4-26b-a4b")

n_answers_stored <- 120    # answers per forecast
n_answers_main   <- 12     # answers behind a main prediction
n_persons        <- 1000   # simulated persons per condition
# Q5, aggregation curves: the sizes at which the scores are computed, and the
# number of random draws of answers or persons behind the score at one size
curve_answers    <- c(1, 2, 4, 8, 12, 20, 40, 80, 120)
curve_persons    <- c(25, 50, 100, 250, 500, 1000)
n_draws_curve    <- 1000
n_redraws        <- 2000   # redraws of the simulation, of the interventions
max_invalid      <- 0.05   # a job with a larger share of invalid answers has failed
benchmark_gap_r  <- 0.15   # forecasts minus personas in the benchmark (section 5.4)
analysis_seed    <- 20261214

correlation_metrics <- c("pearson_r", "r_outcomes", "r_interventions")
metrics <- c(correlation_metrics, "rmse")

job_id <- function(setting, model) paste(setting, model, sep = "|")
set_id <- function(setting, model, version = "main") paste(setting, model, version, sep = "|")

# The comparisons of section 5. Each is made within a model and then averaged
# over the models. `a` and `b` name settings, with the version of the
# prediction set after a colon where it is not the main one. Several settings
# on a side are compared pair by pair and averaged.
comparisons <- tribble(
  ~question, ~comparison,               ~a,                         ~b,                         ~label,
  "Q1", "q1_none",                 "FDn0",                     "PDn0",                     "Forecast against persona, without effect information",
  "Q1", "q1_outcome",              "FDo0",                     "PDo0",                     "Forecast against persona, with outcome-specific effect information",
  "Q2", "q2_forecast_outcome",     "FDo0",                     "FDn0",                     "Forecast: outcome-specific effect information against none",
  "Q2", "q2_persona_outcome",      "PDo0",                     "PDn0",                     "Persona: outcome-specific effect information against none",
  "Q2", "q2_forecast_general",     "FDg0",                     "FDn0",                     "Forecast: general effect information against none",
  "Q2", "q2_persona_general",      "PDg0",                     "PDn0",                     "Persona: general effect information against none",
  "Q4", "q4_reasoning",            c("FDn1", "FDg1", "FDo1"),  c("FDn0", "FDg0", "FDo0"),  "Forecast: reasoning on against off, over the three levels of effect information",
  "Q4", "q1_none_reasoning",       "FDn1",                     "PDn0",                     "Forecast with reasoning on against persona, without effect information",
  "Q4", "q1_outcome_reasoning",    "FDo1",                     "PDo0",                     "Forecast with reasoning on against persona, with outcome-specific effect information",
  "Q5", "q5_all_against_12",       paste0(c("FDn0", "FDg0", "FDo0"), ":all_answers"),  c("FDn0", "FDg0", "FDo0"), "Forecast: all 120 answers against the first 12, over the three levels of effect information",
  "Q5", "q1_none_all",             "FDn0:all_answers",         "PDn0",                     "Forecast with all 120 answers against persona, without effect information",
  "Q5", "q1_outcome_all",          "FDo0:all_answers",         "PDo0",                     "Forecast with all 120 answers against persona, with outcome-specific effect information",
  "Appendix C", "q1_none_noise_removed",    "FDn0",            "PDn0:noise_removed",       "Forecast against persona with the noise of the persons removed, without effect information",
  "Appendix C", "q1_outcome_noise_removed", "FDo0",            "PDo0:noise_removed",       "Forecast against persona with the noise of the persons removed, with outcome-specific effect information"
)

# Settings of one side of a comparison, as a matrix of set ids (settings x models)
side_ids <- function(side, models) {
  parts   <- str_split_fixed(side, ":", 2)
  version <- if_else(parts[, 2] == "", "main", parts[, 2])
  matrix(outer(seq_along(side), models, \(i, m) set_id(parts[i, 1], m, version[i])),
         nrow = length(side))
}
side_settings <- function(side) str_remove(side, ":.*")

# ---------------------------------------------------------------------------
# Reading a run
# ---------------------------------------------------------------------------

read_run <- function(run_dir) {
  # the pipeline writes `for_analysis/`, its earlier test exports `long_files/`
  folder <- intersect(c("for_analysis", "long_files"), list.files(run_dir))[1]
  long <- function(name) file.path(run_dir, folder, name)
  factor_cols <- cols(setting = "c", approach = "c", call_structure = "c", effect_info = "c",
                      reasoning = "c", model = "c", model_size = "c", run = "i", .default = col_guess())
  list(
    jobs             = read_csv(long("jobs.csv"), col_types = factor_cols),
    predictions      = read_csv(long("predictions.csv.gz"), col_types = factor_cols),
    forecast_answers = read_csv(long("forecast_answers.csv.gz"), col_types = factor_cols, guess_max = 1e5),
    persona_answers  = read_csv(long("persona_answers.csv.gz"), col_types = factor_cols, guess_max = 1e5)
  ) |>
    map(\(d) mutate(d, job = job_id(setting, model), .before = 1))
}

# Shares of the answers of a job with reasoning in the model's reasoning tags
# and with text before or after the JSON. With reasoning off these measure
# visible reasoning (text around the JSON can also be a short remark). One
# forecast call has 13 rows with the same values, so the share of rows is the
# share of calls.
reasoning_columns <- c("reasoning_chars", "chars_before_json", "chars_after_json")
text_around_answer <- function(run) {
  bind_rows(forecast = run$forecast_answers, persona = run$persona_answers, .id = "approach") |>
    summarise(share_reasoning_tags = mean(reasoning_chars > 0),
              share_text_before = mean(chars_before_json > 0),
              share_text_after = mean(chars_after_json > 0),
              .by = c(job, approach, setting, model))
}

# Step 1 of the analysis: is the run complete, and which jobs failed?
# Returns the job table with the checks, the counts per setting and a list of
# problems (empty for a complete run).
check_run <- function(run, persons = n_persons, answers = n_answers_stored) {
  problems <- character()
  expect <- function(ok, text) if (!isTRUE(ok)) problems <<- c(problems, text)

  expected <- expand_grid(design, model = models) |> mutate(job = job_id(setting, model))
  expect(nrow(run$jobs) == nrow(expected) && setequal(run$jobs$job, expected$job),
         paste0("jobs.csv has ", nrow(run$jobs), " jobs, expected the ", nrow(expected),
                " combinations of 9 settings and 5 models"))
  expect(!anyDuplicated(run$jobs$job) && all(run$jobs$run == 1), "a job occurs twice or has a run other than 1")
  expect(nrow(anti_join(run$jobs, design, by = c("setting", "approach", "effect_info", "reasoning"))) == 0,
         "factor columns of jobs.csv disagree with the setting codes")

  answer_rows <- bind_rows(
    run$forecast_answers |> summarise(answers = n() / 13, retried = sum(attempt > 0) / 13, .by = job),
    run$persona_answers |> summarise(answers = n(), retried = sum(attempt > 0), .by = job))
  prediction_rows <- run$predictions |> count(job, prediction) |>
    pivot_wider(names_from = prediction, values_from = n, names_prefix = "rows_")

  jobs <- run$jobs |>
    mutate(planned = if_else(approach == "forecast", 16 * answers, 17 * persons),
           share_invalid = invalid_after_retries / planned,
           failed_recomputed = share_invalid > max_invalid) |>
    left_join(answer_rows, by = "job") |>
    left_join(prediction_rows, by = "job")
  if (!"rows_all_answers" %in% names(jobs)) jobs$rows_all_answers <- NA_integer_

  expect(all(jobs$failed == jobs$failed_recomputed),
         paste("the flag `failed` differs from the 5% rule in:", paste(jobs$job[jobs$failed != jobs$failed_recomputed], collapse = ", ")))
  # a job without any valid answer is in jobs.csv only
  jobs <- jobs |> mutate(answers = coalesce(answers, 0), retried = coalesce(retried, 0))
  expect(all(jobs$answers == jobs$planned - jobs$invalid_after_retries, na.rm = FALSE),
         paste("stored answers differ from planned answers minus invalid ones in:",
               paste(jobs$job[!(jobs$answers %in% (jobs$planned - jobs$invalid_after_retries))], collapse = ", ")))
  expect(all(jobs$retried == jobs$valid_after_retry, na.rm = FALSE),
         "answers with attempt > 0 differ from `valid_after_retry`")
  # A failed job may lack predictions (no valid answer for an intervention or
  # a condition). Its model is left out of the comparisons anyway.
  complete <- !jobs$failed_recomputed
  expect(all(jobs$rows_main[complete] == 208, na.rm = FALSE), "a job that did not fail lacks its 208 main predictions")
  expect(all(jobs$rows_all_answers[complete & jobs$approach == "forecast"] == 208, na.rm = FALSE),
         "a forecast job that did not fail lacks its 208 predictions from all answers")

  expect(all(reasoning_columns %in% names(run$forecast_answers)) && all(reasoning_columns %in% names(run$persona_answers)),
         "an answer file lacks `reasoning_chars`, `chars_before_json` or `chars_after_json`, so the shares of answers with visible reasoning cannot be reported")

  # the same persons in every persona job
  persons_tab <- run$persona_answers |> distinct(condition, persona_id, gss_id, state)
  expect(!anyDuplicated(persons_tab[c("condition", "persona_id")]),
         "a simulated person differs between persona jobs (respondent or state)")

  by_setting <- jobs |>
    summarise(jobs = n(), across(c(planned, invalid_first_answer, valid_after_retry, invalid_after_retries), sum),
              failed_jobs = sum(failed_recomputed), .by = c(setting, approach, effect_info, reasoning))
  list(jobs = jobs, by_setting = by_setting, problems = problems)
}

# Models that enter a comparison. A failed job takes its model out of every
# comparison that uses the job's setting. Q1 and Q2 use the same six settings
# (both prototypes, three levels of effect information, reasoning off), and a
# failed job in any of them takes the model out of both questions (and out of
# Q1 with the noise of the persons removed, Appendix C).
models_in <- function(question, a, b, failed_jobs) {
  used <- if (question %in% c("Q1", "Q2", "Appendix C")) design$setting[design$reasoning == "off"]
          else unique(side_settings(c(a, b)))
  keep(models, \(m) !any(job_id(used, m) %in% failed_jobs))
}

# ---------------------------------------------------------------------------
# The grid of the 208 effects
# ---------------------------------------------------------------------------

# Every vector of effects is in the order of `human$grid`: interventions
# within outcomes, as in the benchmark.
make_grid <- function(human) {
  grid <- human$grid
  outcomes      <- unique(grid$outcome)
  interventions <- unique(grid$condition)
  stopifnot(nrow(grid) == 208,
            identical(grid$outcome, rep(outcomes, each = length(interventions))),
            identical(grid$condition, rep(interventions, times = length(outcomes))))
  rows_of_outcome      <- split(seq_len(208), factor(grid$outcome, outcomes))
  rows_of_intervention <- split(seq_len(208), factor(grid$condition, interventions))
  centring <- function(groups) {
    m <- diag(208)
    for (rows in groups) m[rows, rows] <- m[rows, rows] - 1 / length(rows)
    m
  }
  list(grid = grid, outcomes = outcomes, interventions = interventions,
       key = paste(grid$outcome, grid$condition, sep = "|"),
       rows_of_outcome = rows_of_outcome, rows_of_intervention = rows_of_intervention,
       centre_outcome = centring(rows_of_outcome),            # removes the mean of each outcome
       centre_intervention = centring(rows_of_intervention),  # removes the mean of each intervention
       scale_range = human$scale_range[outcomes])
}

# ---------------------------------------------------------------------------
# Step 2: prediction sets, in percentage points of scale range
# ---------------------------------------------------------------------------

# Forecast answers of every job as a matrix, 208 effects x 120 answers in seed
# order. An answer that is not in the file (invalid after all retries) is NA.
forecast_arrays <- function(forecast_answers, g) {
  forecast_answers |>
    mutate(row = match(paste(outcome, condition, sep = "|"), g$key),
           pp = answer * 100 / g$scale_range[outcome]) |>
    (\(d) { stopifnot(!anyNA(d$row), !anyNA(d$pp), d$draw %in% 0:(n_answers_stored - 1)); d })() |>
    split(~job) |>
    map(\(d) {
      a <- matrix(NA_real_, 208, n_answers_stored)
      a[cbind(d$row, d$draw + 1)] <- d$pp
      a
    })
}

# The valid answers of one intervention in seed order. One call returns the 13
# effects of an intervention, so an answer is there for all 13 or for none.
valid_answers <- function(a, rows) {
  seen <- colSums(!is.na(a[rows, , drop = FALSE]))
  stopifnot(seen %in% c(0, length(rows)))
  which(seen > 0)
}

# The answers behind a prediction from `k` answers: the first `k` valid
# answers in seed order. A valid retry stands in the place of its answer. An
# answer that is invalid after all retries is missing, and the next answer
# takes its place. For k = 12 these are the answers the pipeline marks with
# `in_main`, which `main_answers_check()` verifies.
answer_columns <- function(a, rows, k) head(valid_answers(a, rows), k)

# Per job and intervention: how many answers are valid, how many stand behind
# the main prediction, and whether these are the answers marked `in_main`.
main_answers_check <- function(forecast_answers, answers, g, k = n_answers_main) {
  marked <- forecast_answers |> filter(in_main) |>
    summarise(draws = list(sort(unique(draw))), same_for_all_outcomes = n() == 13 * n_distinct(draw),
              .by = c(job, condition))
  imap_dfr(answers, \(a, job) tibble(
    job = job, intervention = g$interventions,
    valid_answers = map_int(g$rows_of_intervention, \(rows) length(valid_answers(a, rows))),
    used = map(g$rows_of_intervention, \(rows) answer_columns(a, rows, k) - 1L))) |>
    left_join(marked, by = c("job", "intervention" = "condition")) |>
    mutate(answers_in_main = lengths(used),
           same_as_in_main = map2_lgl(used, draws, \(x, y) identical(as.integer(x), as.integer(y))) &
             coalesce(same_for_all_outcomes, FALSE)) |>
    select(job, intervention, valid_answers, answers_in_main, same_as_in_main)
}

# Predicted effects of a forecast job: the median of the first `k` valid
# answers in seed order
forecast_prediction <- function(a, g, k = n_answers_main) {
  out <- numeric(208)
  for (rows in g$rows_of_intervention) {
    use <- answer_columns(a, rows, k)
    out[rows] <- matrixStats::rowMedians(a[rows, use, drop = FALSE])
  }
  out
}

# The 13 outcomes of every simulated person, built from the 44 items as the
# cleaning of the benchmark builds them (clean_submission() of the submission
# template). In the file, `funding_perceptions` is the raw item and the
# outcome is its reverse.
persona_outcomes <- function(persona_answers, g) {
  item_mean <- function(d, items) rowMeans(as.matrix(d[items]), na.rm = TRUE)
  trust <- function(d, facet) item_mean(d, paste0("trust_", facet, "_", 1:3))
  out <- persona_answers |>
    mutate(
      trust_multidimensional = (trust(pick(everything()), "competence") + trust(pick(everything()), "integrity") +
                                  trust(pick(everything()), "benevolence") + trust(pick(everything()), "openness")) / 4,
      funding_perceptions  = 100 - funding_perceptions,
      policy_role_mean     = item_mean(pick(everything()), paste0("policy_role_", 1:4)),
      inst_trust_mean      = item_mean(pick(everything()), paste0("inst_trust_", c("epa", "nasa", "noaa", "universities", "federal_gov"))),
      concern_mean         = item_mean(pick(everything()), paste0("concern_", 1:3)),
      policy_specific_mean = item_mean(pick(everything()), paste0("policy_specific_", 1:7)),
      behavior_mean        = item_mean(pick(everything()), paste0("behavior_", c("meat", "transport", "solar", "fly", "talk", "donate"))),
      newsletter_signup    = case_when(newsletter_signup == 1 ~ 1, newsletter_signup %in% c(0, 2) ~ 0)
    ) |>
    select(job, condition, persona_id, all_of(g$outcomes))
  stopifnot(!anyNA(out))
  out |> mutate(across(all_of(g$outcomes), \(x) x * 100 / g$scale_range[[cur_column()]]))
}

# Persons of every job: per condition a matrix persons x 13 outcomes. The rows
# are the same persons in every job. A person without a valid answer in a job
# is a row of NA there.
persona_arrays <- function(persons, g) {
  conditions <- c("control", g$interventions)
  stopifnot(setequal(unique(persons$condition), conditions))
  ids <- map(set_names(conditions), \(cond) sort(unique(persons$persona_id[persons$condition == cond])))
  persons |>
    split(~job) |>
    map(\(d) map(set_names(conditions), \(cond) {
      rows <- d[d$condition == cond, ]
      as.matrix(rows[match(ids[[cond]], rows$persona_id), g$outcomes])
    }))
}

# Predicted effects of a persona job: mean in a condition minus mean in control
persona_prediction <- function(arrays, g) {
  means <- t(sapply(arrays, colMeans, na.rm = TRUE))
  as.vector(sweep(means[g$interventions, , drop = FALSE], 2, means["control", ]))
}

# ---------------------------------------------------------------------------
# Step 3: scores
# ---------------------------------------------------------------------------

# Scores of every prediction set (columns of `pred`) against every human
# sample (rows of `samples`), as score_samples() of the benchmark
# (analysis/participant_bootstrap.R). Returns a function of `pred` that gives
# one matrix per measure, samples x prediction sets.
make_scorer <- function(samples, g) {
  s_all <- t(samples)
  s_out <- t(samples %*% g$centre_intervention)   # which outcomes change more
  s_int <- t(samples %*% g$centre_outcome)        # which interventions have larger effects
  function(pred) {
    pred <- as.matrix(pred)
    suppressWarnings(list(
      pearson_r       = cor(s_all, pred),
      r_outcomes      = cor(s_out, g$centre_intervention %*% pred),
      r_interventions = cor(s_int, g$centre_outcome %*% pred),
      rmse            = matrix(apply(pred, 2, \(p) sqrt(colMeans((s_all - p)^2))), nrow = ncol(s_all),
                               dimnames = list(NULL, colnames(pred)))))
  }
}

# The paper's interval: the spread of a score across the samples, placed
# around the observed score. Correlations are moved on Fisher's z scale.
# Copied from analysis/participant_bootstrap.R of the benchmark.
to_scale   <- function(x, fisher) if (fisher) atanh(pmin(pmax(x, -0.9999), 0.9999)) else x
from_scale <- function(x, fisher) if (fisher) tanh(x) else x
recentre <- function(observed, draws, fisher = FALSE) {
  z <- to_scale(draws, fisher)
  from_scale(to_scale(observed, fisher) + z - mean(z, na.rm = TRUE), fisher)
}
# `observed`: named vector over prediction sets, `draws`: samples x prediction sets
place <- function(observed, draws, metric) {
  out <- sapply(seq_len(ncol(draws)), \(j) recentre(observed[j], draws[, j], metric %in% correlation_metrics))
  matrix(out, nrow = nrow(draws), dimnames = list(NULL, names(observed)))
}
interval <- function(x) {
  if (all(is.na(x))) return(c(lo = NA_real_, hi = NA_real_))
  set_names(quantile(x, c(0.025, 0.975), na.rm = TRUE, names = FALSE), c("lo", "hi"))
}

# ---------------------------------------------------------------------------
# Step 4: comparisons
# ---------------------------------------------------------------------------

# One comparison in every row of `scores` (rows: one observed result, or
# draws. Columns: prediction sets). Differences for correlations, ratios for
# the error. Within a model first, then the mean over the models, for ratios
# on the log scale (the geometric mean). NULL if a prediction set is missing.
contrast <- function(scores, a, b, in_models, ratio) {
  a_ids <- side_ids(a, in_models)
  b_ids <- side_ids(b, in_models)
  if (length(in_models) == 0 || !all(c(a_ids, b_ids) %in% colnames(scores))) return(NULL)
  f   <- if (ratio) log else identity
  inv <- if (ratio) exp else identity
  d <- f(scores[, a_ids, drop = FALSE]) - f(scores[, b_ids, drop = FALSE])
  model_of <- rep(seq_along(in_models), each = nrow(a_ids))
  by_model <- matrix(sapply(seq_along(in_models), \(i) rowMeans(d[, model_of == i, drop = FALSE])),
                     nrow = nrow(scores), dimnames = list(NULL, in_models))
  list(overall = inv(rowMeans(by_model)), by_model = inv(by_model))
}

# ---------------------------------------------------------------------------
# Step 6: redraws of the simulation
# ---------------------------------------------------------------------------

# Forecast job: the `k` answers behind every prediction drawn anew with
# replacement, n times. The 13 effects of one call stay together. Returns a
# matrix redraws x 208.
redraw_forecast <- function(a, g, k = n_answers_main, n = n_redraws) {
  out <- matrix(NA_real_, n, 208)
  for (rows in g$rows_of_intervention) {
    use <- answer_columns(a, rows, k)
    idx <- matrix(use[sample.int(length(use), n * length(use), replace = TRUE)], nrow = n)
    for (r in rows) out[, r] <- matrixStats::rowMedians(matrix(a[r, idx], nrow = n))
  }
  out
}

# How often each person of a condition is drawn in every redraw (redraws x
# persons). One draw of these counts is applied to all persona jobs.
redraw_person_counts <- function(arrays_one_job, n = n_redraws) {
  map(arrays_one_job, \(y) t(rmultinom(n, nrow(y), rep(1, nrow(y)))))
}
# Persona job under the redrawn persons. Returns a matrix redraws x 208.
redraw_persona <- function(arrays, counts, g) {
  means <- map2(arrays, counts, \(y, w) {
    seen <- !is.na(y)
    y[!seen] <- 0
    (w %*% y) / (w %*% seen)
  })
  effects <- map(g$interventions, \(cond) means[[cond]] - means[["control"]])   # each redraws x 13
  # to grid order: interventions within outcomes
  arr <- aperm(simplify2array(effects), c(1, 3, 2))                             # redraws x 16 x 13
  matrix(arr, nrow = nrow(arr))
}

# ---------------------------------------------------------------------------
# Step 7: aggregation curves (Q5)
# ---------------------------------------------------------------------------

# Prediction sets of a forecast job from `k` answers: n random draws of k from
# the valid answers of every intervention, without replacement. Returns a
# matrix 208 x n.
subset_forecast_predictions <- function(a, g, k, n = n_draws_curve) {
  out <- matrix(NA_real_, 208, n)
  for (rows in g$rows_of_intervention) {
    valid <- valid_answers(a, rows)
    idx <- matrix(replicate(n, valid[sample.int(length(valid), min(k, length(valid)))]), nrow = n, byrow = TRUE)
    for (r in rows) out[r, ] <- matrixStats::rowMedians(matrix(a[r, idx], nrow = n))
  }
  out
}

# n random draws of `size` persons per condition, without replacement, as
# counts (draws x persons) for redraw_persona(). One draw of these counts is
# applied to all persona jobs.
subset_person_counts <- function(arrays_one_job, size, n = n_draws_curve) {
  map(arrays_one_job, \(y) {
    if (size >= nrow(y)) return(matrix(1, 1, nrow(y)))
    t(replicate(n, tabulate(sample.int(nrow(y), size), nrow(y))))
  })
}

# The mean score over many prediction sets (columns of `pred`), in every human
# sample. Gives the row means of make_scorer() without the full matrices: a
# correlation is the product of two vectors of unit length, so its mean over
# prediction sets is the product with their mean.
make_mean_scorer <- function(samples, g) {
  unit <- function(m) {
    m <- sweep(m, 2, colMeans(m))
    sweep(m, 2, sqrt(colSums(m^2)), "/")
  }
  s <- t(samples)
  centre <- list(pearson_r = diag(208), r_outcomes = g$centre_intervention, r_interventions = g$centre_outcome)
  z <- map(centre, \(m) unit(m %*% s))
  s_sq <- colMeans(s^2)
  function(pred) {
    pred <- as.matrix(pred)
    out <- map(set_names(correlation_metrics), \(m) as.vector(crossprod(z[[m]], rowMeans(unit(centre[[m]] %*% pred)))))
    out$rmse <- rowMeans(sqrt(pmax(outer(s_sq, colMeans(pred^2), "+") - 2 * crossprod(s, pred) / 208, 0)))
    out
  }
}
