## A simulated data set that illustrates the analysis in the preregistration.
##
##   Rscript R/02_illustration.R
##
## Nothing here comes from the megastudy or from a language model. The human
## effects, the forecast answers and the simulated persons are random numbers
## with arbitrary settings, in the format of a registered run (45 jobs, 120
## answers per forecast, 1,000 persons per condition). The script writes the
## run and the human side to data/illustration/, runs R/01_analysis.R on them
## and copies the figures to figures/. The figures show the form of the
## results and say nothing about what the results will be.

source("R/functions.R")
set.seed(20261215)
dir <- "data/illustration"
dir.create(file.path(dir, "run/long_files"), recursive = TRUE, showWarnings = FALSE)

outcomes <- c("trust_multidimensional", "trust_post", "distrust_post", "funding_perceptions", "policy_role_mean",
              "inst_trust_mean", "belief_post", "concern_mean", "policy_general", "policy_specific_mean",
              "behavior_mean", "donation_ams", "newsletter_signup")
interventions <- c("Consensus", "Corporate reliance", "Extreme weather predictions", "Former skeptics", "Funding",
                   "High public trust", "Interview Prof. Maraun", "Interview Prof. Sebille", "Measurement & modeling (1)",
                   "Measurement & modeling (2)", "Model accuracy", "Oil industry misinformation", "Peer-review",
                   "Portrait Prof. Cherry", "Scientist community helpers", "Social justice")
scale_range <- set_names(c(rep(100, 11), 10, 1), outcomes)
grid <- expand_grid(outcome = outcomes, condition = interventions)

# --- the human side: true effects, one observed sample, 2,000 further samples
outcome_level <- set_names(seq(1.6, -0.2, length.out = 13), outcomes)
truth <- outcome_level[grid$outcome] + rep(rnorm(16, 0, 0.3), times = 13) + rnorm(208, 0, 0.3)
human <- list(grid = grid, observed = unname(truth + rnorm(208, 0, 0.9)),
              simulated = matrix(truth, 2000, 208, byrow = TRUE) + rnorm(2000 * 208, 0, 0.9),
              scale_range = scale_range, illustration = TRUE)
saveRDS(human, file.path(dir, "human_simulated.rds"))

# --- the run ----------------------------------------------------------------
# What a setting predicts on average: the true effects times `size`, mixed
# with unrelated numbers by `signal`. Single answers and persons add noise.
jobs <- expand_grid(design, model = models) |>
  mutate(model_size = if_else(model %in% models[1:3], "large", "small"), run = 1L,
         call_structure = if_else(approach == "forecast", "one_intervention", "persona"),
         signal = 0.35 + 0.15 * (effect_info == "outcome_specific") + 0.1 * (approach == "forecast") + runif(n(), -0.1, 0.1),
         size = case_when(approach == "persona" ~ 3, effect_info == "none" ~ 2.2, TRUE ~ 1.1) * runif(n(), 0.8, 1.2))
expected <- pmap(jobs |> select(signal, size), \(signal, size)
                 size * (signal * truth + sqrt(1 - signal^2) * rnorm(208, 0, sd(truth)))) |>
  set_names(job_id(jobs$setting, jobs$model))
factors <- c("setting", "approach", "call_structure", "effect_info", "reasoning", "model", "model_size", "run")

forecast_answers <- jobs |> filter(approach == "forecast") |> select(all_of(factors)) |>
  mutate(answers = map2(setting, model, \(s, m) {
    grid |> mutate(mean = expected[[job_id(s, m)]]) |>
      expand_grid(draw = 0:(n_answers_stored - 1)) |>
      mutate(in_main = draw < n_answers_main, attempt = 0L, chars_before_json = 0L, chars_after_json = 0L, reasoning_chars = 0L,
             # one call gives the 13 effects of an intervention and shares part of its noise
             answer = round((mean + rnorm(n(), 0, 2) + rnorm(16 * n_answers_stored, 0, 1.5)[as.integer(interaction(condition, draw))]) *
                              scale_range[outcome] / 100, 3)) |>
      select(condition, outcome, draw, in_main, attempt, chars_before_json, chars_after_json, reasoning_chars, answer)
  })) |> unnest(answers)

# Persons answer 44 items. Every outcome has a level per person, its items
# scatter around it, and an intervention shifts all items of an outcome.
items <- list(trust_multidimensional = c(outer(1:3, c("competence", "integrity", "benevolence", "openness"), \(i, f) paste0("trust_", f, "_", i))),
              trust_post = "trust_post", distrust_post = "distrust_post", funding_perceptions = "funding_perceptions",
              policy_role_mean = paste0("policy_role_", 1:4),
              inst_trust_mean = paste0("inst_trust_", c("epa", "nasa", "noaa", "universities", "federal_gov")),
              belief_post = "belief_post", concern_mean = paste0("concern_", 1:3), policy_general = "policy_general",
              policy_specific_mean = paste0("policy_specific_", 1:7),
              behavior_mean = paste0("behavior_", c("meat", "transport", "solar", "fly", "talk", "donate")),
              donation_ams = "donation_ams", newsletter_signup = "newsletter_signup")
people <- expand_grid(condition = c("control", interventions), persona_id = sprintf("p%04d", 0:(n_persons - 1))) |>
  mutate(gss_id = sample.int(2786, n(), replace = TRUE), age = sample(18:89, n(), replace = TRUE), state = "State",
         gender = "Female", age_band = "30-44", race = "White / Caucasian", education = "Bachelor's degree",
         income = "$56,000 to $99,999", party = "Independent")
level <- matrix(rnorm(nrow(people) * 13, 55, 20), ncol = 13, dimnames = list(NULL, outcomes))   # the same persons in every job
persona_answers <- jobs |> filter(approach == "persona") |> select(all_of(factors)) |>
  mutate(answers = map2(setting, model, \(s, m) {
    effect <- rbind(0, matrix(expected[[job_id(s, m)]], 16, 13))        # conditions x outcomes, control first
    shifted <- level + effect[match(people$condition, c("control", interventions)), ]
    answer <- imap(items, \(names, outcome) {
      x <- sapply(names, \(i) shifted[, outcome] + rnorm(nrow(people), 0, 8))
      if (outcome == "funding_perceptions") x <- 100 - x                 # the raw item, reversed in the analysis
      if (outcome == "donation_ams") return(matrix(pmin(pmax(round(x / 10), 0), 10), ncol = 1, dimnames = list(NULL, names)))
      if (outcome == "newsletter_signup") return(matrix(as.numeric(runif(nrow(people)) < x / 100), ncol = 1, dimnames = list(NULL, names)))
      matrix(pmin(pmax(round(x), 0), 100), ncol = length(names), dimnames = list(NULL, names))
    })
    bind_cols(people, as_tibble(do.call(cbind, unname(answer))), attempt = 0L, chars_before_json = 0L, chars_after_json = 0L, reasoning_chars = 0L)
  })) |> unnest(answers)

# the pipeline's own predictions, in the outcome's units
g <- make_grid(human)
in_units <- function(pp) pp * scale_range[grid$outcome] / 100
predictions <- bind_rows(
  imap_dfr(forecast_arrays(forecast_answers |> mutate(job = job_id(setting, model)), g), \(a, job) bind_rows(
    grid |> mutate(job = job, prediction = "main", ate = in_units(forecast_prediction(a, g, n_answers_main))),
    grid |> mutate(job = job, prediction = "all_answers", ate = in_units(forecast_prediction(a, g, n_answers_stored))))),
  imap_dfr(persona_arrays(persona_outcomes(persona_answers |> mutate(job = job_id(setting, model)), g), g), \(arrays, job)
    grid |> mutate(job = job, prediction = "main", ate = in_units(persona_prediction(arrays, g))))) |>
  left_join(jobs |> mutate(job = job_id(setting, model)) |> select(job, all_of(factors)), by = "job") |>
  select(all_of(factors), prediction, condition, outcome, ate)

write_csv(jobs |> select(all_of(factors)) |>
            mutate(calls = if_else(approach == "forecast", 16 * n_answers_stored, 17 * n_persons),
                   invalid_first_answer = 0, valid_after_retry = 0, invalid_after_retries = 0, failed = FALSE,
                   prompt_tokens = NA, completion_tokens = NA),
          file.path(dir, "run/long_files/jobs.csv"))
write_csv(predictions, file.path(dir, "run/long_files/predictions.csv.gz"))
write_csv(forecast_answers, file.path(dir, "run/long_files/forecast_answers.csv.gz"))
write_csv(persona_answers, file.path(dir, "run/long_files/persona_answers.csv.gz"))
cat("Simulated run written:", nrow(forecast_answers), "forecast answers,", nrow(persona_answers), "persons\n\n")

# --- the analysis, and the figures for the preregistration -------------------
status <- system2("Rscript", c("R/01_analysis.R", file.path(dir, "run"), file.path(dir, "human_simulated.rds"), file.path(dir, "results")))
stopifnot(status == 0)
file.copy(file.path(dir, "results", c("figure_aggregation_curves.png", "figure_q3_by_model.png")),
          file.path("figures", c("illustration_aggregation_curves.png", "illustration_by_model.png")), overwrite = TRUE)
