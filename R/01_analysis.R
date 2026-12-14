## The analysis of the prototype experiments (preregistration, section 5).
##
##   Rscript R/01_analysis.R [run_dir] [human_inputs] [out_dir]
##
## Defaults: data/run, data/human/human_inputs.rds, results.
## Run from the root of the repository. Single core, a few minutes.
##
## run_dir       the folder of a run with `for_analysis/` (README of the run)
## human_inputs  the file written by R/00_export_human_inputs.R
## out_dir       tables and the figure of the results
##
## Steps: (1) check that the run is complete, (2) prediction sets, (3) scores,
## (4) comparisons Q1 to Q5, (5) main intervals from the redrawn human
## participants, (6) second interval from the redrawn simulation, (7) persona
## scores with the noise of the persons removed, interventions resampled, one
## outcome left out, aggregation curves, (8) tables and figures.
##
## A run that is not the complete registered design is analysed only against
## human effects marked as not real (shuffled in tests/02_smoke_test.R,
## simulated in R/02_illustration.R), so that no test run is scored against
## the real human results.

source("R/functions.R")
options(width = 200, dplyr.summarise.inform = FALSE)

args <- commandArgs(trailingOnly = TRUE)
run_dir    <- if (length(args) >= 1) args[1] else "data/run"
human_file <- if (length(args) >= 2) args[2] else "data/human/human_inputs.rds"
out_dir    <- if (length(args) >= 3) args[3] else "results"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

human    <- readRDS(human_file)
shuffled <- isTRUE(human$shuffled) || isTRUE(human$illustration)
g        <- make_grid(human)
run      <- read_run(run_dir)
not_real <- "*** HUMAN EFFECTS SHUFFLED OR SIMULATED: a test of the code, the scores mean nothing ***\n"
if (shuffled) cat(not_real, "\n")

# ---------------------------------------------------------------------------
# 1. Is the run complete?
# ---------------------------------------------------------------------------

persons_per_condition <- if (shuffled) max(count(run$persona_answers, job, condition)$n) else n_persons
answers_per_forecast  <- if (shuffled) max(run$forecast_answers$draw) + 1 else n_answers_stored
check <- check_run(run, persons = persons_per_condition, answers = answers_per_forecast)
cat("1. Run:", nrow(check$jobs), "jobs,", sum(check$jobs$failed_recomputed), "failed,",
    answers_per_forecast, "answers per forecast,", persons_per_condition, "persons per condition\n")
if (length(check$problems)) cat(paste0("   PROBLEM: ", check$problems, "\n"), sep = "")
if (!shuffled && length(check$problems))
  stop("The run is not the complete registered design. Nothing is scored.", call. = FALSE)
failed_jobs <- check$jobs$job[check$jobs$failed_recomputed]
write_csv(check$jobs, file.path(out_dir, "run_check_jobs.csv"))
write_csv(check$by_setting, file.path(out_dir, "run_check_settings.csv"))

# Answers with reasoning in the model's tags or with text around the JSON,
# which measure visible reasoning where reasoning is off (section 6 of the
# preregistration)
has_text_columns <- all(map_lgl(run[c("forecast_answers", "persona_answers")], \(d) all(reasoning_columns %in% names(d))))
if (has_text_columns) {
  text_around <- text_around_answer(run)
  write_csv(text_around, file.path(out_dir, "run_check_text_around_answer.csv"))
}

# ---------------------------------------------------------------------------
# 2. Prediction sets
# ---------------------------------------------------------------------------

answers <- forecast_arrays(run$forecast_answers, g)
persons <- persona_arrays(persona_outcomes(run$persona_answers, g), g)
split_id <- function(job) str_split_fixed(job, fixed("|"), 2)
as_sets <- function(list_of_vectors, version) {
  m <- do.call(cbind, list_of_vectors)
  colnames(m) <- set_id(split_id(names(list_of_vectors))[, 1], split_id(names(list_of_vectors))[, 2], version)
  m
}
predictions <- cbind(
  as_sets(map(answers, forecast_prediction, g = g, k = n_answers_main), "main"),
  as_sets(map(persons, persona_prediction, g = g), "main"),
  as_sets(map(answers, forecast_prediction, g = g, k = n_answers_stored), "all_answers"))

# A failed job can lack a prediction (no valid answer for an intervention, or
# no person in a condition). Its sets are taken out here. Its model is left
# out of every comparison that uses the setting (section 6).
set_job <- function(set) str_remove(set, "\\|[^|]*$")
incomplete <- unique(set_job(colnames(predictions)[colSums(is.na(predictions)) > 0]))
if (!all(incomplete %in% failed_jobs))
  stop("A job that did not fail lacks predictions: ", paste(setdiff(incomplete, failed_jobs), collapse = ", "), call. = FALSE)
if (length(incomplete)) {
  cat("   Failed jobs without a full prediction set, taken out:", paste(incomplete, collapse = ", "), "\n")
  answers     <- answers[setdiff(names(answers), incomplete)]
  persons     <- persons[setdiff(names(persons), incomplete)]
  predictions <- predictions[, !set_job(colnames(predictions)) %in% incomplete, drop = FALSE]
}

# The prediction sets computed here from the single answers must be those of
# the pipeline's own file, also where an answer is missing: both use the
# first 12 valid answers in seed order.
pipeline <- run$predictions |>
  mutate(set = set_id(setting, model, prediction),
         row = match(paste(outcome, condition, sep = "|"), g$key),
         pp = ate * 100 / g$scale_range[outcome]) |>
  filter(!job %in% incomplete)
stopifnot(setequal(unique(pipeline$set), colnames(predictions)))
agreement <- pipeline |>
  mutate(own = predictions[cbind(row, match(set, colnames(predictions)))]) |>
  summarise(max_difference = max(abs(own - pp)), .by = c(job, prediction)) |>
  left_join(check$jobs |> select(job, invalid_after_retries), by = "job")
differing <- agreement |> filter(max_difference > 1e-6)
cat("2. Prediction sets:", ncol(predictions), "(main and all answers). Largest difference to the pipeline's file:",
    signif(max(agreement$max_difference), 3), "percentage points\n")
if (nrow(differing)) { cat("   Sets that differ from the pipeline's file:\n"); print(as.data.frame(differing)) }
if (!shuffled && nrow(differing))
  stop("A prediction set differs from the pipeline's file. Nothing is scored.", call. = FALSE)
write_csv(agreement, file.path(out_dir, "run_check_predictions.csv"))

# The answers behind the main predictions must be those the pipeline marks
# with `in_main`.
answers_used <- main_answers_check(run$forecast_answers, answers, g)
write_csv(answers_used, file.path(out_dir, "run_check_answers_used.csv"))
cat("   Interventions whose 12 answers are not those marked `in_main`:", sum(!answers_used$same_as_in_main), "of", nrow(answers_used), "\n")
if (!shuffled && !all(answers_used$same_as_in_main))
  stop("The answers behind a main prediction are not those marked `in_main`. Nothing is scored.", call. = FALSE)

# ---------------------------------------------------------------------------
# 3. and 5. Scores, and their spread over the redrawn human participants
# ---------------------------------------------------------------------------

score_observed <- make_scorer(matrix(human$observed, nrow = 1), g)
score_samples  <- make_scorer(human$simulated, g)

observed <- map(score_observed(predictions), \(m) m[1, ])
human_draws_raw <- score_samples(predictions)

# every draw placed around the observed score, as in the paper, so that a
# mean or a difference of draws carries its interval
human_draws <- imap(human_draws_raw, \(m, metric) place(observed[[metric]], m, metric))
cat("3. Scores of", length(observed$pearson_r), "prediction sets in", nrow(human$simulated), "simulated human samples\n")

# ---------------------------------------------------------------------------
# 6. Redraws of the simulation, human effects fixed
# ---------------------------------------------------------------------------

set.seed(analysis_seed + 2)
person_counts <- redraw_person_counts(persons[[1]])
redrawn <- c(
  set_names(map(answers, redraw_forecast, g = g, k = n_answers_main), set_id(split_id(names(answers))[, 1], split_id(names(answers))[, 2], "main")),
  set_names(map(persons, redraw_persona, counts = person_counts, g = g), set_id(split_id(names(persons))[, 1], split_id(names(persons))[, 2], "main")),
  set_names(map(answers, redraw_forecast, g = g, k = n_answers_stored), set_id(split_id(names(answers))[, 1], split_id(names(answers))[, 2], "all_answers")))
simulation_draws <- map(set_names(metrics), \(metric) {
  raw <- sapply(redrawn, \(x) score_observed(t(x))[[metric]][1, ])
  placed <- place(observed[[metric]][colnames(raw)], raw, metric)
  placed
})
cat("6. Simulation redrawn", n_redraws, "times\n")

# ---------------------------------------------------------------------------
# 7a. Persona scores with the noise of the persons removed (Appendix C)
# ---------------------------------------------------------------------------

persona_sets <- set_id(split_id(names(persons))[, 1], split_id(names(persons))[, 2], "main")
noise_removed <- map_dfr(persona_sets, \(set) {
  noise <- mean(apply(redrawn[[set]], 2, var))          # mean noise variance of the 208 predicted effects
  share <- noise / var(predictions[, set])
  tibble(set = set, noise_variance = noise, noise_share = share,
         r_factor = if (share > 0.5) NA_real_ else 1 / sqrt(1 - share))
})
remove_noise <- function(x, set, metric) {
  nr <- noise_removed[noise_removed$set == set, ]
  if (metric == "pearson_r") return(x * nr$r_factor)
  if (metric == "rmse") return(suppressWarnings(sqrt(x^2 - nr$noise_variance)))
  x * NA_real_
}
noise_ids <- str_replace(persona_sets, "main$", "noise_removed")
for (m in metrics) {
  add <- function(x, f) cbind(x, matrix(sapply(persona_sets, \(set) f(x[, set], set, m)), nrow = nrow(x), dimnames = list(NULL, noise_ids)))
  observed[[m]]         <- add(matrix(observed[[m]], nrow = 1, dimnames = list(NULL, names(observed[[m]]))), remove_noise)[1, ]
  human_draws[[m]]      <- add(human_draws[[m]], remove_noise)
  simulation_draws[[m]] <- add(simulation_draws[[m]], \(x, set, m) x * NA_real_)
}

# ---------------------------------------------------------------------------
# 7b. Interventions resampled, one outcome left out (human effects fixed)
# ---------------------------------------------------------------------------

scores_on_rows <- function(rows) list(
  pearson_r = cor(human$observed[rows], predictions[rows, ])[1, ],
  rmse      = sqrt(colMeans((predictions[rows, ] - human$observed[rows])^2)))
set.seed(analysis_seed + 3)
resampled <- map(seq_len(n_redraws), \(i) scores_on_rows(unlist(g$rows_of_intervention[sample.int(16, replace = TRUE)]))) |>
  transpose() |> map(\(x) do.call(rbind, x))
left_out <- map(g$outcomes, \(o) scores_on_rows(unlist(g$rows_of_outcome[g$outcomes != o]))) |>
  transpose() |> map(\(x) do.call(rbind, x))

# ---------------------------------------------------------------------------
# 7c. Aggregation curves (Q5): scores by the number of answers and of persons
# ---------------------------------------------------------------------------

# The score at one size is the mean score over random draws of that many
# answers or persons. Its interval is the paper's, as for every other score.
mean_observed <- make_mean_scorer(matrix(human$observed, nrow = 1), g)
mean_samples  <- make_mean_scorer(human$simulated, g)
curve_point <- function(pred) {
  value <- map_dbl(mean_observed(pred), 1)
  imap(mean_samples(pred), \(x, m) list(value = value[[m]], draws = recentre(value[[m]], x, m %in% correlation_metrics)))
}
set.seed(analysis_seed + 4)
answer_sizes <- unique(pmin(curve_answers, answers_per_forecast))
forecast_curve <- map(set_names(answer_sizes), \(k)
  map(answers, \(a) curve_point(subset_forecast_predictions(a, g, k, if (k >= answers_per_forecast) 1 else n_draws_curve))))
person_sizes <- unique(pmin(curve_persons, persons_per_condition))
persona_curve <- map(set_names(person_sizes), \(size) {
  counts <- subset_person_counts(persons[[1]], size)
  map(persons, \(arrays) curve_point(t(redraw_persona(arrays, counts, g))))
})
curve_long <- function(curve) imap_dfr(curve, \(jobs, size) imap_dfr(jobs, \(point, job) imap_dfr(point, \(x, m)
  tibble(job = job, size = as.numeric(size), metric = m, value = x$value, draws = list(x$draws)))))
curve_points <- bind_rows(
  curve_long(forecast_curve), curve_long(persona_curve),
  # the end of the persona curve: the score with the noise of the persons removed
  map_dfr(c("pearson_r", "rmse"), \(m) tibble(job = names(persons), size = Inf, metric = m,
                                              value = unname(observed[[m]][noise_ids]),
                                              draws = map(noise_ids, \(id) human_draws[[m]][, id])))) |>
  mutate(setting = split_id(job)[, 1], model = split_id(job)[, 2], failed = job %in% failed_jobs) |>
  left_join(design, by = "setting")
curve_table <- bind_rows(
  curve_points,
  curve_points |> filter(!failed) |>
    summarise(model = "Mean of the models", value = mean(value), draws = list(rowMeans(do.call(cbind, draws))),
              .by = c(setting, approach, effect_info, reasoning, size, metric))) |>
  mutate(lo = map_dbl(draws, \(x) interval(x)[["lo"]]), hi = map_dbl(draws, \(x) interval(x)[["hi"]])) |>
  select(approach, setting, effect_info, reasoning, model, size, metric, value, lo, hi)
cat("7. Aggregation curves at", length(answer_sizes), "numbers of answers and", length(person_sizes), "numbers of persons\n")

# ---------------------------------------------------------------------------
# 4. The comparisons, with their intervals
# ---------------------------------------------------------------------------

as_row <- function(v) matrix(v, nrow = 1, dimnames = list(NULL, names(v)))
results <- pmap(comparisons, \(question, comparison, a, b, label) {
  in_models <- models_in(question, a, b, failed_jobs)
  map(metrics, \(metric) {
    ratio <- metric == "rmse"
    est <- contrast(as_row(observed[[metric]]), a, b, in_models, ratio)
    if (is.null(est) || is.na(est$overall)) return(NULL)
    hum <- contrast(human_draws[[metric]], a, b, in_models, ratio)
    sim <- contrast(simulation_draws[[metric]], a, b, in_models, ratio)
    res <- if (metric %in% names(resampled)) contrast(resampled[[metric]], a, b, in_models, ratio)
    loo <- if (metric %in% names(left_out)) contrast(left_out[[metric]], a, b, in_models, ratio)
    null <- if (ratio) 1 else 0
    overall <- tibble(
      question, comparison, label, metric, kind = if (ratio) "ratio" else "difference",
      estimate = est$overall,
      lo = interval(hum$overall)[["lo"]], hi = interval(hum$overall)[["hi"]],
      excludes_null = lo > null | hi < null,
      benchmark_gap_inside = if (question == "Q1" && metric == "pearson_r") lo <= benchmark_gap_r & benchmark_gap_r <= hi else NA,
      simulation_lo = interval(sim$overall)[["lo"]], simulation_hi = interval(sim$overall)[["hi"]],
      interventions_lo = if (is.null(res)) NA_real_ else interval(res$overall)[["lo"]],
      interventions_hi = if (is.null(res)) NA_real_ else interval(res$overall)[["hi"]],
      outcome_out_min = if (is.null(loo)) NA_real_ else min(loo$overall),
      outcome_out_max = if (is.null(loo)) NA_real_ else max(loo$overall),
      n_models = length(in_models),
      models_same_sign = sum(sign(est$by_model[1, ] - null) == sign(est$overall - null)),
      models_left_out = paste(setdiff(models, in_models), collapse = ", "))
    by_model <- tibble(
      question, comparison, metric, model = in_models, estimate = est$by_model[1, ],
      lo = apply(hum$by_model, 2, \(x) interval(x)[["lo"]]), hi = apply(hum$by_model, 2, \(x) interval(x)[["hi"]]),
      simulation_lo = apply(sim$by_model, 2, \(x) interval(x)[["lo"]]),
      simulation_hi = apply(sim$by_model, 2, \(x) interval(x)[["hi"]]))
    by_outcome <- if (!is.null(loo)) tibble(question, comparison, metric, outcome_left_out = g$outcomes, estimate = loo$overall)
    list(overall = overall, by_model = by_model, by_outcome = by_outcome)
  })
}) |> list_flatten() |> compact()
comparison_table <- map_dfr(results, "overall")
by_model_table   <- map_dfr(results, "by_model")
by_outcome_table <- map_dfr(results, "by_outcome")

# ---------------------------------------------------------------------------
# 8. Tables and figure
# ---------------------------------------------------------------------------

set_parts <- function(set) {
  p <- str_split_fixed(set, fixed("|"), 3)
  tibble(set = set, setting = p[, 1], model = p[, 2], version = p[, 3]) |> left_join(design, by = "setting")
}
score_table <- map_dfr(metrics, \(m) {
  tibble(set = names(observed[[m]]), metric = m, value = unname(observed[[m]]),
         lo = apply(human_draws[[m]], 2, \(x) interval(x)[["lo"]]),
         hi = apply(human_draws[[m]], 2, \(x) interval(x)[["hi"]]),
         simulation_lo = apply(simulation_draws[[m]], 2, \(x) interval(x)[["lo"]]),
         simulation_hi = apply(simulation_draws[[m]], 2, \(x) interval(x)[["hi"]]))
}) |>
  filter(!is.na(value)) |>
  (\(d) left_join(set_parts(unique(d$set)), d, by = "set"))() |>
  mutate(failed = job_id(setting, model) %in% failed_jobs) |>
  left_join(noise_removed |> transmute(set = str_replace(set, "main$", "noise_removed"), noise_share), by = "set")

# mean score of a setting over the models, failed jobs left out
setting_table <- score_table |>
  filter(!failed) |>
  summarise(sets = list(set), models = n(), value = mean(value), .by = c(setting, approach, effect_info, reasoning, version, metric)) |>
  mutate(ci = map2(sets, metric, \(s, m) interval(rowMeans(human_draws[[m]][, s, drop = FALSE]))),
         lo = map_dbl(ci, "lo"), hi = map_dbl(ci, "hi"),
         sim = map2(sets, metric, \(s, m) interval(rowMeans(simulation_draws[[m]][, s, drop = FALSE]))),
         simulation_lo = map_dbl(sim, "lo"), simulation_hi = map_dbl(sim, "hi")) |>
  select(-sets, -ci, -sim)

write_csv(score_table, file.path(out_dir, "scores.csv"))
write_csv(setting_table, file.path(out_dir, "scores_by_setting.csv"))
write_csv(comparison_table, file.path(out_dir, "comparisons.csv"))
write_csv(by_model_table, file.path(out_dir, "comparisons_by_model.csv"))
write_csv(by_outcome_table, file.path(out_dir, "comparisons_one_outcome_left_out.csv"))
write_csv(noise_removed, file.path(out_dir, "persona_noise.csv"))
write_csv(curve_table, file.path(out_dir, "aggregation_curves.csv"))

# Q5: aggregation curves, mean of the models
curve_plot <- curve_table |>
  filter(model == "Mean of the models", metric %in% c("pearson_r", "rmse"), !is.na(value)) |>
  mutate(measure = c(pearson_r = "Correlation", rmse = "Error (RMSE)")[metric],
         panel = if_else(approach == "forecast", "Forecast prototype: answers behind one prediction",
                         "Persona prototype: persons per condition"),
         effect_info = factor(effect_info, c("none", "general", "outcome_specific"), c("none", "general", "outcome-specific")))
main_size <- tibble(panel = unique(curve_plot$panel[order(curve_plot$approach)]), size = c(n_answers_main, persons_per_condition))
curve_figure <- ggplot(filter(curve_plot, is.finite(size)), aes(size, value, colour = effect_info, fill = effect_info, linetype = reasoning)) +
  geom_vline(data = main_size, aes(xintercept = size), colour = "grey60", linetype = 3) +
  geom_hline(data = filter(curve_plot, !is.finite(size)), aes(yintercept = value, colour = effect_info), linewidth = 0.3) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.12, colour = NA) +
  geom_line() + geom_point(size = 1) +
  facet_grid(measure ~ panel, scales = "free") +
  scale_x_log10() +
  scale_colour_manual(values = c(none = "#0072b2", general = "#e69f00", `outcome-specific` = "#009e73"), aesthetics = c("colour", "fill")) +
  scale_linetype_manual(values = c(off = 1, on = 2)) +
  labs(x = NULL, y = NULL, colour = "Effect information", fill = "Effect information", linetype = "Reasoning") +
  theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank(), legend.position = "bottom")
ggsave(file.path(out_dir, "figure_aggregation_curves.png"), curve_figure, width = 8.5, height = 6, dpi = 200, bg = "white")
saveRDS(list(shuffled = shuffled, run_dir = run_dir, date = Sys.time(), seed = analysis_seed,
             predictions = predictions, observed = observed, failed_jobs = failed_jobs,
             session = sessionInfo()),
        file.path(out_dir, "analysis.rds"))

# Q3: the results of Q1 and Q2 for each model, on both measures
measure_labels <- c(pearson_r = "Correlation (difference)", rmse = "Error (ratio)")
q3 <- by_model_table |>
  filter(question %in% c("Q1", "Q2"), metric %in% names(measure_labels)) |>
  bind_rows(comparison_table |> filter(question %in% c("Q1", "Q2"), metric %in% names(measure_labels)) |>
              transmute(question, comparison, metric, model = "Mean of the models", estimate, lo, hi)) |>
  left_join(comparisons |> select(comparison, label), by = "comparison") |>
  mutate(model = factor(model, rev(c(models, "Mean of the models"))),
         label = factor(str_wrap(label, 34), str_wrap(comparisons$label, 34)),
         measure = measure_labels[metric])
figure <- ggplot(q3, aes(estimate, model, colour = model == "Mean of the models")) +
  geom_vline(data = tibble(measure = unname(measure_labels), null = c(0, 1)), aes(xintercept = null), linetype = 2) +
  geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.3) +
  facet_grid(label ~ measure, scales = "free_x") +
  scale_colour_manual(values = c(`FALSE` = "grey35", `TRUE` = "#d55e00"), guide = "none") +
  labs(x = NULL, y = NULL,
       caption = "Points: observed result. Lines: 95% interval from the redrawn human participants.") +
  theme_minimal(base_size = 10) +
  theme(strip.text.y = element_text(angle = 0, hjust = 0), panel.grid.minor = element_blank())
ggsave(file.path(out_dir, "figure_q3_by_model.png"), figure, width = 9, height = 8, dpi = 200, bg = "white")

cat("\nRetries and invalid answers per setting\n")
print(as.data.frame(check$by_setting))
if (has_text_columns) {
  cat("\nShares of answers with reasoning in the model's tags, with text before and with text after the JSON, per setting and model\n")
  text_around |> pivot_longer(starts_with("share_"), names_to = "measure", names_prefix = "share_", values_to = "share") |>
    select(measure, setting, model, share) |>
    pivot_wider(names_from = model, values_from = share) |>
    mutate(across(where(is.double), \(x) round(x, 4))) |> as.data.frame() |> print()
}
cat("\nComparisons (difference for correlations, ratio for the error, 95% interval from the human participants)\n")
comparison_table |>
  select(question, comparison, metric, estimate, lo, hi, simulation_lo, simulation_hi, n_models, models_same_sign) |>
  mutate(across(where(is.double), \(x) round(x, 3))) |> as.data.frame() |> print()
if (shuffled) cat("\n", not_real, sep = "")
cat("\nWritten to", out_dir, "\n")
