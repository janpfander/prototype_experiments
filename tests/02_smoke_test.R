## Test of the analysis code on the smoke test, with the human effects shuffled.
##
##   Rscript tests/02_smoke_test.R
##
## Rule of the test runs: no test run is scored against the real human
## results. The 208 human effects (and the simulated human samples with them)
## are therefore put in a random order with a fixed seed. The scores that this
## test prints mean nothing.
##
## The smoke test has 3 of the 9 settings (FDo0, FDo1, PDo0) and 100 persons
## per condition. Two fake runs with all 9 settings are built from it:
##   fake_run          the missing settings are copies of the existing ones
##                     with the models rotated, so that comparisons are not all zero
##   fake_run_invalid  the same, with invalid answers and two failed jobs
## Everything is written under data/smoke_test/ (not part of the repository).

source("R/functions.R")
smoke <- "data/smoke_test/smoke3_for_jan"
test_dir <- "data/smoke_test/test"
dir.create(test_dir, recursive = TRUE, showWarnings = FALSE)

# --- human effects in a random order ---------------------------------------
human <- readRDS("data/human/human_inputs.rds")
set.seed(1)
order_shuffled <- sample(208)
human$observed  <- unname(human$observed[order_shuffled])
human$denoised  <- human$denoised[order_shuffled]
human$simulated <- human$simulated[, order_shuffled]
human$shuffled  <- TRUE
saveRDS(human, file.path(test_dir, "human_shuffled.rds"))
g <- make_grid(human)

# --- fake runs with all 9 settings ------------------------------------------
run <- read_run(smoke) |> map(\(d) select(d, -job))
rotate <- function(d, from, to, by) {
  target <- design[design$setting == to, ]
  d |> filter(setting == from) |>
    mutate(setting = to, effect_info = target$effect_info, reasoning = target$reasoning,
           model = models[(match(model, models) + by - 1) %% length(models) + 1],
           model_size = if_else(model %in% models[1:3], "large", "small"))
}
copies <- tribble(~from, ~to, ~by,
                  "FDo0", "FDn0", 1, "FDo0", "FDg0", 2, "FDo1", "FDn1", 1, "FDo1", "FDg1", 2,
                  "PDo0", "PDn0", 1, "PDo0", "PDg0", 2)
fake <- map(run, \(d) bind_rows(d, pmap(copies, \(from, to, by) rotate(d, from, to, by))))
# The smoke test predates the three columns on visible reasoning. Here one
# job gets text before the JSON in answers 0 to 9 of every intervention (10 of
# 100), text after it in answers 0 to 4, and one job gets reasoning in tags in
# answers 0 to 19.
fake$forecast_answers <- fake$forecast_answers |>
  mutate(chars_before_json = if_else(setting == "FDo0" & model == "minimax-m3" & draw < 10, 250L, 0L),
         chars_after_json = if_else(setting == "FDo0" & model == "minimax-m3" & draw < 5, 40L, 0L),
         reasoning_chars = if_else(setting == "FDn0" & model == "inkling" & draw < 20, 900L, 0L))
fake$persona_answers <- fake$persona_answers |> mutate(chars_before_json = 0L, chars_after_json = 0L, reasoning_chars = 0L)
write_run <- function(x, dir) {
  dir.create(file.path(dir, "long_files"), recursive = TRUE, showWarnings = FALSE)
  write_csv(x$jobs, file.path(dir, "long_files/jobs.csv"))
  for (f in c("predictions", "forecast_answers", "persona_answers"))
    write_csv(x[[f]], file.path(dir, "long_files", paste0(f, ".csv.gz")))
}
write_run(fake, file.path(test_dir, "fake_run"))

# Invalid answers:
#  FDo0, inkling     one call lost (answer 3 of one intervention)
#  FDg1, gemma       answers 0 to 5 of every intervention lost: 96 of 1,600 calls, failed
#  FDn1, gemma       no valid answer at all: in jobs.csv only, failed
#  PDo0, inkling     two persons lost
#  PDg0, qwen        7 persons lost in every condition: 119 of 1,700, failed
invalid <- fake
drop_answers <- invalid$forecast_answers |>
  filter((setting == "FDo0" & model == "inkling" & condition == "Funding" & draw == 3) |
           (setting == "FDg1" & model == "gemma4-26b-a4b" & draw <= 5) |
           (setting == "FDn1" & model == "gemma4-26b-a4b"))
invalid$predictions <- invalid$predictions |> filter(!(setting == "FDn1" & model == "gemma4-26b-a4b"))
drop_persons <- invalid$persona_answers |>
  filter((setting == "PDo0" & model == "inkling" & condition == "Consensus" & persona_id %in% c("p0004", "p0050")) |
           (setting == "PDg0" & model == "qwen3.8-27b" & persona_id %in% sprintf("p%04d", 0:6)))
# `in_main` as the pipeline sets it: the first 12 valid answers in seed order
invalid$forecast_answers <- anti_join(invalid$forecast_answers, drop_answers, by = names(drop_answers)) |>
  mutate(in_main = rank(draw) <= 12, .by = c(setting, model, condition, outcome))
invalid$persona_answers  <- anti_join(invalid$persona_answers, drop_persons, by = names(drop_persons))
lost <- bind_rows(drop_answers |> summarise(lost = n() / 13, .by = c(setting, model)),
                  drop_persons |> summarise(lost = n(), .by = c(setting, model)))
invalid$jobs <- invalid$jobs |>
  left_join(lost, by = c("setting", "model")) |>
  mutate(invalid_after_retries = coalesce(lost, 0), invalid_first_answer = invalid_after_retries,
         failed = invalid_after_retries / calls > 0.05) |>
  select(-lost)
write_run(invalid, file.path(test_dir, "fake_run_invalid"))

# --- checks of the building blocks, on the smoke test itself -----------------
cat("Building blocks\n")
real <- read_run(smoke)
# the 13 outcomes built here are those of the Tier 1 bundles (the template's cleaning)
own <- persona_outcomes(real$persona_answers, g)
tier1 <- map_dfr(list.files(file.path(smoke, "tier1"), full.names = TRUE), \(dir) {
  read_csv(list.files(file.path(dir, "predictions"), full.names = TRUE), show_col_types = FALSE) |>
    mutate(job = str_replace(basename(dir), "-", "|"), persona_id = str_remove(profile_id, "^c\\d+-"))
})
both <- inner_join(own, tier1 |> select(job, condition, persona_id, all_of(g$outcomes)),
                   by = c("job", "condition", "persona_id"), suffix = c("", "_tier1"))
stopifnot(nrow(both) == nrow(own), nrow(own) == nrow(tier1))
gap <- max(map_dbl(g$outcomes, \(o) max(abs(both[[o]] - both[[paste0(o, "_tier1")]] * 100 / g$scale_range[[o]]))))
cat("  outcomes of", nrow(own), "persons against the Tier 1 bundles: largest difference", signif(gap, 3), "\n")
stopifnot(gap < 1e-9)

# the scores of one prediction set, computed in the plain way
answers <- forecast_arrays(real$forecast_answers, g)
p <- forecast_prediction(answers[[1]], g)
s <- map_dbl(make_scorer(matrix(human$observed, nrow = 1), g)(p), 1)
centred <- function(x, by) x - ave(x, by)
plain <- c(pearson_r = cor(p, human$observed),
           r_outcomes = cor(centred(p, g$grid$condition), centred(human$observed, g$grid$condition)),
           r_interventions = cor(centred(p, g$grid$outcome), centred(human$observed, g$grid$outcome)),
           rmse = sqrt(mean((p - human$observed)^2)))
stopifnot(max(abs(s - plain[names(s)])) < 1e-12)
cat("  scores of one prediction set against the plain computation: agree\n")

# redrawn persons: the mean of the redrawn effects is the prediction, and their
# variance is the analytic sampling variance of a difference in means
persons <- persona_arrays(own, g)
set.seed(2)
counts <- redraw_person_counts(persons[[1]])
red <- redraw_persona(persons[[1]], counts, g)
pred <- persona_prediction(persons[[1]], g)
v <- map(persons[[1]], \(y) apply(y, 2, var) * (nrow(y) - 1) / nrow(y)^2)
analytic <- as.vector(t(sapply(g$interventions, \(cond) v[[cond]] + v[["control"]])))
stopifnot(max(abs(colMeans(red) - pred)) < 0.5, abs(mean(apply(red, 2, var)) / mean(analytic) - 1) < 0.05)
cat("  redrawn persons: mean noise variance", round(mean(apply(red, 2, var)), 3), ", analytic", round(mean(analytic), 3), "\n")

# redrawn forecast answers stay within the range of the 12 answers
rf <- redraw_forecast(answers[[1]], g)
stopifnot(all(t(rf) >= matrixStats::rowMins(answers[[1]][, 1:12]) - 1e-12),
          all(t(rf) <= matrixStats::rowMaxs(answers[[1]][, 1:12]) + 1e-12))
few <- subset_forecast_predictions(answers[[1]], g, k = 4, n = 50)
stopifnot(dim(few) == c(208, 50), !anyNA(few))
# the mean score over many prediction sets, against the scores one by one
one_by_one <- map(make_scorer(human$simulated[1:20, ], g)(few), rowMeans)
at_once <- make_mean_scorer(human$simulated[1:20, ], g)(few)
stopifnot(max(abs(unlist(one_by_one) - unlist(at_once[names(one_by_one)]))) < 1e-10)
# draws of 30 persons per condition hold 30 persons
sub <- subset_person_counts(persons[[1]], 30, n = 20)
stopifnot(all(map_lgl(sub, \(w) all(rowSums(w) == 30) && all(w %in% 0:1))))
cat("  redrawn forecast answers, draws of answers and of persons, mean scores: agree\n")

# --- the analysis on the fake runs --------------------------------------------
run_analysis <- function(name) {
  out <- file.path(test_dir, paste0("results_", name))
  status <- system2("Rscript", c("R/01_analysis.R", file.path(test_dir, name), file.path(test_dir, "human_shuffled.rds"), out))
  stopifnot(status == 0)
  map(set_names(c("comparisons", "comparisons_by_model", "scores", "run_check_jobs", "run_check_answers_used", "run_check_text_around_answer", "persona_noise", "aggregation_curves")),
      \(f) read_csv(file.path(out, paste0(f, ".csv")), show_col_types = FALSE))
}
cat("\n===== fake_run =====\n")
res <- run_analysis("fake_run")
cmp <- res$comparisons
stopifnot(
  setequal(cmp$comparison, comparisons$comparison),
  # the fake runs have 100 persons per condition and no other problem
  all(cmp$n_models == 5),
  # every interval holds its estimate
  with(cmp, all(lo <= estimate & estimate <= hi)),
  with(filter(cmp, !is.na(simulation_lo)), all(simulation_lo <= estimate & estimate <= simulation_hi)),
  # the mean over the models is the mean (for ratios the geometric mean) of the results by model
  res$comparisons_by_model |>
    summarise(m = if (first(metric) == "rmse") exp(mean(log(estimate))) else mean(estimate), .by = c(comparison, metric)) |>
    inner_join(cmp, by = c("comparison", "metric")) |> with(max(abs(m - estimate))) < 1e-12)
# the curves end at the scores of the prediction sets from all answers and all persons
ends <- res$aggregation_curves |> filter(model != "Mean of the models", is.finite(size)) |>
  filter(size == max(size), .by = approach) |>
  mutate(version = if_else(approach == "forecast", "all_answers", "main")) |>
  inner_join(res$scores |> select(setting, model, version, metric, score = value), by = c("setting", "model", "version", "metric"))
stopifnot(nrow(ends) == 45 * 4, max(abs(ends$value - ends$score)) < 1e-10)
# one comparison from the score table by hand
by_hand <- res$scores |> filter(metric == "pearson_r", version == "main", setting %in% c("FDo0", "PDo0")) |>
  select(setting, model, value) |> pivot_wider(names_from = setting, values_from = value) |>
  summarise(d = mean(FDo0 - PDo0)) |> pull(d)
stopifnot(abs(by_hand - cmp$estimate[cmp$comparison == "q1_outcome" & cmp$metric == "pearson_r"]) < 1e-12)

text_around <- res$run_check_text_around_answer
stopifnot(nrow(text_around) == 45,
          text_around$share_text_before[text_around$job == job_id("FDo0", "minimax-m3")] == 0.1,
          text_around$share_text_after[text_around$job == job_id("FDo0", "minimax-m3")] == 0.05,
          text_around$share_reasoning_tags[text_around$job == job_id("FDn0", "inkling")] == 0.2,
          sum(text_around$share_text_before > 0) == 1, sum(text_around$share_text_after > 0) == 1,
          sum(text_around$share_reasoning_tags > 0) == 1,
          all(res$run_check_answers_used$same_as_in_main), all(res$run_check_answers_used$answers_in_main == 12))

cat("\n===== fake_run_invalid =====\n")
inv <- run_analysis("fake_run_invalid")
left_out <- inv$comparisons |> distinct(question, comparison, models_left_out)
stopifnot(
  # qwen failed in a setting with reasoning off: out of Q1 and Q2
  all(left_out$models_left_out[left_out$question %in% c("Q1", "Q2", "Appendix C")] == "qwen3.8-27b"),
  # gemma failed in FDg1: out of the comparison of reasoning only
  left_out$models_left_out[left_out$comparison == "q4_reasoning"] == "gemma4-26b-a4b",
  # the two jobs above and the job without any valid answer, which has no scores
  sum(inv$run_check_jobs$failed_recomputed) == 3,
  !any(inv$scores$setting == "FDn1" & inv$scores$model == "gemma4-26b-a4b"),
  # where answers are missing, the next answers take their place: always 12
  # answers, and they are those marked `in_main`
  all(inv$run_check_answers_used$answers_in_main == 12), all(inv$run_check_answers_used$same_as_in_main),
  sum(inv$run_check_answers_used$valid_answers < max(inv$run_check_answers_used$valid_answers)) == 16 + 1)
cat("\nAll checks of the smoke test passed. The scores above are against shuffled human effects.\n")
