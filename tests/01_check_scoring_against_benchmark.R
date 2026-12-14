## Does the scoring code of this repository reproduce the benchmark?
##
##   Rscript tests/01_check_scoring_against_benchmark.R
##
## Scores the 66 submissions of the benchmark with make_scorer() and place()
## and compares the results with (a) pooled_metrics() of the benchmark on one
## submission, (b) the stored scores of all submissions, (c) the stored
## intervals of the paper. Reads the benchmark repository, changes nothing.
## Stops at the first disagreement.

source("R/functions.R")
benchmark <- "~/git/llm_predictions_megastudy"
results   <- file.path(benchmark, "analysis/benchmark/results")

human <- readRDS("data/human/human_inputs.rds")
g     <- make_grid(human)
pairs <- readRDS(file.path(results, "pairs_list.rds"))
boot  <- readRDS(file.path(results, "participant_boot.rds"))

submissions <- intersect(names(pairs), unique(boot$draws$submission))
as_grid <- function(d, col) d[[col]][match(g$key, paste(d$outcome, d$condition, sep = "|"))]
predictions <- sapply(pairs[submissions], as_grid, col = "estimate_l")
stopifnot(!anyNA(predictions), length(submissions) == 66,
          max(abs(as_grid(pairs[[submissions[1]]], "estimate_h") - human$observed)) < 1e-12)

observed <- map(make_scorer(matrix(human$observed, nrow = 1), g)(predictions), \(m) m[1, ])
draws    <- make_scorer(human$simulated, g)(predictions)

# (a) the benchmark's own function on one submission
source(file.path(benchmark, "R/functions/statistics.R"))
one <- pooled_metrics(pairs[[submissions[1]]], include_rmse = TRUE)
a <- c(pearson_r = abs(one$pearson_r - observed$pearson_r[[1]]), rmse = abs(one$rmse - observed$rmse[[1]]))
cat("(a) pooled_metrics() on", submissions[1], ": largest difference", signif(max(a), 3), "\n")
stopifnot(a < 1e-10)

# (b) stored observed scores, (c) stored intervals, all submissions
stored <- boot$submission_ci |> filter(submission %in% submissions, metric %in% metrics)
own <- map_dfr(metrics, \(m) {
  placed <- place(observed[[m]], draws[[m]], m)
  tibble(submission = submissions, metric = m, own_value = observed[[m]],
         own_lo = apply(placed, 2, \(x) interval(x)[["lo"]]), own_hi = apply(placed, 2, \(x) interval(x)[["hi"]]))
})
cmp <- inner_join(stored, own, by = c("submission", "metric"))
stopifnot(nrow(cmp) == 66 * 4)
b <- cmp |> summarise(value = max(abs(value - own_value)), lo = max(abs(lo - own_lo)), hi = max(abs(hi - own_hi)), .by = metric)
cat("(b, c) stored scores and intervals of 66 submissions, largest differences:\n")
print(as.data.frame(b))
stopifnot(b$value < 1e-10, b$lo < 1e-8, b$hi < 1e-8)

# (d) the difference between the kinds, as kind_gap() of manuscript.qmd, from
# the stored draws and from the draws placed here
placed_r <- place(observed$pearson_r, draws$pearson_r, "pearson_r")
stored_r <- boot$draws |> filter(submission %in% submissions) |> select(redraw, submission, pearson_r) |>
  pivot_wider(names_from = submission, values_from = pearson_r) |> arrange(redraw) |> select(all_of(submissions)) |> as.matrix()
d <- max(abs(stored_r - placed_r))
cat("(d) placed draws of the correlation against the stored draws: largest difference", signif(d, 3), "\n")
stopifnot(d < 1e-8)
cat("All checks passed.\n")
