## Human side of the analysis, exported once from the benchmark repository.
##
##   Rscript R/00_export_human_inputs.R
##
## Reads the stored results of the Silicon Sample Benchmark (never changes
## them) and writes data/human/human_inputs.rds with everything the analysis
## of the prototype experiments needs from the human data:
##   grid       the 208 effects (condition, outcome), in the order of all vectors
##   observed   the 208 observed effects, in percentage points of scale range
##   simulated  2,000 x 208 simulated human samples, built as in the paper
##              (analysis/participant_bootstrap.R): de-noised observed effects
##              plus the noise of one redraw of the participants
##   scale_range  width of each outcome's scale, to convert predictions to pp
## The construction of `simulated` follows no_git/earlier_work/A_common.R.

suppressMessages(library(tidyverse))
source_repo <- "~/git/llm_predictions_megastudy"
res <- file.path(source_repo, "analysis/benchmark/results")

pb    <- readRDS(file.path(res, "participant_boot.rds"))
pairs <- readRDS(file.path(res, "pairs_list.rds"))
grid  <- pb$grid |> mutate(across(everything(), as.character))

# every submission carries the same human effects
observed <- grid |>
  left_join(pairs[[1]] |> mutate(across(c(condition, outcome), as.character)) |>
              select(condition, outcome, estimate_h),
            by = c("condition", "outcome")) |>
  pull(estimate_h)
stopifnot(nrow(grid) == 208, !anyNA(observed), all(dim(pb$redraws) == c(2000, 208)),
          n_distinct(grid$outcome) == 13, n_distinct(grid$condition) == 16)

# The stored redraws are the observed effects plus fresh noise, so they are
# noisier than the real sample. As in the paper, each simulated sample is the
# de-noised effects plus the noise of one redraw.
rows_out <- split(seq_len(208), factor(grid$outcome, unique(grid$outcome)))
out_mean <- map_dbl(rows_out, \(r) mean(observed[r]))
share_outcome <- 1 - pb$noise$outcome / map_dbl(rows_out, \(r) var(observed[r]))
share_between <- 1 - pb$noise$between / var(out_mean)
shrunk_mean <- mean(out_mean) + sqrt(max(share_between, 0)) * (out_mean - mean(out_mean))
denoised <- numeric(208)
for (o in seq_along(rows_out)) {
  r <- rows_out[[o]]
  denoised[r] <- shrunk_mean[o] + sqrt(max(share_outcome[o], 0)) * (observed[r] - out_mean[o])
}
simulated <- sweep(sweep(pb$redraws, 2, observed), 2, denoised, "+")

scale_range <- c(set_names(rep(100, 11), setdiff(unique(grid$outcome), c("donation_ams", "newsletter_signup"))),
                 donation_ams = 10, newsletter_signup = 1)
stopifnot(setequal(names(scale_range), unique(grid$outcome)))

dir.create("data/human", recursive = TRUE, showWarnings = FALSE)
saveRDS(list(grid = grid, observed = observed, denoised = denoised, simulated = simulated,
             scale_range = scale_range, n_boot = pb$n_boot, seed = pb$seed,
             n_participants = pb$n_participants, exported = Sys.Date()),
        "data/human/human_inputs.rds")
cat("written: 208 effects,", nrow(simulated), "simulated samples,", pb$n_participants, "participants\n")
cat("conditions:", paste(unique(grid$condition), collapse = " | "), "\n")
cat("outcomes:", paste(unique(grid$outcome), collapse = " | "), "\n")
