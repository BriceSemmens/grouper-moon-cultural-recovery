# Cross-language verification of the migration-directness analysis (see
# analysis/06_directness/directness_analysis.py, which is the analysis of record).
#
# Refits, in lme4, the era contrast on log tortuosity -- log(path/net) ~ era +
# random intercept per fish, maximum likelihood -- from the same fish-season
# table the Python pipeline writes (output/directness_fish_seasons.csv), with
# the detection-density and array-density covariate specifications, and repeats
# the Fisher exact test on the migration fraction. Run the Python pipeline
# first (travel_distance.py, then directness_analysis.py) so that file exists.
#
# Conventions matched to the Python analysis: maximum likelihood (REML = FALSE);
# migrations only (migrant == TRUE) enter the tortuosity models; confidence
# intervals and P values are Wald/normal, as reported by statsmodels.
# Coefficients agree to the printed precision; Wald standard errors are
# computed slightly differently in the two stacks, so P values can move in the
# third decimal. That is a convention difference, not a result difference.
#
# Python (statsmodels) values to reproduce, n = 55 migrations, 36 fish:
#   migration fraction  depleted 34/53 vs recovered 21/80, Fisher P = 2.7e-05
#   era (alone)             -0.279  [-0.523, -0.034]   P = 0.026
#   era (+ ln detections)   -0.283  [-0.527, -0.039]   P = 0.023
#   era (+ active stations) -0.273  [-0.527, -0.018]   P = 0.036
#
# Usage:  Rscript 04_directness_check.R     (from this directory)

suppressPackageStartupMessages(library(lme4))

d <- read.csv(file.path("..", "output", "directness_fish_seasons.csv"))

tab <- table(d$era, d$migrant)
ft <- fisher.test(tab)
cat(sprintf("migration fraction: depleted %d/%d vs recovered %d/%d, Fisher P = %.2g\n",
            tab["depleted", "True"], sum(tab["depleted", ]),
            tab["recovered", "True"], sum(tab["recovered", ]), ft$p.value))

m <- d[d$migrant == "True", ]
m$ln_tort <- log(m$path_km / m$net_km)
m$lnN <- log(m$n_det_window)
cat(sprintf("tortuosity models: n = %d migrations, %d fish\n\n",
            nrow(m), length(unique(m$animal_id))))

report <- function(fit, label) {
  s <- summary(fit)$coefficients
  k <- "erarecovered"
  est <- s[k, "Estimate"]; se <- s[k, "Std. Error"]
  z <- est / se; p <- 2 * pnorm(-abs(z))
  cat(sprintf("%-28s era effect %+.3f [%+.3f, %+.3f]  P = %.3f  (x%.2f)\n",
              label, est, est - 1.96 * se, est + 1.96 * se, p, exp(est)))
}

report(lmer(ln_tort ~ era + (1 | animal_id), m, REML = FALSE), "era alone:")
report(lmer(ln_tort ~ era + lnN + (1 | animal_id), m, REML = FALSE),
       "+ ln(window detections):")
report(lmer(ln_tort ~ era + lnN + n_stations_active + (1 | animal_id), m, REML = FALSE),
       "+ active stations:")
