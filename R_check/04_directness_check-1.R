# Cross-language verification of the migration-directness analysis (see
# analysis/06_directness/directness_analysis.py, which is the analysis of record).
#
# Repeats, from the fish-season table the Python pipeline writes
# (output/directness_fish_seasons.csv): the Fisher exact test on the migration
# fraction (descriptive; fish repeat across seasons) and the fish-clustered
# GEE era contrast (exchangeable working correlation), which carries the
# inference. Tortuosity is descriptive in the analysis of record (median
# 1.20 -> 1.02) and is echoed here as medians only. Run the Python pipeline
# first (travel_distance.py, then directness_analysis.py) so the table exists.
#
# Python (statsmodels) values to reproduce (133 fish-seasons, 64 fish):
#   migration fraction  depleted 34/53 vs recovered 21/80, Fisher P = 2.7e-05
#   fish-clustered GEE era effect  +1.45  (P = 0.003)
#   median tortuosity   1.20 (depleted) -> 1.02 (recovered), n = 55 migrations
#
# Usage:  Rscript 04_directness_check.R     (from this directory)

suppressPackageStartupMessages(library(geepack))

d <- read.csv(file.path("..", "output", "directness_fish_seasons.csv"))

tab <- table(d$era, d$migrant)
ft <- fisher.test(tab)
cat(sprintf("migration fraction: depleted %d/%d vs recovered %d/%d, Fisher P = %.2g (descriptive)\n",
            tab["depleted", "True"], sum(tab["depleted", ]),
            tab["recovered", "True"], sum(tab["recovered", ]), ft$p.value))

d$mig01 <- as.integer(d$migrant == "True")
d$era_d <- as.integer(d$era == "depleted")
d <- d[order(d$animal_id), ]
g <- geeglm(mig01 ~ era_d, id = factor(animal_id), data = d,
            family = binomial, corstr = "exchangeable")
s <- summary(g)$coefficients
cat(sprintf("fish-clustered GEE era effect: %+.2f (P = %.2g)\n",
            s["era_d", "Estimate"], s["era_d", "Pr(>|W|)"]))

m <- d[d$migrant == "True", ]
m$tort <- m$path_km / m$net_km
cat(sprintf("median tortuosity (descriptive): %.2f (depleted) -> %.2f (recovered), n = %d migrations\n",
            median(m$tort[m$era == "depleted"]), median(m$tort[m$era == "recovered"]), nrow(m)))
