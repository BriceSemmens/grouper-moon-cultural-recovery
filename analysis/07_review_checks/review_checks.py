"""Review-prompted robustness checks (internal review, Nov 2026).

Reproduces the seven checks quoted in our response to the USGS internal review.
None of these alters any analysis or statistic in the manuscript; each takes the
fish-season tables produced by analyses 02 and 03 as-is and stress-tests the two
population-size results.

1. Mark-resight uncertainty propagation (tenure): redraw each season's population
   size from the lognormal implied by its published 95% credible interval and refit the tenure
   reporting model 400 times.
2. Sensitivity to derived population-size seasons (tenure): drop the integrated
   (LC 2006) and interpolated (LC 2007, 2021) seasons and refit.
3. Effort-standardized travel responses: refit the travel model with hourly-binned
   path length, daily-binned path length, and maximum displacement as the response,
   with and without the detection-effort covariate.
4. Crossed random effects (travel): refit the travel-distance model with random
   intercepts for both fish and year, alongside the fish-only reporting model.
5. Tag age and within-between decomposition (tenure): enter tag age directly as a
   covariate, and decompose projected length into within- and between-season parts.
6. Pre-moon SST (spawn timing): the year trend with mean SST over the 14 days
   before each season's spawning full moon in the model.
7. Travel effect in natural units: percent change in seasonal travel distance per
   additional 1,000 fish.

Run analyses 02_travel_distance and 03_aggregation_tenure first (they write the
fish-season tables to ../../output/), then from this directory:

    python3 review_checks.py

Output (written to ../../output/):  review_checks_summary.txt
"""
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "..", "..", "output")

RNG = np.random.default_rng(20261205)
N_DRAWS = 400
# population-size seasons not estimated directly by mark-resight
DERIVED = {("LC", 2006), ("LC", 2007), ("LC", 2021)}

lines = []
def say(s=""):
    print(s)
    lines.append(str(s))


# ------------------------------------------------------------------ tenure setup
ten = pd.read_csv(os.path.join(OUT, "tenure_fish_seasons.csv"))
ten["ln_hours"] = np.log(ten.hours)
ten["ln_pop"] = np.log(ten.popsize)
ten["year_f"] = ten.year.astype(str)

def fit_tenure(df):
    return smf.mixedlm("ln_hours ~ length_proj + ln_pop", df, groups=df.year_f).fit(reml=False)

m0 = fit_tenure(ten)
say("=" * 70)
say("1. TENURE: mark-resight uncertainty propagation")
say(f"   point estimate (reporting model): ln_pop {m0.params.ln_pop:+.3f} "
    f"P = {m0.pvalues.ln_pop:.2g}  (n = {len(ten)})")

# per-season lognormal SE from the published 95% CI
pop = pd.read_csv(os.path.join(DATA, "population_size.csv"))
pop["island"] = pop.site.map({"Little Cayman": "LC", "Cayman Brac": "CB"})
pop["ln_se"] = (np.log(pop.ci_high) - np.log(pop.ci_low)) / (2 * 1.96)
se = {(r.island, r.season): r.ln_se for r in pop.itertuples() if np.isfinite(r.ln_se)}
say(f"   seasons with a published CI: {len(se)}; median ln-scale SE "
    f"{np.median(list(se.values())):.3f} (covariate SD {ten.ln_pop.std():.2f})")

seasons = ten[["island", "year"]].drop_duplicates()
draws = []
for _ in range(N_DRAWS):
    dd = ten.copy()
    # one draw per island-season (survey error is a season-level quantity,
    # shared by every fish observed in that season)
    season_noise = {(r.island, r.year): RNG.normal(0.0, se.get((r.island, r.year), 0.0))
                    for r in seasons.itertuples()}
    dd["ln_pop"] = np.log(dd.popsize) + dd.apply(
        lambda r: season_noise[(r.island, r.year)], axis=1)
    m = fit_tenure(dd)
    draws.append((m.params.ln_pop, m.pvalues.ln_pop))
b = np.array([d[0] for d in draws]); p = np.array([d[1] for d in draws])
say(f"   {N_DRAWS} redraws: mean ln_pop {b.mean():+.3f} "
    f"[{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]; "
    f"max P = {p.max():.2g}; draws with P < 0.001: {(p < 0.001).sum()}/{N_DRAWS}")

say()
say("2. TENURE: sensitivity dropping integrated/interpolated seasons (LC 2006, 2007, 2021)")
keep = ten[~ten.apply(lambda r: (r.island, r.year) in DERIVED, axis=1)]
mk = fit_tenure(keep)
say(f"   restricted: ln_pop {mk.params.ln_pop:+.3f} P = {mk.pvalues.ln_pop:.2g}  (n = {len(keep)})")

# ------------------------------------------------------------------ travel
say()
say("=" * 70)
say("3. TRAVEL: effort-standardized alternative responses")
tr = pd.read_csv(os.path.join(OUT, "travel_fish_seasons.csv"))
tr = tr[tr.distance_km > 0].dropna(subset=["length"]).copy()
tr["fish"] = tr.animal_id
tr["Ps"] = (tr.popsize - tr.popsize.mean()) / tr.popsize.std()
lnN = np.log(tr.n_det)
tr["Ns"] = (lnN - lnN.mean()) / lnN.std()
for col, nm in [("d_hourly_km", "hourly-binned path"),
                ("d_daily_km", "daily-binned path"),
                ("max_displacement_km", "max displacement")]:
    tr["yy"] = np.log(tr[col].replace(0, np.nan))
    sub = tr.dropna(subset=["yy"])
    m1 = smf.mixedlm("yy ~ Ps", sub, groups=sub.fish).fit(reml=False)
    m2 = smf.mixedlm("yy ~ Ps + Ns", sub, groups=sub.fish).fit(reml=False)
    say(f"   {nm}: popsize alone {m1.params.Ps:+.3f} (P = {m1.pvalues.Ps:.3g}); "
        f"with detection-effort covariate {m2.params.Ps:+.3f} (P = {m2.pvalues.Ps:.3g})  "
        f"n = {len(sub)}")

# ------------------------------------------------------------------ crossed REs
say()
say("=" * 70)
say("4. TRAVEL: crossed random effects (fish + year)")
tr["y"] = np.log(tr.distance_km)
tr["one"] = 1
m_fish = smf.mixedlm("y ~ Ps + Ns", tr, groups=tr.fish).fit(reml=False)
tr["year_f"] = tr.year.astype(str)
m_cross = smf.mixedlm("y ~ Ps + Ns", tr, groups=tr.one, re_formula="0",
                      vc_formula={"fish": "0 + C(fish)", "yr": "0 + C(year_f)"}).fit(reml=False)
ci = m_cross.conf_int().loc["Ps"]
say(f"   fish-only (reporting model): popsize {m_fish.params.Ps:+.3f} "
    f"P = {m_fish.pvalues.Ps:.3f}  AIC {m_fish.aic:.1f}")
say(f"   crossed fish+year REs:       popsize {m_cross.params.Ps:+.3f} "
    f"[{ci[0]:+.3f}, {ci[1]:+.3f}] P = {m_cross.pvalues.Ps:.3f}  AIC {m_cross.aic:.1f}")
say("   (population size is a season-level covariate: a year intercept absorbs most of")
say("   its identifying variation, so the effect is not resolvable in that structure)")

# ------------------------------------------------------------------ tag age / within-between
say()
say("=" * 70)
say("5. TENURE: tag age as a covariate; within-between decomposition of length")
mta = smf.mixedlm("ln_hours ~ length_proj + dt_yr + ln_pop", ten, groups=ten.year_f).fit(reml=False)
say(f"   + tag age: tag_age {mta.params.dt_yr:+.3f}/yr (P = {mta.pvalues.dt_yr:.3f}); "
    f"ln_pop {mta.params.ln_pop:+.3f} (P = {mta.pvalues.ln_pop:.3f}); "
    f"length_proj P = {mta.pvalues.length_proj:.3f}; AIC {mta.aic:.1f} vs baseline {m0.aic:.1f}")
ten["isl_yr"] = ten.island + ten.year.astype(str)
ten["Lp_btw"] = ten.groupby("isl_yr").length_proj.transform("mean")
ten["Lp_wth"] = ten.length_proj - ten.Lp_btw
mwb = smf.mixedlm("ln_hours ~ Lp_wth + Lp_btw + ln_pop", ten, groups=ten.year_f).fit(reml=False)
say(f"   within-between: within-season length {mwb.params.Lp_wth:+.4f}/cm "
    f"(P = {mwb.pvalues.Lp_wth:.3f}); between-season length P = {mwb.pvalues.Lp_btw:.2f}; "
    f"ln_pop {mwb.params.ln_pop:+.3f} (P = {mwb.pvalues.ln_pop:.3f})")

# ------------------------------------------------------------------ pre-moon SST
say()
say("=" * 70)
say("6. SPAWN TIMING: mean SST over the 14 days before the spawning full moon")
import ephem
import statsmodels.api as sm
obs = pd.read_csv(os.path.join(DATA, "spawn_timing_observed.csv"))
sst = pd.read_csv(os.path.join(DATA, "sst_daily_LC_CB.csv"), parse_dates=["date"])
sst = sst[sst.island == "LC"]

def spawn_moon(season):
    dt = ephem.Date(f"{season}/1/10")
    for _ in range(5):
        dt = ephem.next_full_moon(dt)
        t = pd.Timestamp(dt.datetime()) - pd.Timedelta(hours=5)
        if t >= pd.Timestamp(f"{season}-01-22"):
            return t.normalize()

pre = []
for s_ in obs.season:
    fm = spawn_moon(int(s_))
    w = sst[(sst.date >= fm - pd.Timedelta(days=14)) & (sst.date < fm)]
    pre.append((int(s_), w.sst_c.mean() if len(w) else np.nan))
ob = obs.merge(pd.DataFrame(pre, columns=["season", "sst_pre"]), on="season").dropna(subset=["sst_pre"])
say(f"   seasons with pre-moon SST: {len(ob)} ({ob.season.min()}-{ob.season.max()})")
for resp in ["obs_peak", "obs_onset"]:
    mq = smf.glm(f"{resp} ~ season + sst_pre", ob, family=sm.families.Poisson()).fit(scale="X2")
    ptrend = ("P < 0.0001" if mq.pvalues.season < 1e-4 else f"P = {mq.pvalues.season:.4f}")
    say(f"   {resp}: year trend {ptrend} with pre-moon SST in the model; "
        f"SST term P = {mq.pvalues.sst_pre:.2f}")

# ------------------------------------------------------------------ travel natural units
say()
say("=" * 70)
say("7. TRAVEL: effect in natural units")
tr["y"] = np.log(tr.distance_km)
mu2 = smf.mixedlm("y ~ popsize + Ns", tr, groups=tr.fish).fit(reml=False)
say(f"   per additional 1,000 fish: {100*(np.exp(1000*mu2.params.popsize)-1):+.1f}% "
    f"in seasonal travel distance (P = {mu2.pvalues.popsize:.3f})")

path = os.path.join(OUT, "review_checks_summary.txt")
with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nsaved", path)
