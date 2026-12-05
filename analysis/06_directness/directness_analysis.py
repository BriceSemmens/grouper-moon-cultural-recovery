"""Directness of spawning migrations: era contrast in migration fraction and tortuosity.

Added in revision. A migration is any detection interval spanning at most 7 days
whose net displacement -- the great-circle distance between the first and last
detection positions in the interval -- is at least 10 km (among qualifying
intervals, the one with the largest net displacement is kept). Within the qualifying window of largest
net displacement, tortuosity = path length / net displacement, where path length is
the sum of great-circle distances over station-change steps with implied speeds
<= 1.0 m/s (faster apparent steps are code collisions, not swimming). Net displacement
is insensitive to receiver spacing, which is why the migration fraction is the
array-robust quantity; tortuosity is compared with detection-density covariates as a
guard on path under-sampling.

Little Cayman only: its receiver spacing is dense enough to sample paths, and the
within-island contrast avoids comparing path lengths across arrays with different
spacing (see materials and methods on the Cayman Brac array). Eras follow the analysis
seasons: depleted = 2006-2008, recovered = 2016-2024. Fish-seasons enter from the
travel-distance table (migratory fish-seasons under the shared inclusion rule);
detections are further screened to >= 30 days post-tagging.

Run AFTER travel_distance.py, from this directory:  python3 directness_analysis.py

Outputs (written to ../../output/):
    directness_fish_seasons.csv   one row per migratory Little Cayman fish-season with
                                  the largest-net qualifying window's net displacement,
                                  path length, tortuosity, and covariates
    directness_summary.txt        era contrasts and models

Expected headline results: a >= 10 km migration occurs in 34/53 depleted-era versus
21/80 recovered-era fish-seasons (64% vs 26%; Fisher exact P < 0.001, descriptive;
fish-clustered GEE P = 0.003; season-level Mann-Whitney P = 0.016); among migrations
(n = 55 intervals, 36 fish), median tortuosity falls 1.20 -> 1.02, an era effect on
log tortuosity of x0.75-0.76 (era alone P = 0.026; with ln window detections
P = 0.023). Station-count covariates are reported as sensitivity only: they are
nearly collinear with era, so the era coefficient holds or strengthens (x0.66-0.74) while its
precision varies widely (P = 0.016-0.21); tortuosity is accordingly secondary to the
migration-fraction contrast.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_shared"))
import gmp_shared as G

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "output")
os.makedirs(OUT, exist_ok=True)

NET_KM = 10.0            # net displacement that defines a migration
WINDOW_D = 7             # window length, days
MAX_SPEED = 1.0          # m/s step-speed ceiling (code-collision guard)
MIN_POST_TAG_D = 30      # detections before this many days post-tagging are excluded
EARTH_R = 6378.145       # km; matches the travel-distance metric
FSA_MERGE = {"LC REC 16": "LC REC 1"}

lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


def gc_km(lon1, lat1, lon2, lat2):
    rad = np.pi / 180
    a1, b1, a2, b2 = lat1 * rad, lon1 * rad, lat2 * rad, lon2 * rad
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((b2 - b1) / 2) ** 2
    return EARTH_R * 2 * np.arctan2(np.sqrt(h), np.sqrt(1 - h))


st = pd.read_csv(os.path.join(G.DATA_DIR, "station_locations.csv")).set_index("station")
LAT, LON = st.lat.to_dict(), st.lon.to_dict()
LAT["LC REC 16"], LON["LC REC 16"] = LAT["LC REC 1"], LON["LC REC 1"]

det = G.load_detections()
meta = G.load_metadata()
cap = pd.to_datetime(meta.capture_date, errors="coerce")
trav = pd.read_csv(os.path.join(OUT, "travel_fish_seasons.csv"))
trav = trav[(trav.island == "LC") & (trav.distance_km > 0)]

# array-coverage covariates from the station-month status table (Jan-Apr, LC, with
# the colocated FSA pair counted once). In this table "active" means deployed WITH
# detections and "silent" means deployed with none, so two counts are carried:
# n_stations_detecting (active only; partly an outcome of fish behavior) and
# n_stations_deployed (active + silent; silent months are receivers with deployment
# or download-window evidence and zero detections -- never-recovered gear is coded
# absent, so silent nearly always means working gear that heard nothing).
# The deployed count is the better coverage measure but is nearly collinear
# with era (14 in every depleted-era season vs 15-17 recovered), so station-count
# specifications are reported as sensitivity, not as the inferential model.
stat = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "data", "receiver_station_month_status.csv"))
stat["yr"] = stat.year_month.str[:4].astype(int)
stat["mo"] = stat.year_month.str[5:7].astype(int)
stat = stat[(stat.island == "LC") & (stat.mo.between(1, 4))]
stat["stn"] = stat.canonical_station.replace(FSA_MERGE)
act = stat[stat.status == "active"].groupby("yr").stn.nunique()
dep = stat[stat.status.isin(["active", "silent"])].groupby("yr").stn.nunique()

rows = []
for r in trav.itertuples():
    a, yr = r.animal_id, int(r.year)
    d = det[(det.animal_id == a) & (det.station.isin(LAT.keys()))
            & (det.local >= f"{yr}-01-01") & (det.local <= f"{yr}-04-30 23:59:59")].sort_values("ts")
    d = d[d.local >= cap[a] + pd.Timedelta(days=MIN_POST_TAG_D)]
    if len(d) < 5:
        continue
    skey = d.station.replace(FSA_MERGE)
    lon, lat, t = skey.map(LON).values, skey.map(LAT).values, d.local.values
    km = gc_km(lon[:-1], lat[:-1], lon[1:], lat[1:])
    dt_s = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
    chg = skey.values[:-1] != skey.values[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = chg & (dt_s > 0) & (km * 1000 / dt_s <= MAX_SPEED)
    stepkm = np.where(ok, km, 0.0)
    best = None
    for i in range(len(d)):
        j = np.searchsorted(t, t[i] + np.timedelta64(WINDOW_D * 24, "h"), side="right") - 1
        if j <= i:
            continue
        net = gc_km(lon[i], lat[i], lon[j], lat[j])
        if net < NET_KM:
            continue
        path = max(stepkm[i:j].sum(), net)   # an under-sampled path cannot be shorter than net
        if best is None or net > best[0]:
            best = (net, path, j - i + 1)
    rows.append(dict(animal_id=a, year=yr,
                     era="depleted" if yr <= 2008 else "recovered",
                     migrant=best is not None,
                     net_km=round(best[0], 2) if best else np.nan,
                     path_km=round(best[1], 2) if best else np.nan,
                     n_det_window=best[2] if best else np.nan,
                     n_stations_detecting=int(act[yr]),
                     n_stations_deployed=int(dep[yr])))

m = pd.DataFrame(rows)
m.to_csv(os.path.join(OUT, "directness_fish_seasons.csv"), index=False)

say("Directness of spawning migrations, Little Cayman "
    f"(net displacement >= {NET_KM:.0f} km within {WINDOW_D} d)")
tab = pd.crosstab(m.era, m.migrant)
for e in ["depleted", "recovered"]:
    g = m[m.era == e]
    mg = g[g.migrant]
    say(f"  {e}: {len(mg)}/{len(g)} fish-seasons with a migration "
        f"({100 * len(mg) / len(g):.0f}%); median net {mg.net_km.median():.1f} km; "
        f"median tortuosity {(mg.path_km / mg.net_km).median():.2f}")
orr, p = stats.fisher_exact(tab.values)
say(f"  migration fraction era contrast: Fisher exact P = {p:.2g} "
    "(descriptive; fish-seasons pooled)")
# fish-seasons repeat within fish, so also test with fish-level clustering (GEE,
# exchangeable working correlation) and at the season level (era contrast on
# per-season migrant fractions)
import statsmodels.api as _sm
m["mig01"] = m.migrant.astype(int)
m["era_d"] = (m.era == "depleted").astype(int)
gee = _sm.GEE.from_formula("mig01 ~ era_d", groups="animal_id", data=m,
                           family=_sm.families.Binomial(),
                           cov_struct=_sm.cov_struct.Exchangeable()).fit()
say(f"  fish-clustered GEE era effect: {gee.params.era_d:+.2f} "
    f"(P = {gee.pvalues.era_d:.2g})")
sy = m.groupby(["era", "year"]).mig01.mean()
uu = stats.mannwhitneyu(sy.loc["depleted"], sy.loc["recovered"], alternative="two-sided")
say(f"  season-level check ({len(sy.loc['depleted'])} depleted vs "
    f"{len(sy.loc['recovered'])} recovered season means): Mann-Whitney P = {uu.pvalue:.3f}")

mg = m[m.migrant].copy()
mg["ln_tort"] = np.log(mg.path_km / mg.net_km)
mg["lnN"] = np.log(mg.n_det_window)
m1 = smf.mixedlm("ln_tort ~ era", mg, groups=mg.animal_id).fit(reml=False)
m2 = smf.mixedlm("ln_tort ~ era + lnN", mg, groups=mg.animal_id).fit(reml=False)
k = "era[T.recovered]"
say(f"\nTortuosity among migrations (n = {len(mg)} fish-seasons, "
    f"{mg.animal_id.nunique()} fish; log scale, random fish intercept):")
for lbl, mm in [("era alone", m1), ("+ ln(window detections)", m2)]:
    ci = mm.conf_int().loc[k]
    say(f"  {lbl}: recovered vs depleted {mm.params[k]:+.3f} "
        f"[{ci[0]:+.3f}, {ci[1]:+.3f}]  P = {mm.pvalues[k]:.3f}  "
        f"(x{np.exp(mm.params[k]):.2f})")

# robustness: era contrast across migration thresholds and window lengths
say("\nThreshold/window robustness (Fisher exact P, descriptive -- see clustered tests above):")
for net_km in (8.0, 10.0, 12.0):
    row = []
    for win_d in (5, 7, 10):
        mg2 = []
        for r in trav.itertuples():
            a, yr = r.animal_id, int(r.year)
            d = det[(det.animal_id == a) & (det.station.isin(LAT.keys()))
                    & (det.local >= f"{yr}-01-01") & (det.local <= f"{yr}-04-30 23:59:59")].sort_values("ts")
            d = d[d.local >= cap[a] + pd.Timedelta(days=MIN_POST_TAG_D)]
            if len(d) < 5:
                continue
            skey = d.station.replace(FSA_MERGE)
            lon_, lat_, t_ = skey.map(LON).values, skey.map(LAT).values, d.local.values
            mig = False
            for i in range(len(d)):
                j = np.searchsorted(t_, t_[i] + np.timedelta64(win_d * 24, "h"), side="right") - 1
                if j > i and gc_km(lon_[i], lat_[i], lon_[j], lat_[j]) >= net_km:
                    mig = True
                    break
            mg2.append(("depleted" if yr <= 2008 else "recovered", mig))
        df2 = pd.DataFrame(mg2, columns=["era", "mig"])
        _, p2 = stats.fisher_exact(pd.crosstab(df2.era, df2.mig).values)
        row.append(f"{net_km:.0f} km x {win_d} d: P = {p2:.2g}")
    say("  " + ";  ".join(row))

say("\nStation-coverage sensitivity (collinear with era; see covariate note above):")
for col, lbl in [("n_stations_detecting", "detecting-station count"),
                 ("n_stations_deployed", "deployed-station count")]:
    mm = smf.mixedlm(f"ln_tort ~ era + lnN + {col}", mg, groups=mg.animal_id).fit(reml=False)
    say(f"  + {lbl}: era {mm.params[k]:+.3f}  P = {mm.pvalues[k]:.3f}  "
        f"(x{np.exp(mm.params[k]):.2f})")

with open(os.path.join(OUT, "directness_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
say(f"\nwrote output/directness_fish_seasons.csv ({len(m)} rows) and output/directness_summary.txt")
