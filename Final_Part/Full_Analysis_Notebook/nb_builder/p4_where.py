from nbtools import md, code

md(r'''
## 5. Where is it worse than it should be? Township benchmarking

A township with many crashes on fast rural highways records more deaths without doing anything wrong. The fair comparison is **observed fatal crashes (O) against expected (E)**, where E is what the national risk model predicts for that township's own crashes (**indirect standardisation**): E = Σ p̂ᵢ over its crashes.

1. **Risk-adjustment model** on all eight years (both police forms; light removed because it is not comparable; age in seven bands; the two interactions of Section 4.7; year dummies and a new-form indicator). The township is deliberately *not* in the model.
2. **Exact Poisson funnel**: under H0 (township = national level), O ~ Poisson(E).
3. **Empirical Bayes** (Poisson–Gamma): true ratio θ ~ Gamma(α, α); α by maximum marginal (negative-binomial) likelihood; posterior θ | O ~ Gamma(O + α, E + α).
4. **Priority list**: P(θ > 1) ≥ 0.95, ranked by the excess fatal crashes a year.
5. Robustness (recalibration, two periods) and **spatial clustering** (Moran's I, Getis–Ord Gi* with Benjamini–Hochberg FDR).
''')

md(r'''
### 5.1 the risk-adjustment model, 2018–2025
''')

code(r'''
AGE_BANDS = ["45-54", "<25", "25-44", "55-64", "65-74", "75-84", "85+"] # first = reference
BENCH_BINARY = ["pedestrian", "motorcycle", "bicycle", "heavy_vehicle", "single_vehicle", "parties_3plus",
                "youngest_under18", "intersection", "rain", "wet_surface", "night_hours", "weekend", "new_form"]
BENCH_CATEGORIES = {"age_band": AGE_BANDS, "speed_band": CATEGORY_LEVELS["speed_band"],
                    "road_category": CATEGORY_LEVELS["road_category"], "signal": CATEGORY_LEVELS["signal"]}
BENCH_KEYS = BENCH_BINARY + list(BENCH_CATEGORIES) + ["year", "crash_type", "towncode"]

grouped = []
for form in ["old_pre_2023_07", "new_from_2023_07"]:
    f, _ = build_factors(form)
    f["new_form"] = int(form == "new_from_2023_07")
    f["age_band"] = pd.cut(f["oldest_age"], bins = [-1, 24, 44, 54, 64, 74, 84, 200],
                           labels = ["<25", "25-44", "45-54", "55-64", "65-74", "75-84", "85+"]).astype(str)
    ctype = pd.Series("other", index = f.index) # crash type, later rules win
    ctype[f["motorcycle"] == 1] = "motorcycle"
    ctype[f["single_vehicle"] == 1] = "single_vehicle"
    ctype[f["heavy_vehicle"] == 1] = "heavy_vehicle"
    ctype[f["pedestrian"] == 1] = "pedestrian"
    f["crash_type"] = ctype
    grouped.append(f.groupby(BENCH_KEYS, observed = True).agg(crashes = ("fatal", "size"), fatal = ("fatal", "sum")).reset_index())
    del f; gc.collect()
bgroups = pd.concat(grouped, ignore_index = True)
del grouped

# Design matrix with the two interactions
cols = {"const": np.ones(len(bgroups))}
for col in BENCH_BINARY:
    cols[col] = bgroups[col].to_numpy(float)
levels = dict(BENCH_CATEGORIES)
levels["year"] = sorted(bgroups["year"].unique())
for col, col_levels in levels.items():
    for level in col_levels[1:]:
        cols[f"{col}={level}"] = (bgroups[col] == level).to_numpy(float)
for level in BENCH_CATEGORIES["speed_band"][1:]:
    cols[f"motorcycle:speed_band={level}"] = cols["motorcycle"] * cols[f"speed_band={level}"]
cols["pedestrian:oldest_65plus"] = cols["pedestrian"] * bgroups["age_band"].isin(["65-74", "75-84", "85+"]).to_numpy(float)
XB = pd.DataFrame(cols)
del cols

risk_model = fit_logit(bgroups["fatal"], bgroups["crashes"], XB)
p_bench = risk_model.p
print(f"{bgroups['crashes'].sum():,} crashes, {bgroups['fatal'].sum():,} fatal, {bgroups['towncode'].nunique()} townships, {len(bgroups):,} grouped rows")
print(f"converged: {risk_model.converged} after {risk_model.n_iter} iterations, {len(risk_model.params)} parameters, c = {c_statistic(bgroups['fatal'], bgroups['crashes'], p_bench):.3f}")
risk_or = pd.DataFrame({"odds_ratio": np.exp(risk_model.params), "or_low": np.exp(risk_model.params - 1.96 * risk_model.bse),
                        "or_high": np.exp(risk_model.params + 1.96 * risk_model.bse)}).drop(index = "const")
save_table(risk_or, "q2_risk_model_odds_ratios", index = True)
bench_calib = calibration_table(bgroups["fatal"], bgroups["crashes"], p_bench)
save_table(bench_calib, "q2_calibration_deciles", index = True)
print(f"share of expected fatal crashes in the five lowest deciles: {bench_calib['expected'].iloc[:5].sum() / bench_calib['expected'].sum():.0%}")
bench_calib.round(3)
''')

md(r'''
### 5.2 observed vs expected, and the exact Poisson funnel

Because the model has an intercept, ΣO = ΣE exactly. The 95% and 99.8% limits come from the Poisson quantiles at each E.
''')

code(r'''
def observed_expected(groups, p, by = ("towncode",)):
    """O, E and O/E for every township (or township x another key)."""
    d = groups[list(by)].copy()
    d["crashes"], d["observed"], d["expected"] = groups["crashes"], groups["fatal"], groups["crashes"] * p
    out = d.groupby(list(by), observed = True)[["crashes", "observed", "expected"]].sum().reset_index()
    out["obs_div_exp"] = out["observed"] / out["expected"]
    return out

bench = observed_expected(bgroups, p_bench)
names = pd.DataFrame(towns.drop(columns = "geometry"))[["TOWNCODE", "COUNTYNAME", "TOWNNAME", "TOWNENG"]].rename(columns = {"TOWNCODE": "towncode"})
bench = bench.merge(names, on = "towncode", how = "left")

# Dominant excess type: the crash type with the largest O - E in each township
by_type = observed_expected(bgroups, p_bench, by = ("towncode", "crash_type"))
by_type["excess"] = by_type["observed"] - by_type["expected"]
dominant = by_type.sort_values("excess", ascending = False).drop_duplicates("towncode")[["towncode", "crash_type"]]
bench = bench.merge(dominant.rename(columns = {"crash_type": "dominant_excess_type"}), on = "towncode", how = "left")
print(f"O = {bench['observed'].sum():,}, E = {bench['expected'].sum():,.1f}")

e = bench["expected"].to_numpy()
for level, tag in [(0.95, "95"), (0.998, "998")]:
    low = stats.poisson.ppf((1 - level) / 2, e) / e # exact Poisson limits for O/E
    high = stats.poisson.ppf(1 - (1 - level) / 2, e) / e
    bench[f"above_{tag}"], bench[f"below_{tag}"] = bench["obs_div_exp"] > high, bench["obs_div_exp"] < low
print(f"above the 95% limit: {bench['above_95'].sum()} (about {0.025 * len(bench):.0f} by chance)")
print(f"above the 99.8% limit: {bench['above_998'].sum()} (about {0.001 * len(bench):.1f} by chance); below: {bench['below_998'].sum()}")
print("(1) Far more townships lie outside the funnel than chance allows: townships really differ.")

e_grid = np.geomspace(max(e.min(), 0.5), e.max(), 200)
plt.figure(figsize = (8, 4.8))
plt.scatter(bench["expected"], bench["obs_div_exp"], s = 10, color = np.where(bench["above_998"], "#8c2f1d", "#0b2545"))
for level, ls in [(0.95, "--"), (0.998, "-")]:
    plt.plot(e_grid, stats.poisson.ppf(1 - (1 - level) / 2, e_grid) / e_grid, ls, color = "grey", lw = 1)
    plt.plot(e_grid, stats.poisson.ppf((1 - level) / 2, e_grid) / e_grid, ls, color = "grey", lw = 1)
plt.axhline(1, color = "black", lw = 0.8)
plt.xscale("log")
plt.xlabel("expected fatal crashes 2018-2025 (log scale)")
plt.ylabel("observed / expected")
plt.title("Funnel plot: 95% (dashed) and 99.8% (solid) limits")
save_fig("q2_funnel")
''')

md(r'''
### 5.3 empirical Bayes: a fair estimate for every township

Marginally O ~ NegBin with mean E and shape α:
ℓ(α) = Σ [ ln Γ(O + α) − ln Γ(α) − ln O! + α ln(α/(α + E)) + O ln(E/(α + E)) ].
The LR test against "all equal" (α → ∞, Poisson) is on the boundary, so its p-value is halved. A **simulation** with a known α = 5 checks the method first.
''')

code(r'''
def fit_alpha(observed, expected):
    """Maximum marginal-likelihood alpha of the Poisson-Gamma model, and the LR test vs Poisson."""
    o, e = np.asarray(observed, float), np.asarray(expected, float)
    def neg_loglik(log_a):
        a = np.exp(log_a)
        return -np.sum(gammaln(o + a) - gammaln(a) - gammaln(o + 1) + a * np.log(a / (a + e)) + o * np.log(e / (a + e)))
    best = optimize.minimize_scalar(neg_loglik, bounds = (np.log(1e-3), np.log(1e6)), method = "bounded")
    lr = 2 * (-best.fun - stats.poisson.logpmf(o, e).sum())
    return {"alpha": float(np.exp(best.x)), "sd_true_ratio": float(np.exp(-best.x / 2)), "lr_vs_poisson": lr, "p": 0.5 * stats.chi2.sf(lr, 1)}

def eb_posterior(observed, expected, alpha, interval = 0.90):
    """Gamma(O + alpha, E + alpha) posterior: mean, 90% interval, P(theta > 1), shrinkage weight."""
    shape, rate = np.asarray(observed, float) + alpha, np.asarray(expected, float) + alpha
    tail = (1 - interval) / 2
    return pd.DataFrame({"eb_ratio": shape / rate, "eb_low": stats.gamma.ppf(tail, shape, scale = 1 / rate),
                         "eb_high": stats.gamma.ppf(1 - tail, shape, scale = 1 / rate),
                         "prob_excess": stats.gamma.sf(1, shape, scale = 1 / rate),
                         "shrinkage_weight": np.asarray(expected, float) / (np.asarray(expected, float) + alpha)})

# Simulation check with the real E values and a known alpha = 5
rng = np.random.default_rng(SEED)
theta_sim = rng.gamma(5.0, 1 / 5.0, len(e))
o_sim = rng.poisson(theta_sim * e)
fit_sim = fit_alpha(o_sim, e)
post_sim = eb_posterior(o_sim, e, fit_sim["alpha"])
print(f"simulation: alpha true 5, estimated {fit_sim['alpha']:.2f}; error of raw O/E {np.sqrt(np.mean((o_sim / e - theta_sim) ** 2)):.3f} "
      f"vs EB {np.sqrt(np.mean((post_sim['eb_ratio'] - theta_sim) ** 2)):.3f}; 90% coverage {np.mean((post_sim['eb_low'] <= theta_sim) & (theta_sim <= post_sim['eb_high'])):.1%}")

eb = fit_alpha(bench["observed"], bench["expected"])
bench = pd.concat([bench, eb_posterior(bench["observed"], bench["expected"], eb["alpha"])], axis = 1)
bench["excess_per_year"] = (bench["eb_ratio"] - 1) * bench["expected"] / 8 # shrunk excess fatal crashes a year
print(f"alpha = {eb['alpha']:.2f} -> SD of the true township ratio = {eb['sd_true_ratio']:.2f}; LR vs Poisson = {eb['lr_vs_poisson']:.0f}, p = {eb['p']:.1e}")

plt.figure(figsize = (5.5, 5))
plt.scatter(bench["obs_div_exp"], bench["eb_ratio"], c = np.log10(bench["expected"]), s = 14, cmap = "viridis")
plt.colorbar(label = "log10 expected fatal crashes")
plt.plot([0, 3], [0, 3], "--", color = "grey")
plt.axhline(1, color = "black", lw = 0.8)
plt.xlabel("raw observed / expected")
plt.ylabel("empirical-Bayes ratio")
plt.title("Shrinkage: small townships move towards 1")
save_fig("q2_shrinkage")
''')

md(r'''
### 5.4 the priority list
''')

code(r'''
priority = bench[bench["prob_excess"] >= 0.95].sort_values("excess_per_year", ascending = False).reset_index(drop = True)
priority.index = priority.index + 1 # rank 1, 2, ...
print(f"priority townships (P(theta > 1) >= 0.95): {len(priority)}; excess {priority['excess_per_year'].sum():.1f} fatal crashes a year "
      f"of {bench['observed'].sum() / 8:.0f} nationally")
print(f"clearly below the national level (P <= 0.05): {(bench['prob_excess'] <= 0.05).sum()}")
print("dominant excess type:", priority["dominant_excess_type"].value_counts().to_dict())
print("by county:", priority["COUNTYNAME"].value_counts().head(6).to_dict())
show = ["COUNTYNAME", "TOWNNAME", "TOWNENG", "observed", "expected", "obs_div_exp", "eb_ratio", "eb_low", "eb_high", "prob_excess", "excess_per_year", "dominant_excess_type"]
priority.head(20)[show].round(3)
''')

md(r'''
### 5.5 robustness of the list

(a) **Recalibration**: E corrected within each national risk decile (removes the low-risk over-prediction), whole ranking redone. (b) **Two periods**: EB ratios estimated separately for 2018–2021 and 2022–2025.
''')

code(r'''
# (a) recalibrate p within deciles of predicted risk
order = np.argsort(p_bench, kind = "mergesort")
sorted_n = bgroups["crashes"].to_numpy(float)[order]
dec_sorted = np.minimum(((np.cumsum(sorted_n) - sorted_n / 2) / sorted_n.sum() * 10).astype(int), 9)
decile = np.empty(len(order), dtype = int)
decile[order] = dec_sorted
sums = pd.DataFrame({"o": bgroups["fatal"], "e": bgroups["crashes"] * p_bench, "d": decile}).groupby("d")[["o", "e"]].sum()
p_recal = p_bench * (sums["o"] / sums["e"]).to_numpy()[decile] # O/E correction factor of each row's decile
recal = observed_expected(bgroups, p_recal)
recal = pd.concat([recal, eb_posterior(recal["observed"], recal["expected"], fit_alpha(recal["observed"], recal["expected"])["alpha"])], axis = 1)
recal["excess_per_year"] = (recal["eb_ratio"] - 1) * recal["expected"] / 8
recal_priority = recal[recal["prob_excess"] >= 0.95].sort_values("excess_per_year", ascending = False)
top20 = set(priority.head(20)["towncode"])
print(f"(a) rank correlation main vs recalibrated: {stats.spearmanr(bench['eb_ratio'], recal['eb_ratio']).statistic:.3f}; "
      f"top-20 overlap {len(top20 & set(recal_priority.head(20)['towncode']))} of 20; priority {len(priority)} -> {len(recal_priority)}")

# (b) two periods
bgroups["period"] = np.where(bgroups["year"].astype(int) <= 2021, "2018-2021", "2022-2025")
by_period = observed_expected(bgroups, p_bench, by = ("towncode", "period"))
period_eb = {}
for period, part in by_period.groupby("period"):
    part = part.reset_index(drop = True)
    post_p = eb_posterior(part["observed"], part["expected"], fit_alpha(part["observed"], part["expected"])["alpha"])
    period_eb[period] = pd.Series(post_p["eb_ratio"].to_numpy(), index = part["towncode"])
both = pd.concat(period_eb, axis = 1).dropna()
print(f"(b) rank correlation 2018-2021 vs 2022-2025: {stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1]).statistic:.2f}; "
      f"top-20 above 1 in both periods: {(both.loc[list(top20)] > 1).all(axis = 1).sum()} of 20")
''')

md(r'''
### 5.6 spatial clustering: Moran's I and Getis–Ord Gi*

Neighbours = townships whose boundaries touch (20 m tolerance); islands are linked to their nearest township. Moran's I with a row-standardised W; Gi* with conditional permutation p-values (999) and Benjamini–Hochberg FDR 5%.
''')

code(r'''
polygons = towns.to_crs(3826).set_index("TOWNCODE").loc[bench["towncode"]].reset_index() # metres
geoms = polygons.geometry
W = np.zeros((len(geoms), len(geoms)))
buffered = geoms.buffer(20) # 20 m tolerance for small gaps between boundaries
for i in range(len(geoms)):
    W[i, np.where(buffered.intersects(geoms.iloc[i]))[0]] = 1
np.fill_diagonal(W, 0)
for i in np.where(W.sum(axis = 1) == 0)[0]: # islands: link to the nearest township
    dist = geoms.distance(geoms.iloc[i]).to_numpy().copy()
    dist[i] = np.inf
    W[i, np.argmin(dist)] = W[np.argmin(dist), i] = 1

def morans_i(x, W):
    """Global Moran's I with a row-standardised weight matrix."""
    z = np.asarray(x, float) - np.mean(x)
    return float(z @ (W / W.sum(axis = 1, keepdims = True)) @ z / (z @ z))

# H0: no spatial autocorrelation (values randomly placed)   vs   H1: similar values cluster
x = bench["eb_ratio"].to_numpy()
rng = np.random.default_rng(SEED)
moran_obs = morans_i(x, W)
moran_perm = np.array([morans_i(rng.permutation(x), W) for _ in range(999)])
moran_p = (np.sum(moran_perm >= moran_obs) + 1) / 1000
print(f"Moran's I = {moran_obs:.3f} (random: {-1 / (len(x) - 1):.3f}, permutation mean {moran_perm.mean():.3f}, SD {moran_perm.std():.3f}), p = {moran_p:.3f}")

# Getis-Ord Gi*: the window includes the township itself
Ws = W.copy()
np.fill_diagonal(Ws, 1)
size, wsum = Ws.sum(axis = 1), Ws @ x
n = len(x)
gi_z = (wsum - x.mean() * size) / (x.std() * np.sqrt((n * size - size ** 2) / (n - 1)))
gi_p = np.empty(n)
rng = np.random.default_rng(SEED) # own seeded generator for the Gi* permutations
for i in range(n): # conditional permutation: keep township i, draw its neighbours at random
    others = np.delete(x, i)
    draws = np.array([rng.choice(others, size = int(size[i]) - 1, replace = False).sum() for _ in range(999)]) + x[i]
    gi_p[i] = ((np.sum(draws >= wsum[i]) if wsum[i] >= x.mean() * size[i] else np.sum(draws <= wsum[i])) + 1) / 1000

# Benjamini-Hochberg: largest k with p_(k) <= k/m * q
# (with 999 permutations the smallest possible p is 1/1000, so at least 8 townships must reach it)
order = np.argsort(gi_p)
passed = gi_p[order] <= np.arange(1, n + 1) / n * 0.05
significant = np.zeros(n, dtype = bool)
if passed.any():
    significant[order[: np.where(passed)[0].max() + 1]] = True
bench["gi_star_z"], bench["gi_p"] = gi_z, gi_p
bench["hotspot"], bench["coldspot"] = significant & (gi_z > 0), significant & (gi_z < 0)
print(f"hotspots: {bench['hotspot'].sum()}, coldspots: {bench['coldspot'].sum()} (FDR 5%)")
print("hotspot townships:", bench.loc[bench["hotspot"], "TOWNNAME"].tolist())

priority = priority.merge(bench[["towncode", "hotspot"]], on = "towncode", how = "left")
priority.index = priority.index + 1
bench["posterior_shape"], bench["posterior_rate"] = bench["observed"] + eb["alpha"], bench["expected"] + eb["alpha"] # used in Part 8
save_table(priority, "q2_priority_townships", index = True)
save_table(bench, "q2_township_benchmark")

gdf = polygons.copy()
gdf["eb_ratio"] = bench["eb_ratio"].to_numpy()
ax = gdf.plot(column = "eb_ratio", cmap = "RdBu_r", vmin = 0.3, vmax = 1.7, figsize = (6, 8), legend = True,
              legend_kwds = {"label": "empirical-Bayes ratio", "shrink": 0.6})
gdf[bench["hotspot"].to_numpy()].boundary.plot(ax = ax, color = "black", lw = 1.2)
ax.set_xlim(150000, 360000); ax.set_ylim(2410000, 2800000) # main island (Kinmen and Matsu are in the tables)
ax.set_axis_off()
ax.set_title("Fatal crashes vs expected by township, 2018-2025\n(outlined = Gi* hotspot)")
save_fig("q2_map_eb_ratio")
del polygons, gdf, W, Ws; gc.collect()
''')

md(r'''
**Result of Part 5.** About **95 townships** are clearly worse than their crash mix predicts, with about **164 excess fatal crashes a year** (≈ 10% of the national total), mainly motorcycle and single-vehicle crashes in peri-urban and rural townships of the west and south. The list is stable under recalibration and across periods, and the excess clusters in space (Moran's I ≈ 0.34).
''')
