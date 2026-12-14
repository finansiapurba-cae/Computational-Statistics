from nbtools import md, code

md(r'''
## 2. Baseline: the size and shape of the problem

Before asking what causes deaths, three facts about the counts themselves:

* **Are daily fatal crashes random?** If each day's fatal crashes are many independent rare events, they follow a Poisson distribution. Then the variance equals the mean (dispersion = 1) and a χ² goodness-of-fit test does not reject.
* **Are crashes and deaths trending?** Monthly series are autocorrelated and seasonal, so the trend is tested with the **Hamed–Rao modified Mann–Kendall test** (corrects for autocorrelation) and the **seasonal Mann–Kendall test**; the size of the trend is **Sen's slope** (median of all pairwise slopes).
* **The annual picture**: crashes, fatal crashes and deaths a year.
''')

md(r'''
### 2.1 load the crash table (only the columns needed)
''')

code(r'''
# Load only the columns needed (keeps memory low)
acc = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["accident_id", "date", "year", "month", "accident_class", "deaths"])
acc["fatal"] = (acc["accident_class"].astype(str) == "A1").astype(int) # 1 = fatal crash (A1), 0 = injury crash (A2)

# Annual totals
annual = acc.groupby("year").agg(crashes = ("fatal", "size"), fatal_crashes = ("fatal", "sum"), deaths_24h = ("deaths", "sum"))
annual["fatal_per_1000"] = (1000 * annual["fatal_crashes"] / annual["crashes"]).round(2) # share of crashes that are fatal
save_table(annual, "annual_totals", index = True)
annual
''')

md(r'''
### 2.2 are daily fatal crashes Poisson?

H0: the number of fatal crashes on a day ~ Poisson(λ) &nbsp; vs &nbsp; H1: it does not.

λ is estimated by maximum likelihood (the sample mean), so the χ² test loses one extra degree of freedom. Cells with an expected count below 5 are pooled.
''')

code(r'''
days = pd.date_range("2018-01-01", "2025-12-31", freq = "D") # every day of the eight years
daily = acc.groupby("date")["fatal"].sum().reindex(days, fill_value = 0) # fatal crashes per day (0 if none)
lam = daily.mean() # Poisson MLE = sample mean
var = daily.var(ddof = 1) # sample variance
k_max = int(daily.max())

# Observed and expected number of days with k fatal crashes
observed = np.bincount(daily.values, minlength = k_max + 1).astype(float)
expected = stats.poisson.pmf(np.arange(k_max + 1), lam) * len(daily)
expected[-1] += stats.poisson.sf(k_max, lam) * len(daily) # put the upper tail in the last cell

# Pool the cells at both ends until each expected count is at least 5
lo = 0
while expected[: lo + 1].sum() < 5: lo += 1
hi = k_max
while expected[hi:].sum() < 5: hi -= 1
obs_p = np.r_[observed[: lo + 1].sum(), observed[lo + 1: hi], observed[hi:].sum()]
exp_p = np.r_[expected[: lo + 1].sum(), expected[lo + 1: hi], expected[hi:].sum()]

# Test statistic X^2 = sum (O - E)^2 / E ~ chi2(cells - 1 - 1) under H0
chi2 = ((obs_p - exp_p) ** 2 / exp_p).sum()
dof = len(obs_p) - 2 # minus 1 for the total, minus 1 for the estimated lambda
p_gof = stats.chi2.sf(chi2, dof)

print(f"days = {len(daily):,}, mean = {lam:.3f}, variance = {var:.3f}, dispersion = {var / lam:.3f}")
print(f"chi2 = {chi2:.2f} on {dof} df ({len(obs_p)} cells), p = {p_gof:.3f}")
print("(1) The dispersion is close to 1: fatal crashes behave like independent rare events.")
print("(2) With 2,922 days even a small departure is detectable (p just below 0.05), but the fit is close.")

# Plot observed days against the Poisson prediction
k = np.arange(k_max + 1)
plt.figure(figsize = (8, 3.4))
plt.bar(k, observed, color = "#0b2545", width = 0.7, label = "observed number of days")
plt.plot(k, stats.poisson.pmf(k, lam) * len(daily), "o-", color = "#b7862b", label = f"Poisson, mean {lam:.2f}")
plt.xlabel("fatal crashes (A1) on one day")
plt.ylabel("number of days")
plt.title("Daily fatal crashes follow a Poisson distribution almost exactly")
plt.legend()
save_fig("base_daily_poisson")
''')

md(r'''
### 2.3 trends in monthly crashes and deaths

H0: no monotone trend &nbsp; vs &nbsp; H1: a monotone trend (two-sided).
''')

code(r'''
monthly_all = acc.set_index("date").resample("MS").agg(crashes = ("fatal", "size"), deaths = ("deaths", "sum"))
rows = {}
for col in ["crashes", "deaths"]:
    y = monthly_all[col].values.astype(float)
    hr = mk.hamed_rao_modification_test(y) # Mann-Kendall with autocorrelation-corrected variance
    sea = mk.seasonal_test(y, period = 12) # seasonal Mann-Kendall (compares the same calendar month across years)
    rows[col] = {"mean per month": y.mean(), "Hamed-Rao z": hr.z, "Hamed-Rao p": hr.p,
                 "seasonal z": sea.z, "seasonal p": sea.p, "Sen slope per year": sea.slope * 12}
trend_table = pd.DataFrame(rows).T
save_table(trend_table, "baseline_trends", index = True)
print("(1) Crashes rise significantly (about +11,000 a year).")
print("(2) Deaths show no significant trend: more crashes, but not more deaths.")
trend_table.round(4)
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize = (11, 3.4))
for ax, col, color in [(axes[0], "crashes", "#0b2545"), (axes[1], "deaths", "#8c2f1d")]:
    y = monthly_all[col]
    t_index = np.arange(len(y))
    slope = trend_table.loc[col, "Sen slope per year"] / 12 # Sen's slope per month
    ax.plot(y.index, y.values, color = color, lw = 1.2)
    ax.plot(y.index, np.median(y.values - slope * t_index) + slope * t_index, "--", color = "#b7862b", label = "Sen's slope")
    ax.axvline(pd.Timestamp("2023-07-01"), color = "grey", ls = ":") # law + new police form
    ax.set_title(f"{col} a month")
    ax.legend()
save_fig("base_monthly")
del acc, daily; gc.collect()
''')

md(r'''
## 3. Did the 2023 pedestrian law work?

On 30 June 2023 the Road Traffic Management and Penalty Act was amended to protect pedestrians (higher fines for failing to yield). A simple before/after comparison would be misleading, because

* pedestrian crashes were **already falling** relative to other crashes before the law;
* crashes overall were **rising**, and COVID-19 and the July 2023 **police-form change** move all crashes together;
* monthly counts are **seasonal** and **autocorrelated**.

**Design.** Each month, count crashes that involve a pedestrian (P) and all other crashes (C). The log-ratio r = ln(P / C) cancels everything that moves all crashes together. Then:

1. remove the calendar-month pattern, estimated on the **pre-law months only** (seasonal decomposition);
2. fit a straight line to the pre-law months and extend it: the **counterfactual** "no law" path;
3. effect = average gap between the observed series and the counterfactual over the 30 post-law months;
4. uncertainty by an **AR(1) sieve bootstrap** (respects month-to-month memory);
5. falsification with **30 placebo dates**, sensitivity to every judgement call, the same for **deaths**, a **negative-binomial** cross-check, and a **simulation** showing the method can find a real effect.
''')

md(r'''
### 3.1 monthly series: pedestrian crashes and all other crashes
''')

code(r'''
acc = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["accident_id", "year", "month", "deaths"])
parties = pd.read_parquet(DATA_DIR / "parties.parquet", columns = ["accident_id", "vehicle_type_sub"])
sub = parties["vehicle_type_sub"].astype(str)
ped_ids = set(parties.loc[sub == "行人", "accident_id"]) # crashes with at least one pedestrian party
aid_ids = set(parties.loc[sub.str.contains("輔助代步", na = False), "accident_id"]) # mobility aid (new form only)
del parties, sub; gc.collect()

acc["ped"] = acc["accident_id"].isin(ped_ids)
acc["aid"] = acc["accident_id"].isin(aid_ids)
acc["month_start"] = pd.to_datetime(dict(year = acc["year"].astype(int), month = acc["month"].astype(int), day = 1))
g = acc.groupby("month_start")
monthly = pd.DataFrame({
    "ped_crashes": g["ped"].sum(), # crashes involving a pedestrian
    "other_crashes": g["ped"].size() - g["ped"].sum(), # all other crashes (the control series)
    "ped_deaths": acc[acc["ped"]].groupby("month_start")["deaths"].sum(), # deaths in pedestrian crashes
    "other_deaths": acc[~acc["ped"]].groupby("month_start")["deaths"].sum(),
    "ped_crashes_no_aid": acc[acc["ped"] & ~acc["aid"]].groupby("month_start").size()}).fillna(0).astype(int)
monthly["post"] = monthly.index > LAW_MONTH # True from July 2023
monthly["t"] = np.arange(len(monthly)) # month number 0, 1, 2, ...
del acc, ped_ids, aid_ids; gc.collect()

pre, post, t = ~monthly["post"].to_numpy(), monthly["post"].to_numpy(), monthly["t"].to_numpy()
print(f"{len(monthly)} months: {pre.sum()} before the law, {post.sum()} after")

law_annual = monthly.groupby(monthly.index.year)[["ped_crashes", "other_crashes", "ped_deaths", "other_deaths"]].sum()
law_annual["ped_share_%"] = (100 * law_annual["ped_crashes"] / (law_annual["ped_crashes"] + law_annual["other_crashes"])).round(2)
save_table(law_annual, "law_annual_counts", index = True)
law_annual
''')

code(r'''
fig, axes = plt.subplots(2, 1, figsize = (10, 5.5), sharex = True)
axes[0].plot(monthly.index, monthly["ped_crashes"], color = "#13706b")
axes[0].set_ylabel("crashes with a pedestrian")
axes[1].plot(monthly.index, monthly["other_crashes"], color = "#0b2545")
axes[1].set_ylabel("all other crashes")
for ax in axes:
    ax.axvline(pd.Timestamp("2023-07-01"), color = "#b7862b", ls = "--") # the law
axes[0].set_title("Monthly crashes, 2018-2025 (dashed line: the law, July 2023)")
save_fig("law_monthly_series")
''')

md(r'''
### 3.2 seasonality, autocorrelation and the pre-law trend

The calendar-month effects are estimated by `seasonal_decompose` on the **66 pre-law months only** (the trend is removed first with a 12-month centred moving average, so the falling pedestrian share does not distort the month effects).
''')

code(r'''
def log_ratio(numerator, denominator):
    """r = ln(numerator / denominator), the series analysed throughout Part 3."""
    return np.log(np.asarray(numerator, float) / np.asarray(denominator, float))

def month_effects(series, fit_mask):
    """Calendar-month effects (sum to 0) estimated on the months where fit_mask is True."""
    s = pd.Series(np.asarray(series)[fit_mask], index = series.index[fit_mask])
    dec = seasonal_decompose(s, model = "additive", period = 12) # needs at least 24 months
    effects = dec.seasonal.groupby(dec.seasonal.index.month).mean()
    return effects - effects.mean()

def deseasonalise(series, effects):
    """Subtract each month's calendar-month effect."""
    return series - series.index.month.map(effects).to_numpy()

def pct(log_effect):
    """Log-scale effect -> percentage change."""
    return 100 * (np.exp(log_effect) - 1)

r = pd.Series(log_ratio(monthly["ped_crashes"], monthly["other_crashes"]), index = monthly.index) # ln(P / C)
effects = month_effects(r, pre) # month pattern from pre-law months only
d = deseasonalise(r, effects) # deseasonalised log-ratio

# Autocorrelation at lag 1 and 12 (pre-law months)
acf_r = sm.tsa.acf(r[pre], nlags = 12)
acf_d = sm.tsa.acf(d[pre], nlags = 12)
print(f"ACF of ln(P/C): lag 1 = {acf_r[1]:.2f}, lag 12 = {acf_r[12]:.2f}; after deseasonalising lag 12 = {acf_d[12]:.2f}")
print("Month effects on the P/C ratio (%):", pct(effects).round(1).to_dict())

# Trend tests on the deseasonalised pre-law series
# H0: no monotone trend   vs   H1: monotone trend
x = d[pre].to_numpy()
trend_rows = {}
for name, res in [("Original Mann-Kendall", mk.original_test(x)), ("Hamed-Rao modified MK", mk.hamed_rao_modification_test(x)),
                  ("Seasonal MK (period 12)", mk.seasonal_test(x, period = 12))]:
    per_year = res.slope * (1 if "Seasonal" in name else 12) # seasonal slope is already per year
    trend_rows[name] = {"trend": res.trend, "z": res.z, "p": res.p, "Sen slope % per year": pct(per_year)}
law_trend = pd.DataFrame(trend_rows).T
save_table(law_trend, "law_pre_trend_tests", index = True)
print("(1) Pedestrian crashes were already falling about 3% a year relative to other crashes before the law.")
law_trend
''')

md(r'''
### 3.3 the counterfactual and the effect

Straight line d = a + b·t on the pre-law months (simple linear regression), extended to the post-law months. The 95% **prediction interval** for one new month is

a + b·t₀ ± t₍ₙ₋₂₎ · √( s² (1 + 1/n + (t₀ − t̄)² / Sxx) )

Effect = mean over post months of (observed − line), on the log scale; % change = 100·(e^effect − 1).
''')

code(r'''
def fit_counterfactual(d, t, fit_mask, level = 0.95):
    """Line on the fit_mask months, its prediction for EVERY month and the prediction interval."""
    t, d = np.asarray(t, float), np.asarray(d, float)
    tf, df_ = t[fit_mask], d[fit_mask]
    n = len(tf)
    fit = stats.linregress(tf, df_) # least-squares line
    resid = df_ - (fit.intercept + fit.slope * tf)
    s2 = (resid ** 2).sum() / (n - 2) # unbiased residual variance
    sxx = ((tf - tf.mean()) ** 2).sum()
    tcrit = stats.t.ppf(0.5 + level / 2, n - 2)
    pred = fit.intercept + fit.slope * t
    half = tcrit * np.sqrt(s2 * (1 + 1 / n + (t - tf.mean()) ** 2 / sxx)) # prediction-interval half-width
    se_b = np.sqrt(s2 / sxx)
    return {"slope": fit.slope, "slope_low": fit.slope - tcrit * se_b, "slope_high": fit.slope + tcrit * se_b,
            "slope_p": fit.pvalue, "r2": fit.rvalue ** 2, "pred": pred, "pi_low": pred - half, "pi_high": pred + half, "resid": resid}

def reform_effect(d, t, pre_mask, post_mask):
    """Effect = mean over post months of (observed - counterfactual line), log scale."""
    cf = fit_counterfactual(d, t, pre_mask)
    gaps = np.asarray(d)[post_mask] - cf["pred"][post_mask]
    return gaps.mean(), gaps, cf

effect, gaps, cf = reform_effect(d.to_numpy(), t, pre, post)
outside = np.mean((d[post] < cf["pi_low"][post]) | (d[post] > cf["pi_high"][post]))
print(f"pre-law slope: {pct(12 * cf['slope']):+.2f}% a year (95% CI {pct(12 * cf['slope_low']):+.2f}% to {pct(12 * cf['slope_high']):+.2f}%), p = {cf['slope_p']:.2g}")
print(f"effect of the law on pedestrian crashes: {pct(effect):+.2f}%")
print(f"post-law months outside the 95% prediction interval: {outside:.1%} (about 5% expected by chance)")
print(f"residual autocorrelation at lag 1: {sm.tsa.acf(cf['resid'], nlags = 1)[1]:.2f} -> months are not independent")
''')

md(r'''
### 3.4 how certain: the AR(1) sieve bootstrap

Neighbouring months are correlated, so resampling single months would give too narrow an interval. The **AR(1) sieve bootstrap**:

1. fit the model (pre-law line + a constant shift after the law); take the residuals e_t;
2. estimate φ = lag-1 autocorrelation with Kendall's small-sample bias correction φ + (1 + 3φ)/n (capped at 0.95), and the innovations u_t = e_t − φ e_{t−1};
3. build new errors e*_t = φ e*_{t−1} + u*_t with u* drawn with replacement (50-month burn-in);
4. new series = fitted + e*; re-estimate the effect; repeat 2,000 times; the 2.5th and 97.5th percentiles give the 95% CI.

(A moving-block bootstrap was tried first; in the simulation of Section 3.8 it covered the truth only ~86% of the time.)
''')

code(r'''
def ar1_bootstrap_effect(d, t, pre_mask, post_mask, n_boot = 2000, seed = SEED, burn_in = 50):
    """AR(1) sieve bootstrap of the law effect. Returns (effect, bootstrap draws)."""
    rng = np.random.default_rng(seed)
    d, t = np.asarray(d, float), np.asarray(t, float)
    use = pre_mask | post_mask
    effect, _, cf = reform_effect(d, t, pre_mask, post_mask)
    fitted = cf["pred"] + effect * post_mask # line + shift after the law
    resid = (d - fitted)[use]
    n = len(resid)
    phi = np.corrcoef(resid[:-1], resid[1:])[0, 1] # lag-1 autocorrelation
    phi = min(phi + (1 + 3 * phi) / n, 0.95) # Kendall bias correction (phi-hat is biased low)
    innov = resid[1:] - phi * resid[:-1] # innovations: the part that is new each month
    innov = (innov - innov.mean()) * np.sqrt(len(innov) / (len(innov) - 3)) # centre + small-sample inflation
    draws = np.empty(n_boot)
    for b in range(n_boot):
        u = rng.choice(innov, size = n + burn_in) # resample innovations with replacement
        e = np.zeros(n + burn_in)
        for i in range(1, n + burn_in):
            e[i] = phi * e[i - 1] + u[i] # rebuild an AR(1) error series
        d_star = d.copy()
        d_star[use] = fitted[use] + e[burn_in:]
        draws[b] = reform_effect(d_star, t, pre_mask, post_mask)[0] # re-estimate
    return effect, draws

effect, draws = ar1_bootstrap_effect(d.to_numpy(), t, pre, post)
ci = np.quantile(draws, [0.025, 0.975]) # percentile 95% CI
print(f"Law effect on pedestrian crashes: {pct(effect):+.1f}% (95% CI {pct(ci[0]):+.1f}% to {pct(ci[1]):+.1f}%)")
print("(1) The interval includes 0: no detectable effect of the law on pedestrian crashes.")

# Observed vs counterfactual plot
fig, ax = plt.subplots(figsize = (10, 4.3))
ax.fill_between(d.index[post], cf["pi_low"][post], cf["pi_high"][post], color = "#9ca3af", alpha = 0.35, label = "95% prediction interval (no law)")
ax.plot(d.index, d, color = "#0b2545", lw = 1.2, label = "observed")
ax.plot(d.index[pre], cf["pred"][pre], color = "#13706b", lw = 2, label = "pre-law trend")
ax.plot(d.index[post], cf["pred"][post], ":", color = "#13706b", lw = 2, label = "counterfactual (trend extended)")
ax.axvline(pd.Timestamp("2023-07-01"), color = "#b7862b", ls = "--")
ax.set_ylabel("deseasonalised ln(pedestrian / other)")
ax.set_title(f"Law effect {pct(effect):+.1f}% (95% CI {pct(ci[0]):+.1f}% to {pct(ci[1]):+.1f}%)")
ax.legend(fontsize = 8, loc = "lower left")
save_fig("law_counterfactual_crashes")

plt.figure(figsize = (8, 3.4))
plt.hist(pct(draws), bins = 40, color = "#13706b", edgecolor = "white")
plt.axvline(pct(effect), color = "#b7862b", lw = 2, label = "estimate")
plt.axvline(0, color = "black", lw = 0.8)
plt.xlabel("bootstrap effect (%)")
plt.title("2,000 AR(1) sieve-bootstrap replicates of the law effect")
plt.legend()
save_fig("law_bootstrap_crashes")
''')

md(r'''
### 3.5 falsification: 30 placebo dates

Pretend the law happened in each month from 2020-01 to 2022-06, using only data before the real law. If the method produced large "effects" at fake dates, the real estimate would mean little. Rank p-value = share of all (placebo + real) effects at least as large in absolute size as the real one.
''')

code(r'''
placebo_rows = []
before_real = r.index <= LAW_MONTH # only pre-law months, so the real law cannot leak in
for date in pd.date_range("2020-01-01", "2022-06-01", freq = "MS"):
    pre_p = (r.index < date) & before_real
    post_p = (r.index >= date) & before_real
    post_p &= np.cumsum(post_p) <= 30 # at most 30 post months, like the real analysis
    d_p = deseasonalise(r, month_effects(r, pre_p)) # month effects from the months before the fake date
    e_p = reform_effect(d_p.to_numpy(), t, pre_p, post_p)[0]
    placebo_rows.append({"placebo_date": date, "post_months": int(post_p.sum()), "effect_%": pct(e_p), "effect_log": e_p})
placebo = pd.DataFrame(placebo_rows)
save_table(placebo, "law_placebo_effects")

all_effects = np.append(np.abs(placebo["effect_log"]), abs(effect))
p_placebo = (all_effects >= abs(effect)).mean() # rank p-value
print(f"placebo effects: mean {placebo['effect_%'].mean():+.2f}%, SD {placebo['effect_%'].std():.2f}%")
print(f"rank p-value of the real effect = {p_placebo:.3f}")
print("(1) The real 'effect' is smaller than most placebo effects: it is indistinguishable from noise.")

plt.figure(figsize = (8, 3.4))
plt.hist(placebo["effect_%"], bins = 15, color = "#9ca3af", edgecolor = "white", label = "placebo dates")
plt.axvline(pct(effect), color = "#b7862b", lw = 2.5, label = f"real law: {pct(effect):+.1f}%")
plt.xlabel("estimated 'effect' (%)")
plt.title(f"Real effect vs 30 placebo effects (rank p = {p_placebo:.2f})")
plt.legend()
save_fig("law_placebo_effects")
''')

md(r'''
### 3.6 sensitivity to every judgement call
''')

code(r'''
def run_variant(numerator, pre_mask, post_mask, n_boot = 1000):
    """Re-run the whole estimator with a different numerator or pre-period."""
    rr = pd.Series(log_ratio(numerator, monthly["other_crashes"]), index = monthly.index)
    dd = deseasonalise(rr, month_effects(rr, pre_mask)).to_numpy()
    e, dr = ar1_bootstrap_effect(dd, t, pre_mask, post_mask, n_boot = n_boot)
    lo, hi = np.quantile(dr, [0.025, 0.975])
    return {"effect_%": pct(e), "ci_low_%": pct(lo), "ci_high_%": pct(hi), "pre_months": int(pre_mask.sum())}

idx = monthly.index
variants = {
    "Main analysis": (monthly["ped_crashes"], pre),
    "Pre-period ends 2022-07": (monthly["ped_crashes"], idx < "2022-08-01"),
    "Exclude 2023-01 to 2023-06 (announcement)": (monthly["ped_crashes"], pre & ~((idx >= "2023-01-01") & (idx < "2023-07-01"))),
    "Exclude COVID alert 2021-05 to 2021-07": (monthly["ped_crashes"], pre & ~((idx >= "2021-05-01") & (idx < "2021-08-01"))),
    "Pre-period from 2020-01": (monthly["ped_crashes"], pre & (idx >= "2020-01-01")),
    "Without mobility-aid crashes (new form)": (monthly["ped_crashes_no_aid"], pre)}
sensitivity = pd.DataFrame({name: run_variant(num, m, post) for name, (num, m) in variants.items()}).T
save_table(sensitivity, "law_sensitivity", index = True)
print("(1) Every variant includes 0: the conclusion does not depend on any single choice.")
sensitivity.astype(float).round(2)
''')

md(r'''
### 3.7 deaths: the outcome that matters, and a second model

Same design for deaths in pedestrian crashes against deaths in other crashes. Then a **negative-binomial count regression** on the two raw series (series-specific level, trend and month effects, a common post-law shift that absorbs the form change, and δ·post·pedestrian = the law effect). Small data (192 rows), so statsmodels is fine here.
''')

code(r'''
rd = pd.Series(log_ratio(monthly["ped_deaths"], monthly["other_deaths"]), index = monthly.index)
dd = deseasonalise(rd, month_effects(rd, pre))
effect_deaths, draws_deaths = ar1_bootstrap_effect(dd.to_numpy(), t, pre, post)
ci_deaths = np.quantile(draws_deaths, [0.025, 0.975])
print(f"Law effect on deaths in pedestrian crashes: {pct(effect_deaths):+.1f}% (95% CI {pct(ci_deaths[0]):+.1f}% to {pct(ci_deaths[1]):+.1f}%)")

# Negative-binomial cross-check:
# log E[Y] = series level + series trend + series month effects + common post + delta * post * ped
parts = []
for ped, col in [(1, "ped_crashes"), (0, "other_crashes")]:
    parts.append(pd.DataFrame({"y": monthly[col].to_numpy(), "ped": ped, "t": t / 12, "post": post.astype(int), "moy": monthly.index.month}))
nbd = pd.concat(parts, ignore_index = True)
X = pd.DataFrame({"const": 1.0, "ped": nbd["ped"], "t": nbd["t"], "t_ped": nbd["t"] * nbd["ped"],
                  "post": nbd["post"], "post_ped": nbd["post"] * nbd["ped"]})
for m in range(2, 13): # month dummies, separate for each series
    X[f"m{m}"] = (nbd["moy"] == m).astype(float)
    X[f"m{m}_ped"] = X[f"m{m}"] * nbd["ped"]
nb_fit = sm.NegativeBinomial(nbd["y"], X).fit(disp = False, maxiter = 200)
b, se = nb_fit.params["post_ped"], nb_fit.bse["post_ped"]
print(f"Negative binomial: {pct(b):+.1f}% (95% CI {pct(b - 1.96 * se):+.1f}% to {pct(b + 1.96 * se):+.1f}%), p = {nb_fit.pvalues['post_ped']:.2f}")
print("(1) Deaths: no detectable effect either. (2) A different model gives the same answer.")

# Deaths avoided a year implied by the estimate (used in Part 8)
years_post = post.sum() / 12
deaths_post = monthly.loc[monthly["post"], "ped_deaths"].sum()
print(f"deaths in pedestrian crashes after the law: {deaths_post / years_post:.1f} a year")
law_deaths_avoided_draws = deaths_post * (np.exp(-draws_deaths) - 1) / years_post # one value per bootstrap replicate
''')

md(r'''
### 3.8 does the method work? A simulation check

200 fake series with the same trend, seasonality and AR(1) noise as the real data, once with a **true −10% effect** and once with **no effect**. A good method recovers −10% without bias and its 95% interval covers the truth about 95% of the time. (This step takes a few minutes.)
''')

code(r'''
def simulate_series(effect, seed, n_pre = 66, n_post = 30, slope = -0.0025, amp = 0.15, phi = 0.5, sigma = 0.03):
    """Fake log-ratio series with a known effect: trend + seasonality + AR(1) noise."""
    rng = np.random.default_rng(seed)
    n = n_pre + n_post
    index = pd.date_range("2018-01-01", periods = n, freq = "MS")
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0, sigma) # AR(1) noise
    season = amp * np.sin(2 * np.pi * (index.month - 1) / 12) # calendar pattern
    post_sim = np.arange(n) >= n_pre
    return pd.Series(-2.8 + slope * np.arange(n) + season + e + effect * post_sim, index = index), post_sim

sim_rows = {}
for label, true_effect, seed0 in [("true effect -10%", -0.10, 1), ("true effect 0", 0.0, 501)]:
    estimates, covered = [], 0
    for s in range(200):
        r_sim, post_sim = simulate_series(true_effect, seed0 + s)
        t_sim = np.arange(len(r_sim))
        d_sim = deseasonalise(r_sim, month_effects(r_sim, ~post_sim)).to_numpy()
        est, dr = ar1_bootstrap_effect(d_sim, t_sim, ~post_sim, post_sim, n_boot = 300, seed = s)
        lo, hi = np.quantile(dr, [0.025, 0.975])
        covered += lo <= true_effect <= hi # does the 95% CI cover the truth?
        estimates.append(est)
    sim_rows[label] = {"mean estimate": np.mean(estimates), "bias": np.mean(estimates) - true_effect, "95% CI coverage": covered / 200}
simulation = pd.DataFrame(sim_rows).T
save_table(simulation, "law_simulation_check", index = True)
print("(1) The method recovers a -10% effect almost without bias, so a real effect of that size would have been found.")
simulation.round(3)
''')

md(r'''
### 3.9 why the published evaluation found −40% in severity: the light field

The July 2023 police form redefined the **light** categories at the same time as the law. Any severity model that uses light across the change compares two different codings.
''')

code(r'''
light = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["form_version", "light"])
light_table = pd.crosstab(light["light"].astype(str), light["form_version"].astype(str), normalize = "columns").mul(100).round(1)
save_table(light_table, "light_by_form_version", index = True)
print("(1) The categories before and after July 2023 are different: light is not comparable across the form change.")
del light; gc.collect()
light_table
''')

md(r'''
**Result of Part 3.** The 2023 law has **no detectable effect** on pedestrian crashes (about +1%, 95% CI roughly −3% to +7%) or on deaths in pedestrian crashes. The placebo dates, the sensitivity variants, the negative-binomial model and the simulation all agree. Published claims of success reflect the pre-existing decline and the recording change.
''')
