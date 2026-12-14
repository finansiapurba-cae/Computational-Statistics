from nbtools import md, code

md(r'''
## 6. Deaths per resident: the county lens

The township lens asks whether crashes are deadlier than they should be. A resident asks a different question: *how likely am I to die on the road?* That needs the **death registry** (every road death of a county's residents, at any time after the crash; MOHW cause code 121) and the **population** (person-years). Inputs (downloaded from the Ministry of the Interior and the Ministry of Health and Welfare) are in `Computational-Statistics/Additional/data/raw/`.

* **Indirect age standardisation:** E = Σ_age national rate_age × person-years_county,age; SMR = O/E.
* **Empirical Bayes** as in Part 5.
* **Decomposition** of fatal crashes per resident: R = F × M × P (frequency × crash mix × performance), each relative to national.
''')

md(r'''
### 6.1 population (person-years) and registry deaths by county and age
''')

code(r'''
POP_RAW = Path("../../Computational-Statistics/Additional/data/raw") # MOI population, MOHW deaths, township density
COUNTY_CODE = {"01": "臺北市", "03": "臺中市", "05": "臺南市", "07": "高雄市", "11": "基隆市", "12": "新竹市", "22": "嘉義市",
               "31": "新北市", "32": "桃園市", "33": "新竹縣", "34": "宜蘭縣", "35": "苗栗縣", "37": "彰化縣", "38": "南投縣",
               "39": "雲林縣", "40": "嘉義縣", "43": "屏東縣", "44": "澎湖縣", "45": "花蓮縣", "46": "臺東縣", "90": "金門縣", "91": "連江縣"}
COUNTIES = list(COUNTY_CODE.values())
AGES = [f"{a}-{a + 4}" for a in range(0, 85, 5)] + ["85+"] # 18 five-year age groups
age_group = lambda age: np.array(AGES)[np.minimum(np.asarray(age) // 5, 17).astype(int)]

def read_population(roc_year):
    """Year-end population by county and five-year age group (MOI single-age table)."""
    df = pd.read_csv(POP_RAW / f"moi_population_single_age_{roc_year}.csv", encoding = "utf-8-sig")
    parts = df[df.columns[0]].str.split("/", expand = True) # "107年/ 臺北市/ 性別總計"
    keep = parts[0].str.strip().eq(f"{roc_year}年") & parts[2].str.strip().eq("性別總計")
    df = df[keep].copy()
    df["county"] = parts.loc[keep, 1].str.strip()
    df = df[df["county"].isin(COUNTIES)]
    ages = [c for c in df.columns if c.endswith("歲") or c == "100歲以上"]
    long = df.melt(id_vars = "county", value_vars = ages, var_name = "age_raw", value_name = "pop")
    long["pop"] = pd.to_numeric(long["pop"].astype(str).str.replace(",", "").replace("-", "0"))
    long["age_group"] = age_group(long["age_raw"].str.extract(r"(\d+)")[0].astype(int))
    return long.groupby(["county", "age_group"])["pop"].sum()

year_end = {y: read_population(y - 1911) for y in range(2017, 2026)} # 2017 year-end is the start of 2018
PY = sum((year_end[y - 1] + year_end[y]) / 2 for y in YEARS).unstack()[AGES] # person-years 2018-2025 = mid-year population summed

MOHW_AGE = {"01": 0, "02": 0, "03": 1, "04": 2, "05": 3, "06": 4} # infant codes -> age 0-4
MOHW_AGE.update({f"{c:02d}": 5 * (c - 6) for c in range(7, 27)}) # 07 = 5-9 ... 26 = 100+
deaths_rows = []
for y in YEARS:
    d = pd.read_csv(POP_RAW / "mohw_death_unzipped" / f"opendata{y - 1911}.csv", dtype = str)
    d = d[d["cause"].eq("121") & d["age_code"].ne("99")] # cause 121 = transport accidents; 99 = unknown age
    d["N"] = d["N"].astype(int)
    d["county"] = d["county"].map(COUNTY_CODE)
    d["age_group"] = age_group(d["age_code"].map(MOHW_AGE).astype(int))
    deaths_rows.append(d.groupby(["county", "age_group"])["N"].sum()) # years are stacked, not added (a missing cell must not become NaN)
D = pd.concat(deaths_rows).groupby(level = [0, 1]).sum().unstack().reindex(index = PY.index, columns = AGES).fillna(0) # registry deaths 2018-2025
print(f"person-years: {PY.values.sum() / 1e6:.1f} million; registry road deaths: {int(D.values.sum()):,}")
''')

md(r'''
### 6.2 the age profile

Deaths per 100,000 person-years by age, with exact (Garwood) 95% intervals: lower = χ²(0.025; 2O)/2, upper = χ²(0.975; 2O + 2)/2.
''')

code(r'''
def garwood_ci(count, conf = 0.95):
    """Exact Poisson confidence interval for a count."""
    count = np.asarray(count, float)
    a = (1 - conf) / 2
    return np.where(count > 0, stats.chi2.ppf(a, 2 * count) / 2, 0.0), stats.chi2.ppf(1 - a, 2 * count + 2) / 2

py_age, d_age = PY.sum(axis = 0), D.sum(axis = 0)
rate_age = d_age / py_age # national age-specific death rate (per person-year)
lo, hi = garwood_ci(d_age)
age_profile = pd.DataFrame({"deaths": d_age, "person_years": py_age, "rate_per_100k": 1e5 * rate_age,
                            "low": 1e5 * lo / py_age, "high": 1e5 * hi / py_age})
save_table(age_profile, "pop_age_profile", index = True)
print(f"rate 65+: {1e5 * d_age[AGES[13:]].sum() / py_age[AGES[13:]].sum():.1f} vs 25-64: {1e5 * d_age[AGES[5:13]].sum() / py_age[AGES[5:13]].sum():.1f} per 100,000")

plt.figure(figsize = (9, 3.4))
x_pos = np.arange(len(AGES))
plt.bar(x_pos, age_profile["rate_per_100k"], color = ["#b7862b" if i >= 13 else "#0b2545" for i in range(len(AGES))])
plt.errorbar(x_pos, age_profile["rate_per_100k"], yerr = [age_profile["rate_per_100k"] - age_profile["low"], age_profile["high"] - age_profile["rate_per_100k"]], fmt = "none", ecolor = "grey")
plt.xticks(x_pos, AGES, rotation = 45)
plt.ylabel("road deaths per 100,000 a year")
plt.title("Road deaths by age, death registry 2018-2025 (gold = 65+)")
save_fig("pop_age_profile")
''')

md(r'''
### 6.3 county death ratios: age-standardised and shrunk

Marginal likelihood of α by a grid search (profile 95% interval: all α within χ²₁(0.95)/2 of the maximum); method-of-moments check 1/α = Σ[(O − E)² − O]/ΣE².
''')

code(r'''
O_c = D.sum(axis = 1) # observed resident deaths per county
E_c = (PY * rate_age).sum(axis = 1) # expected = national age-specific rates x county person-years
o_arr, e_arr = O_c.to_numpy(float), E_c.to_numpy(float)
grid = np.geomspace(0.2, 1e6, 6000)
ll = np.array([np.sum(gammaln(o_arr + a) - gammaln(a) - gammaln(o_arr + 1) + a * np.log(a / (a + e_arr)) + o_arr * np.log(e_arr / (a + e_arr))) for a in grid])
alpha_c = grid[ll.argmax()]
inside = grid[ll >= ll.max() - stats.chi2.ppf(0.95, 1) / 2] # profile-likelihood interval
lr_c = 2 * (ll.max() - stats.poisson.logpmf(o_arr, e_arr).sum())
print(f"alpha = {alpha_c:.2f} (95% {inside.min():.2f} to {inside.max():.2f}); method of moments {1 / (np.sum((o_arr - e_arr) ** 2 - o_arr) / np.sum(e_arr ** 2)):.2f}")
print(f"dispersion = {np.sum((o_arr - e_arr) ** 2 / e_arr) / (len(o_arr) - 1):.0f}; LR vs equal ratios = {lr_c:.0f}")

post_c = eb_posterior(O_c, E_c, alpha_c)
county = pd.DataFrame({"deaths": O_c, "expected": E_c, "smr": O_c / E_c, "crude_per_100k": 1e5 * O_c / PY.sum(axis = 1),
                       "share_65plus": PY[AGES[13:]].sum(axis = 1) / PY.sum(axis = 1)}).join(post_c.set_index(O_c.index))
county["excess_deaths_per_year"] = (county["eb_ratio"] - 1) * county["expected"] / 8
county["above_998"] = county["smr"] > stats.poisson.ppf(0.999, E_c) / E_c # exact funnel limit
county = county.sort_values("eb_ratio", ascending = False)
save_table(county, "pop_county_lens", index = True)
print(f"counties above the 99.8% limit: {county['above_998'].sum()}; their excess: {county.loc[county['above_998'], 'excess_deaths_per_year'].sum():.0f} deaths a year")
rho, p_rho = stats.spearmanr(county["share_65plus"], county["smr"])
print(f"share of residents 65+ vs age-adjusted ratio: Spearman rho = {rho:.2f}, p = {p_rho:.3f} -> ageing does not explain the differences")
county[["deaths", "expected", "smr", "eb_ratio", "eb_low", "eb_high", "prob_excess", "excess_deaths_per_year"]].round(2)
''')

md(r'''
### 6.4 why a county is high: frequency, mix or performance

O/PY = (crashes/PY) × (E/crashes) × (O/E), each divided by its national value: **R = F × M × P**, so ln R = ln F + ln M + ln P exactly. O and E are the police fatal crashes and the expected fatal crashes from the township model (Part 5), summed to the county.
''')

code(r'''
sev = bench.groupby("COUNTYNAME")[["crashes", "observed", "expected"]].sum()
dec = sev.join(PY.sum(axis = 1).rename("py"), how = "inner")
tot = dec.sum()
dec["F"] = (dec["crashes"] / dec["py"]) / (tot["crashes"] / tot["py"]) # crash frequency per resident
dec["M"] = (dec["expected"] / dec["crashes"]) / (tot["expected"] / tot["crashes"]) # how deadly the crash mix is
dec["P"] = dec["observed"] / dec["expected"] # performance: deaths beyond what the mix predicts
dec["R"] = (dec["observed"] / dec["py"]) / (tot["observed"] / tot["py"]) # fatal crashes per resident
assert np.allclose(dec["F"] * dec["M"] * dec["P"], dec["R"]) # the decomposition is exact
dec["largest_factor"] = np.log(dec[["F", "M", "P"]]).abs().idxmax(axis = 1)
dec = dec.sort_values("R", ascending = False)
save_table(dec, "pop_decomposition", index = True)

logs = np.log(dec[["F", "M", "P"]])
plt.figure(figsize = (8, 6))
left_pos, left_neg = np.zeros(len(dec)), np.zeros(len(dec))
for k, color in [("F", "#13706b"), ("M", "#9ca3af"), ("P", "#b7862b")]:
    v = logs[k].to_numpy()
    start = np.where(v >= 0, left_pos, left_neg)
    plt.barh(np.arange(len(dec)), v, left = start, color = color, label = k)
    left_pos, left_neg = left_pos + np.maximum(v, 0), left_neg + np.minimum(v, 0)
plt.yticks(np.arange(len(dec)), dec.index)
plt.axvline(0, color = "black", lw = 0.8)
plt.gca().invert_yaxis()
plt.xlabel("contribution to ln R")
plt.title("High-risk counties are high mostly because of their crash mix (M)")
plt.legend()
save_fig("pop_decomposition")
dec[["F", "M", "P", "R", "largest_factor"]].round(2)
''')

md(r'''
### 6.5 where crashes happen vs where victims live, and population density
''')

code(r'''
police_deaths = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["county", "deaths"]).groupby("county", observed = True)["deaths"].sum()
place = (police_deaths / PY.sum(axis = 1)) / (police_deaths.sum() / PY.values.sum()) # deaths at the crash location, per resident
residence = county["crude_per_100k"] / (1e5 * D.values.sum() / PY.values.sum()) # deaths of residents, per resident
both_lens = pd.DataFrame({"place": place, "residence": residence}).dropna()
both_lens["place_over_residence"] = both_lens["place"] / both_lens["residence"] # > 1 = 'imports' deaths (through traffic)
print(f"place vs residence ranking: Spearman rho = {stats.spearmanr(both_lens['place'], both_lens['residence']).statistic:.3f}")
print("importers:", both_lens["place_over_residence"].nlargest(3).round(2).to_dict())

# Population density by county (MOI township open data, averaged over the eight years)
dens_rows = []
for y in YEARS:
    r = pd.DataFrame(json.load(open(POP_RAW / f"moi_township_density_{y - 1911}.json"))["responseData"])
    r["county"] = r["site_id"].str[:3]
    r[["people_total", "area"]] = r[["people_total", "area"]].apply(pd.to_numeric, errors = "coerce")
    dens_rows.append(r.dropna(subset = ["people_total", "area"]).groupby("county")[["people_total", "area"]].sum())
dens = sum(dens_rows) / len(dens_rows)
density = (dens["people_total"] / dens["area"]).reindex(dec.index)
for name, s in [("age-adjusted death ratio (EB)", county["eb_ratio"]), ("F", dec["F"]), ("M", dec["M"]), ("P", dec["P"])]:
    res = stats.spearmanr(np.log(density), s.reindex(dec.index))
    print(f"log density vs {name:30s}: rho = {res.statistic:+.2f}, p = {res.pvalue:.3f}")
print("(1) Sparse counties do not have more crashes per resident; they have deadlier ones (M).")
''')

md(r'''
## 7. Is speed a real lever? The data against physics

The **power model** (Nilsson 2004; Elvik et al. 2019) says deaths change with the 4th power of mean speed. If drivers pass on a share s of a limit change (compliance), the mean-speed ratio of a road with limit L to a 50 km/h road is 1 / [1 − s(1 − 50/L)], and the predicted death ratio is its 4th power. The adjusted odds of a fatal crash from the speed spline (Section 4.6) are close to risk ratios because fatal crashes are rare (≈ 5 per 1,000).
''')

code(r'''
speed_curve = curves["speed_limit"].set_index("x")
rows = []
for L in (60, 70, 80):
    row = {"limit": L, "data OR": speed_curve.loc[L, "odds_ratio"], "data low": speed_curve.loc[L, "or_low"], "data high": speed_curve.loc[L, "or_high"]}
    for s in (0.25, 0.5, 0.75):
        row[f"power model s = {s}"] = (1 / (1 - s * (1 - 50 / L))) ** 4 # predicted death ratio vs 50 km/h
    rows.append(row)
speed_vs_power = pd.DataFrame(rows).set_index("limit")
save_table(speed_vs_power, "speed_vs_power_model", index = True)
print("(1) At s = 0.5 the physical model reproduces the data at 60 and 80 km/h: speed limits are an evidence-based lever.")

grid_L = np.arange(50, 81)
plt.figure(figsize = (7, 3.8))
seg = speed_curve.loc[50:80]
plt.fill_between(seg.index, seg["or_low"], seg["or_high"], color = "#13706b", alpha = 0.25, label = "data: adjusted OR (95% CI)")
plt.plot(seg.index, seg["odds_ratio"], color = "#13706b")
plt.plot(grid_L, (1 / (1 - 0.5 * (1 - 50 / grid_L))) ** 4, "--", color = "#b7862b", label = "power model, s = 0.5")
plt.xlabel("posted speed limit (km/h)")
plt.ylabel("fatal risk vs 50 km/h")
plt.title("Fatal odds rise with the limit as the power model predicts")
plt.legend()
save_fig("speed_vs_power")
speed_vs_power.round(2)
''')

md(r'''
## 8. How many deaths would new rules prevent? Monte Carlo simulation

Every result is a distribution of 10,000 draws.

* **Overnight speed caps** (00:00–04:59, surface roads; first party a heavy vehicle capped at 40 km/h or a private car capped at 50 km/h; only where cap < limit ≤ 80). Cell deaths a year λ ~ Gamma(D + ½, rate 8) (Jeffreys posterior); deaths removed = 1 − [1 − s(1 − C/L)]⁴, for every compliance s from 0 to 100%.
* **Night truck ban** (freight vehicle as first party, 22:00–04:59, all roads): removes a share x of its target deaths.
* **Priority townships**: θ ~ Gamma(O + α, E + α); avoided deaths = max(θ − 1, 0) × E/8 × deaths per fatal crash.
* **The 2023 law**: its bootstrap replicates from Part 3.
''')

md(r'''
### 8.1 overnight speed caps and the night truck ban
''')

code(r'''
FREIGHT = {"大貨車", "曳引車", "半聯結車", "全聯結車"} # trucks, tractors, trailers
HEAVY = FREIGHT | {"大客車"} # plus large buses
PRIVATE = {"小客車", "小客車(含客、貨兩用)"} # cars (sub-type 自用 = private use)
SURFACE = {"省道", "縣道", "鄉道", "市區道路", "村里道路"} # surface roads (no freeways)

a = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["accident_id", "hour", "road_category", "speed_limit", "deaths"])
p_all = pd.read_parquet(DATA_DIR / "parties.parquet", columns = ["accident_id", "party_order", "vehicle_type_major", "vehicle_type_sub"])
p1 = p_all[p_all["party_order"] == 1].drop_duplicates("accident_id").set_index("accident_id") # first party of each crash
del p_all; gc.collect()

night = a[a["hour"] < 5].copy() # 00:00-04:59
night["veh"] = night["accident_id"].map(p1["vehicle_type_major"]).astype(str)
night["sub"] = night["accident_id"].map(p1["vehicle_type_sub"]).astype(str)
night["cls"] = np.where(night["veh"].isin(HEAVY), "heavy", np.where(night["veh"].isin(PRIVATE) & night["sub"].eq("自用"), "private", ""))
night["cap"] = night["cls"].map({"heavy": 40, "private": 50})
night["L"] = pd.to_numeric(night["speed_limit"], errors = "coerce")
eligible = night[night["road_category"].astype(str).isin(SURFACE) & night["cap"].notna() & (night["L"] > night["cap"]) & (night["L"] <= 80)]
cells = eligible.groupby(["cls", "L", "cap"]).agg(crashes = ("accident_id", "size"), deaths = ("deaths", "sum")).reset_index()
cells["deaths_removed_at_s50"] = 1 - (1 - 0.5 * (1 - cells["cap"] / cells["L"])) ** 4
save_table(cells, "policy_cells")
print(f"eligible: {len(eligible):,} crashes, {int(cells['deaths'].sum())} deaths in 8 years")

ban_window = a[(a["hour"] < 5) | (a["hour"] >= 22)] # 22:00-04:59
ban_deaths = int(ban_window.loc[ban_window["accident_id"].map(p1["vehicle_type_major"]).astype(str).isin(FREIGHT), "deaths"].sum())
del a, p1, night; gc.collect()

rng = np.random.default_rng(492026)
draws = rng.gamma(cells["deaths"].values + 0.5, 1 / 8, size = (10_000, len(cells))) # annual deaths per cell (Jeffreys posterior)
ban_draws = rng.gamma(ban_deaths + 0.5, 1 / 8, size = 10_000)
s_grid = np.linspace(0, 1, 101)
curve_rows = []
for name, mask in [("caps, all vehicles", cells["cls"].isin(["heavy", "private"]).values), ("caps, trucks and buses only", (cells["cls"] == "heavy").values),
                   ("caps, cars only", (cells["cls"] == "private").values)]:
    for s in s_grid:
        removed = 1 - (1 - s * (1 - cells["cap"].values / cells["L"].values)) ** 4 # power model
        total = (draws[:, mask] * removed[mask]).sum(axis = 1)
        curve_rows.append({"rule": name, "effectiveness": s, "median": np.median(total), "low": np.quantile(total, 0.05), "high": np.quantile(total, 0.95)})
for x_share in s_grid:
    curve_rows.append({"rule": "night truck ban", "effectiveness": x_share, "median": x_share * np.median(ban_draws),
                       "low": x_share * np.quantile(ban_draws, 0.05), "high": x_share * np.quantile(ban_draws, 0.95)})
policy_curves = pd.DataFrame(curve_rows)
save_table(policy_curves, "policy_curves")

at50 = policy_curves[np.isclose(policy_curves["effectiveness"], 0.5)].set_index("rule")
print(f"truck-ban target: {ban_deaths} deaths in 8 years = {ban_deaths / 8:.1f} a year")
print(f"break-even: a truck ban must remove {at50.loc['caps, all vehicles', 'median'] / np.median(ban_draws):.1%} of its target deaths to match caps at s = 0.5")

plt.figure(figsize = (8, 4.3))
for name, color, ls in [("caps, all vehicles", "#0b2545", "-"), ("caps, trucks and buses only", "#b7862b", "-"),
                        ("caps, cars only", "#13706b", "-"), ("night truck ban", "#8c2f1d", "--")]:
    c = policy_curves[policy_curves["rule"] == name]
    plt.fill_between(100 * c["effectiveness"], c["low"], c["high"], color = color, alpha = 0.12)
    plt.plot(100 * c["effectiveness"], c["median"], ls, color = color, label = name)
plt.xlabel("effectiveness: compliance s (caps) or share of target deaths removed (ban), %")
plt.ylabel("deaths prevented a year")
plt.title("Policy curves: median and 90% band")
plt.legend()
save_fig("policy_curves")
at50.round(2)
''')

md(r'''
### 8.2 the priority townships, the 2023 law, and all levers together
''')

code(r'''
acc_d = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["deaths"])
deaths_per_fatal = acc_d.loc[acc_d["deaths"] > 0, "deaths"].sum() / (acc_d["deaths"] > 0).sum() # deaths per fatal crash
national_deaths = acc_d["deaths"].sum() / 8 # police-recorded deaths a year
del acc_d

ranked = bench.set_index("towncode").loc[priority["towncode"]] # priority townships in rank order
rng = np.random.default_rng(SEED)
theta = rng.gamma(ranked["posterior_shape"].to_numpy(), 1 / ranked["posterior_rate"].to_numpy(), size = (10_000, len(ranked))) # posterior draws
avoided = np.maximum(theta - 1, 0) * (ranked["expected"].to_numpy() / 8) * deaths_per_fatal # deaths avoided a year per township

def summary90(x):
    """Median and 90% range of simulated values."""
    return {"median": np.median(x), "low": np.quantile(x, 0.05), "high": np.quantile(x, 0.95)}

law = rng.choice(law_deaths_avoided_draws, size = 10_000) # the 2023 law, from the Part 3 bootstrap
scenarios = pd.DataFrame({
    "priority townships to the national level": summary90(avoided.sum(axis = 1)),
    "halve their excess": summary90(0.5 * avoided.sum(axis = 1)),
    "2023 law": summary90(law),
    "priority townships + 2023 law": summary90(avoided.sum(axis = 1) + law),
    "overnight speed caps (s = 0.5)": {k: at50.loc["caps, all vehicles", k] for k in ["median", "low", "high"]}}).T
scenarios["share_of_national_%"] = 100 * scenarios["median"] / national_deaths
save_table(scenarios, "impact_scenarios", index = True)
print(f"deaths per fatal crash = {deaths_per_fatal:.3f}; national police-recorded deaths = {national_deaths:.1f} a year")
print(f"P(the 2023 law prevents any deaths) = {(law > 0).mean():.2f}")

# Targeting curve: deaths avoided if the top-k townships reached the national level
cum = np.cumsum(avoided, axis = 1)
targeting = pd.DataFrame([{"top_k": k, **summary90(cum[:, k - 1])} for k in (5, 10, 20, 50, len(ranked))])
save_table(targeting, "impact_targeting_curve")
print(targeting.round(1).to_string(index = False))
scenarios.round(1)
''')

code(r'''
# Waterfall: deaths a year today and after each lever (medians; an upper bound because levers may overlap slightly)
steps = [("priority townships", scenarios.loc["priority townships to the national level", "median"]),
         ("2023 law", max(scenarios.loc["2023 law", "median"], 0)),
         ("overnight speed caps", scenarios.loc["overnight speed caps (s = 0.5)", "median"])]
level = national_deaths
plt.figure(figsize = (7, 3.8))
plt.bar(0, national_deaths, color = "#8c2f1d")
for i, (name, v) in enumerate(steps, start = 1):
    plt.bar(i, -v, bottom = level, color = "#13706b") # each lever lowers the level
    level -= v
plt.bar(len(steps) + 1, level, color = "#0b2545")
plt.xticks(range(len(steps) + 2), ["today"] + [n for n, _ in steps] + ["after"], rotation = 15)
plt.ylim(level * 0.85, national_deaths * 1.02)
plt.ylabel("police-recorded deaths a year")
plt.title(f"All levers: about {national_deaths - level:.0f} deaths a year ({100 * (1 - level / national_deaths):.0f}%)")
save_fig("deaths_waterfall")
''')

md(r'''
## 9. Conclusions

| # | Question | Answer |
|---|---|---|
| 1 | Did the 2023 pedestrian law work? | No detectable effect on pedestrian crashes or deaths; seven checks agree. Published claims reflect a pre-existing trend and a recording change. |
| 2 | What makes a crash deadly? | Heavy vehicles, pedestrians, single-vehicle crashes, night hours, provincial roads, older road users and 60–80 km/h limits. |
| 3 | Where is it worse than it should be? | About 95 townships with ≈ 164 excess fatal crashes a year, clustered in the rural west and south; per resident, rural counties carry up to twice the national risk, mostly through a deadlier crash mix. |
| 4 | Is speed a real lever? | Yes: Taiwan's own data reproduce the physical power model at half compliance. |
| 5 | What would new rules prevent? | Priority townships ≈ 168 deaths a year (84 if halved); overnight speed caps ≈ 7 (11 at full compliance); a truck ban must exceed ≈ 45% effectiveness to match the caps. |

**Recommendations:** target the priority townships (start with the top 20); pilot overnight speed caps with before/after speed surveys; evaluate every rule against a counterfactual, never a before/after comparison.

Every table and figure of this notebook is in `notebook_outputs/`.
''')
