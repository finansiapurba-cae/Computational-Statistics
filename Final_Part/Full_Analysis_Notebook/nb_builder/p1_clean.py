from nbtools import md, code

md(r'''
# From Hell to Heaven: What Kills on Taiwan's Roads, and Which Rules Would Save Lives

### CIE5140 Computational Statistics for Data Analytics · Final Project · full analysis notebook

This notebook runs the **whole analysis journey in one place**, from the raw police downloads to the numbers in the Technical Edition (`Final_Analysis_Technical_Edition.pdf`). Every function is written here; no other `.py` file is needed.

| Part | Question | Main methods |
|---|---|---|
| 0 | Set-up | packages, paths, memory rules |
| 1 | Data cleaning: one row per crash, matched to the official totals | crash-ID rebuild, point-in-polygon, validation |
| 2 | Baseline: what does the problem look like? | Poisson goodness of fit, Mann–Kendall, Sen's slope, age standardisation |
| 3 | Did the 2023 pedestrian law work? | seasonal decomposition, trend projection, AR(1) sieve bootstrap, placebo dates, negative binomial, simulation |
| 4 | What makes a crash deadly? | grouped logistic regression (Newton–Raphson), cluster bootstrap, LR tests, splines, calibration |
| 5 | Where is it worse than it should be? | indirect standardisation, exact Poisson funnel, empirical Bayes, Moran's I, Getis–Ord Gi* |
| 6 | Deaths per resident by county | age standardisation, empirical Bayes, F × M × P decomposition |
| 7 | Is speed a real lever? | spline vs the physical power model |
| 8 | How many deaths would new rules prevent? | Monte Carlo simulation |

**Rules followed:** classical statistics only (no machine learning); memory never above 8 GB (large tables are grouped, loaded column by column and deleted when no longer needed); every random step has a fixed seed.

**Run time:** about 25–30 minutes on a laptop. Run it with a memory cap, e.g.

`systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 jupyter nbconvert --to notebook --execute --inplace Full_Analysis_Journey.ipynb`
''')

md(r'''
## 0. Set-up
### 0.1 import essential modules
''')

code(r'''
import gc # Free memory after deleting large tables
import json # Save small dictionaries of results
import shutil # Delete temporary folders
import time # Measure how long each step takes
from pathlib import Path # Build file paths that work on every system

import numpy as np # Numerical arrays and maths
import pandas as pd # Data handling (dataframes, grouping, Parquet I/O)
import pyarrow as pa # Write compact Parquet files (text stored as categories)
import pyarrow.parquet as pq # Read/write Parquet files one piece at a time
import geopandas as gpd # Township boundaries and point-in-polygon
import matplotlib.pyplot as plt # Plotting
import scipy.stats as stats # Distributions and statistical tests
from scipy import optimize # Maximum likelihood for the empirical-Bayes prior
from scipy.special import gammaln # log Gamma function (negative-binomial likelihood)
import statsmodels.api as sm # Negative-binomial regression (small data only) and ACF
from statsmodels.tsa.seasonal import seasonal_decompose # Seasonal decomposition of monthly series
import pymannkendall as mk # Mann-Kendall trend tests (pip install pymannkendall)

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 40) # Show wide tables in full
# Text columns use the compact pyarrow-backed "str" type (default in pandas 3; switched on here for pandas 2.3)
if int(pd.__version__.split(".")[0]) < 3:
    pd.options.future.infer_string = True
plt.rcParams["figure.dpi"] = 110 # Sharper figures inside the notebook
''')

md(r'''
### 0.2 paths and global settings

The raw data are never changed. Everything this notebook creates goes into `notebook_outputs/`.
''')

code(r'''
RAW_DIR = Path("../../Computational-Statistics/data/raw") # Original police downloads, boundaries, official totals (read only)
OUT_DIR = Path("notebook_outputs") # Everything made by this notebook
DATA_DIR = OUT_DIR / "processed_data" # Cleaned tables (Parquet)
TAB_DIR = OUT_DIR / "tables" # Result tables (CSV)
FIG_DIR = OUT_DIR / "figures" # Figures (PNG)
for folder in (OUT_DIR, DATA_DIR, TAB_DIR, FIG_DIR):
    folder.mkdir(parents = True, exist_ok = True) # Create the folder if it does not exist yet

YEARS = range(2018, 2026) # Eight full years of police data, 2018-2025
LAW_MONTH = pd.Timestamp("2023-06-01") # The 2023 pedestrian law took effect on 30 June 2023 -> first post-law month is July
NEW_FORM_START = 202307 # New police report form (new codebook) from July 2023, written as year * 100 + month
SEED = 2026 # Seed for every random step, so a re-run gives the same numbers

def save_fig(name):
    """Save the current figure into FIG_DIR, then show it."""
    plt.tight_layout() # Keep labels inside the figure
    plt.savefig(FIG_DIR / f"{name}.png", dpi = 150) # Save before show(), otherwise the PNG is blank
    plt.show()

def save_table(df, name, index = False):
    """Save a result table as CSV (utf-8-sig so Excel shows the Chinese names)."""
    df.to_csv(TAB_DIR / f"{name}.csv", index = index, encoding = "utf-8-sig")

print("raw data folder found:", RAW_DIR.exists())
''')

md(r'''
## 1. Data cleaning: from party rows to one row per crash

The police publish **one row per party** (當事者: driver, pedestrian, passenger, object …), not per crash, and there is **no crash ID**. Each year has one A1 file (crashes with a death within 24 hours) and twelve monthly A2 files (injury crashes). This part:

1. reads every file as text, renames the columns to English and drops the two footer note rows of each file;
2. **rebuilds the crash ID** from file order (Section 1.2);
3. cleans the values (dates, deaths/injuries, speed limit, coordinates, age, police-form version);
4. splits the data into a **crash table** (one row per crash) and a **party table** (one row per party);
5. finds the **county and township** of every crash from its coordinates (point-in-polygon), falling back to the address;
6. checks the result against the Ministry of the Interior's official monthly totals.
''')

md(r'''
### 1.1 column names and constants
''')

code(r'''
# Original Chinese column name -> short English name (same order as the raw files)
COLUMN_NAMES = {
    "發生年度": "year", "發生月份": "month", "發生日期": "date_raw", "發生時間": "time_raw",
    "事故類別名稱": "accident_class", "處理單位名稱警局層": "police_unit", "發生地點": "location",
    "天候名稱": "weather", "光線名稱": "light", "道路類別-第1當事者-名稱": "road_category",
    "速限-第1當事者": "speed_limit", "道路型態大類別名稱": "road_type_major", "道路型態子類別名稱": "road_type_sub",
    "事故位置大類別名稱": "position_major", "事故位置子類別名稱": "position_sub",
    "路面狀況-路面鋪裝名稱": "surface_pavement", "路面狀況-路面狀態名稱": "surface_condition",
    "路面狀況-路面缺陷名稱": "surface_defect", "道路障礙-障礙物名稱": "obstacle",
    "道路障礙-視距品質名稱": "sight_quality", "道路障礙-視距名稱": "sight_distance",
    "號誌-號誌種類名稱": "signal_type", "號誌-號誌動作名稱": "signal_operation",
    "車道劃分設施-分向設施大類別名稱": "divider_major", "車道劃分設施-分向設施子類別名稱": "divider_sub",
    "車道劃分設施-分道設施-快車道或一般車道間名稱": "lane_line_general",
    "車道劃分設施-分道設施-快慢車道間名稱": "lane_line_fast_slow", "車道劃分設施-分道設施-路面邊線名稱": "edge_line",
    "事故類型及型態大類別名稱": "collision_type_major", "事故類型及型態子類別名稱": "collision_type_sub",
    "肇因研判大類別名稱-主要": "primary_cause_major", "肇因研判子類別名稱-主要": "primary_cause_sub",
    "死亡受傷人數": "deaths_injuries_raw", "當事者順位": "party_order",
    "當事者區分-類別-大類別名稱-車種": "vehicle_type_major", "當事者區分-類別-子類別名稱-車種": "vehicle_type_sub",
    "當事者屬-性-別名稱": "sex", "當事者事故發生時年齡": "age_raw", "保護裝備名稱": "protective_gear",
    "行動電話或電腦或其他相類功能裝置名稱": "phone_use", "當事者行動狀態大類別名稱": "party_action_major",
    "當事者行動狀態子類別名稱": "party_action_sub", "車輛撞擊部位大類別名稱-最初": "impact_first_major",
    "車輛撞擊部位子類別名稱-最初": "impact_first_sub", "車輛撞擊部位大類別名稱-其他": "impact_other_major",
    "車輛撞擊部位子類別名稱-其他": "impact_other_sub", "肇因研判大類別名稱-個別": "party_cause_major",
    "肇因研判子類別名稱-個別": "party_cause_sub", "肇事逃逸類別名稱-是否肇逃": "hit_and_run",
    "經度": "lon_raw", "緯度": "lat_raw",
    "共享經濟或外送平台的名稱": "platform", # this column only exists from 2025
}

# Columns that together identify "the same time and place" (used to build the crash ID)
KEY_COLUMNS = ["source_file", "date_raw", "time_raw", "police_unit", "location", "lon_raw", "lat_raw"]

# Columns that describe the whole crash, so they must be identical on every party row of one crash
ACCIDENT_LEVEL_RAW_COLUMNS = ["date_raw", "time_raw", "police_unit", "location", "deaths_injuries_raw", "lon_raw", "lat_raw"]

# Columns of the crash table (one row per crash) and of the party table (one row per party)
ACCIDENT_TABLE_COLUMNS = [
    "accident_id", "year", "month", "date", "datetime", "hour", "weekday", "accident_class", "form_version",
    "police_unit", "location", "weather", "light", "road_category", "speed_limit", "road_type_major", "road_type_sub",
    "position_major", "position_sub", "surface_pavement", "surface_condition", "surface_defect", "obstacle",
    "sight_quality", "sight_distance", "signal_type", "signal_operation", "divider_major", "divider_sub",
    "lane_line_general", "lane_line_fast_slow", "edge_line", "collision_type_major", "collision_type_sub",
    "primary_cause_major", "primary_cause_sub", "deaths", "injuries", "lon", "lat", "coord_valid", "source_file"]
PARTY_TABLE_COLUMNS = [
    "accident_id", "party_order", "vehicle_type_major", "vehicle_type_sub", "sex", "age", "age_raw", "age_flag",
    "protective_gear", "phone_use", "party_action_major", "party_action_sub", "impact_first_major", "impact_first_sub",
    "impact_other_major", "impact_other_sub", "party_cause_major", "party_cause_sub", "hit_and_run", "platform"]

# Rough box around Taiwan + Penghu, Kinmen, Matsu and Lanyu; points outside it are recording errors
LON_MIN, LON_MAX = 118.0, 122.2
LAT_MIN, LAT_MAX = 21.7, 26.5
''')

md(r'''
### 1.2 read the raw files and rebuild the crash ID

**Why the crash ID must be rebuilt.** The rows of one crash are next to each other in the file, so a new crash starts when the time/place key changes from the row above. Two refinements make it exact:

* if two crashes happen at the same place in the same minute, a **second "party 1"** inside the same key run starts a new crash;
* the simple rule "every party 1 starts a crash" is **wrong**, because the 2018–2021 files sometimes list party 2 *before* party 1.

The check afterwards must show 0 crashes without exactly one party 1 and 0 crashes whose rows disagree on time, place, deaths or injuries.
''')

code(r'''
def list_raw_files(year):
    """The files of one year in a fixed order: the A1 file first, then A2 months 1, 2, ..., 12."""
    folder = RAW_DIR / str(year) / f"accidents_{year}" # e.g. raw/2018/accidents_2018/
    a1_files = list(folder.glob("*A1交通事故資料.csv")) # one A1 file per year
    a2_files = sorted(folder.glob("*A2交通事故資料_*.csv"), key = lambda path: int(path.stem.split("_")[-1])) # "..._12" -> 12
    return a1_files + a2_files

def read_raw_year(year):
    """Read all files of one year as text, rename the columns, keep the file name, and stack them in file order."""
    tables = []
    for path in list_raw_files(year):
        df = pd.read_csv(path, dtype = str, keep_default_na = False, encoding = "utf-8-sig") # every value as text, nothing changed by accident
        df = df.rename(columns = COLUMN_NAMES) # Chinese -> English column names
        if "platform" not in df.columns: # column added in 2025; empty for older years
            df["platform"] = ""
        df = df[list(COLUMN_NAMES.values())] # same column order for every year
        df["source_file"] = path.name # keep the file name (part of the crash key)
        tables.append(df)
    df = pd.concat(tables, ignore_index = True) # keep the original row order
    # Every raw file ends with 2 note rows ("資料提供日期：…"); a real data row always has a 4-digit year
    return df[df["year"].str.fullmatch(r"\d{4}")].reset_index(drop = True)

def add_accident_id(df, year):
    """Give every row the ID of its crash, e.g. 'A2-2018-000001' (numbered separately for A1 and A2 in each year)."""
    key = df[KEY_COLUMNS]
    key_changed = (key != key.shift()).any(axis = 1) # True on the first row and whenever the time/place key changes
    is_party_1 = df["party_order"] == "1"
    same_key_run = key_changed.cumsum() # 1, 1, 1, 2, 2, 3, ... = runs of rows with the same key
    party_1_count = is_party_1.groupby(same_key_run).cumsum() # running count of party 1 inside each run
    new_accident = key_changed | (is_party_1 & (party_1_count >= 2)) # a second party 1 in the same run = a second crash
    number = new_accident.groupby(df["accident_class"]).cumsum() # 1, 2, 3, ... separately for A1 and A2
    df["accident_id"] = df["accident_class"] + f"-{year}-" + number.astype(str).str.zfill(6)
    return df

def check_accident_id(df):
    """Checks on the crash ID: the first and last numbers must be 0."""
    party_1_per_crash = (df["party_order"] == "1").groupby(df["accident_id"]).sum() # how many party-1 rows each crash has
    values_per_crash = df.groupby("accident_id")[ACCIDENT_LEVEL_RAW_COLUMNS].nunique(dropna = False) # distinct values per crash
    return pd.Series({
        "crashes": df["accident_id"].nunique(),
        "crashes without exactly one party 1": int((party_1_per_crash != 1).sum()),
        "rows with a repeated party number (raw-data quirk in pile-ups)": int(df.duplicated(["accident_id", "party_order"]).sum()),
        "crashes whose rows disagree on time/place/deaths/injuries": int((values_per_crash > 1).any(axis = 1).sum())})

# Walk-through on 2018
df = read_raw_year(2018)
print(f"2018: {len(df):,} party rows from {len(list_raw_files(2018))} files")

# How often does a time/place run NOT start with party 1? (this breaks the simple rule)
key_changed = (df[KEY_COLUMNS] != df[KEY_COLUMNS].shift()).any(axis = 1)
print(f"time/place runs that do not start with party 1: {(df.loc[key_changed, 'party_order'] != '1').sum():,}")

df = add_accident_id(df, 2018)
print(check_accident_id(df).to_string())

# Compare with the simple rule "every party 1 starts a new crash"
simple_id = (df["party_order"] == "1").cumsum()
mixed = (df.groupby(simple_id)[ACCIDENT_LEVEL_RAW_COLUMNS].nunique() > 1).any(axis = 1)
print(f"\nsimple rule: {simple_id.max():,} crashes, {mixed.sum():,} of them mix rows from different crashes")
''')

md(r'''
### 1.3 clean the values

* empty text → missing; date "20180131" and time "235800" → real date/time, hour, weekday;
* "死亡1;受傷2" → deaths = 1, injuries = 2 (deaths **within 24 hours**, the police A1 definition);
* speed limit 0 → missing; coordinates outside Taiwan → missing;
* age: −1 (object/animal) and values above 100 (mostly the ROC year used as "unknown") → missing, with a flag explaining why;
* **form version**: a new police form with a new codebook is used from July 2023 (several categories, notably *light*, are not comparable across it).
''')

code(r'''
def clean_values(df):
    """All value cleaning in one call."""
    for name in df.columns[df.dtypes == "str"]: # empty text (or only spaces) -> missing
        df.loc[df[name].str.strip() == "", name] = np.nan
    df["year"] = df["year"].astype("Int16")
    df["month"] = df["month"].astype("Int8")
    df["date"] = pd.to_datetime(df["date_raw"], format = "%Y%m%d", errors = "coerce") # text date -> date
    df["datetime"] = pd.to_datetime(df["date_raw"] + df["time_raw"], format = "%Y%m%d%H%M%S", errors = "coerce")
    df["hour"] = df["datetime"].dt.hour.astype("Int8")
    df["weekday"] = (df["date"].dt.dayofweek + 1).astype("Int8") # 1 = Monday ... 7 = Sunday
    numbers = df["deaths_injuries_raw"].str.extract(r"死亡(\d+);受傷(\d+)") # "死亡1;受傷2" -> ("1", "2")
    df["deaths"] = pd.to_numeric(numbers[0]).astype("Int16")
    df["injuries"] = pd.to_numeric(numbers[1]).astype("Int16")
    speed = pd.to_numeric(df["speed_limit"], errors = "coerce")
    df["speed_limit"] = speed.where(speed > 0).astype("Int16") # 0 = not recorded -> missing
    lon = pd.to_numeric(df["lon_raw"], errors = "coerce")
    lat = pd.to_numeric(df["lat_raw"], errors = "coerce")
    inside = lon.between(LON_MIN, LON_MAX) & lat.between(LAT_MIN, LAT_MAX) # inside the Taiwan box?
    df["coord_valid"] = inside
    df["lon"], df["lat"] = lon.where(inside), lat.where(inside)
    age = pd.to_numeric(df["age_raw"], errors = "coerce")
    flag = pd.Series("ok", index = df.index) # why an age was set to missing
    flag[age == 0] = "zero" # kept, but could be a baby OR unknown
    flag[age > 100] = "over_100" # not believable (mostly the ROC year, e.g. 107)
    flag[age < 0] = "non_person" # -1 = object or animal
    flag[age.isna()] = "missing"
    df["age_raw"], df["age_flag"] = age.astype("Int16"), flag
    df["age"] = age.where(flag.isin(["ok", "zero"])).astype("Int16")
    # year is Int16 (max 32767), so convert before multiplying by 100 to avoid overflow
    year_month = df["year"].astype("int64") * 100 + df["month"].astype("int64")
    df["form_version"] = np.where(year_month < NEW_FORM_START, "old_pre_2023_07", "new_from_2023_07")
    df["party_order"] = pd.to_numeric(df["party_order"], errors = "coerce").astype("Int16") # after the ID, which used the text "1"
    return df

df = clean_values(df)
print("bad date/time rows:", df["datetime"].isna().sum())
print("rows with invalid coordinates:", (~df["coord_valid"]).sum())
print(df["age_flag"].value_counts().to_string())
''')

md(r'''
### 1.4 crash table, party table, and the township of every crash

Crash-level values come from the party-1 row. The township comes from the **coordinates** (point-in-polygon on the 368 MOI township boundaries); points just off the coast or on a bridge get the nearest township within 500 m; crashes without coordinates use the **address** ("臺北市大安區…").
''')

code(r'''
def make_tables(df):
    """Split the party rows into a crash table (one row per crash) and a party table."""
    # Sort only 2 columns (sorting the whole table would copy it and use a lot of memory)
    order = df[["accident_id", "party_order"]].sort_values(["accident_id", "party_order"], kind = "stable")
    acc = df.loc[order.drop_duplicates("accident_id").index, ACCIDENT_TABLE_COLUMNS].reset_index(drop = True) # party-1 rows
    acc["n_parties"] = acc["accident_id"].map(df["accident_id"].value_counts()).astype("Int16") # parties per crash
    acc["any_hit_and_run"] = acc["accident_id"].map((df["hit_and_run"] == "是").groupby(df["accident_id"]).any())
    parties = df[PARTY_TABLE_COLUMNS].sort_values(["accident_id", "party_order"], kind = "stable").reset_index(drop = True)
    return acc, parties

def add_town(acc, towns):
    """County and township of every crash: coordinates first, address as fallback."""
    # (a) from the address: it usually starts with county + township
    names = towns[["COUNTYNAME", "TOWNNAME", "TOWNCODE"]].copy()
    names.index = names["COUNTYNAME"] + names["TOWNNAME"]
    pattern = "^(" + "|".join(sorted(names.index, key = len, reverse = True)) + ")" # longest names first
    found = acc["location"].str.replace("台", "臺").str.extract(pattern)[0] # the boundary file always writes 臺
    addr_code = found.map(names["TOWNCODE"])
    # (b) from the coordinates: point-in-polygon
    has_point = acc["lon"].notna()
    points = gpd.GeoDataFrame(geometry = gpd.points_from_xy(acc.loc[has_point, "lon"], acc.loc[has_point, "lat"]),
                              index = acc.index[has_point], crs = towns.crs)
    shapes = towns[["TOWNCODE", "geometry"]]
    hit = gpd.sjoin(points, shapes, how = "left", predicate = "within")
    hit = hit[~hit.index.duplicated()] # a point exactly on a border can match 2 towns: keep one
    miss = hit["TOWNCODE"].isna()
    if miss.any(): # nearest township within 500 m (needs metres -> TWD97 / TM2, EPSG:3826)
        near = gpd.sjoin_nearest(points[miss].to_crs(3826), shapes.to_crs(3826), how = "left", max_distance = 500)
        near = near[~near.index.duplicated()]
        hit.loc[near.index, "TOWNCODE"] = near["TOWNCODE"]
    geo_code = hit["TOWNCODE"].reindex(acc.index) # no point -> missing
    acc["towncode"] = geo_code.fillna(addr_code) # coordinates first, address as fallback
    lookup = towns.set_index("TOWNCODE")
    acc["county"] = acc["towncode"].map(lookup["COUNTYNAME"])
    acc["town"] = acc["towncode"].map(lookup["TOWNNAME"])
    acc["town_geo_addr_mismatch"] = geo_code.notna() & addr_code.notna() & (geo_code != addr_code)
    return acc

towns = gpd.read_file(RAW_DIR / "boundary" / "town" / "TOWN_MOI_1140318.shp") # 368 townships (MOI, March 2025)
acc, parties = make_tables(df)
acc = add_town(acc, towns)
print(f"2018: {len(acc):,} crashes, {len(parties):,} parties; parties add up: {acc['n_parties'].sum() == len(parties)}")
print(f"no township: {acc['towncode'].isna().sum()}; address and coordinates disagree: {acc['town_geo_addr_mismatch'].mean():.1%}")
del df, acc, parties; gc.collect() # free memory before the full run
''')

md(r'''
### 1.5 clean all eight years and save

Each year is cleaned and saved on its own, then the yearly files are stacked one at a time (this keeps the memory peak at one year). Label columns are stored as categories, which makes the files small and fast to load.
''')

code(r'''
def save_parquet(df, path, keep_as_text = ("accident_id", "location")):
    """Save as compressed Parquet, storing repeated text labels as categories."""
    table = pa.Table.from_pandas(df, preserve_index = False)
    for name in df.columns:
        if pd.api.types.is_string_dtype(df[name]) and name not in keep_as_text:
            as_category = table[name].cast(pa.string()).dictionary_encode() # text -> category
            table = table.set_column(table.schema.get_field_index(name), name, as_category)
    pq.write_table(table.replace_schema_metadata(None), path, compression = "zstd", compression_level = 9)

def combine_parquet(files, output_path):
    """Stack Parquet files with the same columns, one file at a time (low memory)."""
    schema = pq.read_schema(files[0])
    with pq.ParquetWriter(output_path, schema, compression = "zstd", compression_level = 9) as writer:
        for path in files:
            writer.write_table(pq.read_table(path, schema = schema))

yearly_dir = DATA_DIR / "_yearly" # temporary folder for the yearly files
yearly_dir.mkdir(exist_ok = True)
log = []
for year in YEARS:
    start = time.time()
    df = add_accident_id(read_raw_year(year), year) # read + crash ID
    checks = check_accident_id(df)
    df = clean_values(df)
    acc, parties = make_tables(df)
    del df; gc.collect() # the party-row table is no longer needed
    acc = add_town(acc, towns)
    save_parquet(acc, yearly_dir / f"accidents_{year}.parquet")
    save_parquet(parties, yearly_dir / f"parties_{year}.parquet")
    log.append({"year": year, "crashes": len(acc), "A1": int((acc["accident_class"] == "A1").sum()),
                "A2": int((acc["accident_class"] == "A2").sum()),
                "deaths_A1": int(acc.loc[acc["accident_class"] == "A1", "deaths"].sum()),
                "injuries": int(acc["injuries"].sum()), "parties": len(parties),
                "id_no_single_party_1": int(checks["crashes without exactly one party 1"]),
                "id_rows_disagree": int(checks["crashes whose rows disagree on time/place/deaths/injuries"]),
                "no_town": int(acc["towncode"].isna().sum())})
    print(f"{year}: {len(acc):,} crashes, {len(parties):,} parties ({time.time() - start:.0f} s)")
    del acc, parties; gc.collect()

combine_parquet(sorted(yearly_dir.glob("accidents_*.parquet")), DATA_DIR / "accidents.parquet")
combine_parquet(sorted(yearly_dir.glob("parties_*.parquet")), DATA_DIR / "parties.parquet")
shutil.rmtree(yearly_dir) # delete the temporary yearly files
cleaning_log = pd.DataFrame(log)
save_table(cleaning_log, "cleaning_log")
cleaning_log
''')

md(r'''
### 1.6 validation against the official monthly totals

The Ministry of the Interior publishes national monthly totals (2018-01 to 2022-03). If the crash ID is right, the rebuilt monthly counts of A1 crashes, A2 crashes, deaths and injuries must match them.
''')

code(r'''
# Read and tidy the official file: the first column looks like "107年 1月/ 機關別總計" (ROC year, month, region)
official = pd.read_csv(RAW_DIR / "official" / "moi_accidents_monthly.csv", dtype = str, encoding = "utf-8-sig")
official.columns = ["label", "motor_vehicles", "accidents", "a1", "a2", "deaths", "injuries", "per_10k_vehicles"]
official = official[official["label"].str.contains("/", na = False)].copy()
period = official["label"].str.split("/").str[0].str.strip()
official["year"] = pd.to_numeric(period.str.extract(r"^(\d+)年")[0]) + 1911 # ROC year -> western year
official["month"] = pd.to_numeric(period.str.extract(r"年\s*(\d+)月")[0])
official = official[(official["label"].str.contains("機關別總計")) & official["month"].notna()] # national monthly rows only
for name in ["a1", "a2", "deaths", "injuries"]:
    official[name] = pd.to_numeric(official[name].replace("-", "0"))

# Our monthly counts
acc = pd.read_parquet(DATA_DIR / "accidents.parquet", columns = ["year", "month", "accident_class", "deaths", "injuries"])
is_a1 = acc["accident_class"] == "A1"
ours = acc.assign(a1_ours = is_a1, a2_ours = ~is_a1, deaths_ours = acc["deaths"].where(is_a1, 0)) \
          .groupby(["year", "month"], observed = True)[["a1_ours", "a2_ours", "deaths_ours", "injuries"]].sum() \
          .rename(columns = {"injuries": "injuries_ours"}).reset_index()
validation = official[["year", "month", "a1", "a2", "deaths", "injuries"]].astype(int).merge(ours, on = ["year", "month"])
for name in ["a1", "a2", "deaths", "injuries"]:
    validation[f"{name}_diff"] = validation[f"{name}_ours"] - validation[name] # must be 0
save_table(validation, "validation_vs_official_monthly")

diff_cols = ["a1_diff", "a2_diff", "deaths_diff", "injuries_diff"]
exact = (validation[diff_cols] == 0).all(axis = 1)
print(f"{exact.sum()} of {len(validation)} months match the official totals exactly")
print("A1 crashes and deaths match in every month:", (validation[["a1_diff", "deaths_diff"]] == 0).all().all())
print("months that differ (A2 crashes and injuries only):", validation.loc[~exact, ["year", "month"]].astype(str).agg("-".join, axis = 1).tolist())
validation.loc[~exact, ["year", "month", "a2", "a2_ours", *diff_cols]]
''')

md(r'''
**Result.** The rebuilt crash table has one row per crash, every crash has exactly one party 1, and A1 crashes and deaths match the official totals in every month. A2 crashes and injuries match in every month to December 2021; the only differences are January–March 2022, where the official figures were still preliminary.
''')
