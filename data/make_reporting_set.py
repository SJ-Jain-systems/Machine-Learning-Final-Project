import pandas as pd, numpy as np, os, hashlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(REPO, "data", "original_data")
OUT  = {"analysis_set_hour": os.path.join(REPO, "data", "analysis_set"),
        "reporting_set_hour": os.path.join(REPO, "data", "reporting_set_holdout")}
for d in OUT.values():
    os.makedirs(d, exist_ok=True)

SEED = 4021
day  = pd.read_csv(os.path.join(RAW, "day.csv"),  parse_dates=["dteday"])
hour = pd.read_csv(os.path.join(RAW, "hour.csv"), parse_dates=["dteday"])

# Split unit = calendar DAY, so hourly records never straddle the split (no leakage).
# Stratify by year-month so the reporting set keeps the same seasonal composition.
day["ym"] = day["dteday"].dt.to_period("M").astype(str)
rng = np.random.default_rng(SEED)
report_dates = []
for ym, g in day.groupby("ym"):
    n = int(round(0.20 * len(g)))
    report_dates += list(rng.choice(g["dteday"].values, size=n, replace=False))
report_dates = pd.to_datetime(pd.Series(report_dates)).sort_values()

mask_h = hour["dteday"].isin(report_dates)
hour_rep, hour_ana = hour[mask_h].copy(), hour[~mask_h].copy()

# Drop everything the project will not use, so no later stage can touch it.
#   instant    = row index, not a feature
#   registered = leaks the target (cnt - casual)
#   cnt        = contains the target
# Kept: dteday (identifier / join key, not a predictor), 12 predictors, casual (target).
DROP = ["instant", "registered", "cnt"]
hour_rep = hour_rep.drop(columns=DROP)
hour_ana = hour_ana.drop(columns=DROP)

for name, df in [("reporting_set_hour", hour_rep), ("analysis_set_hour", hour_ana)]:
    p = os.path.join(OUT[name], name + ".csv")
    df.to_csv(p, index=False, date_format="%Y-%m-%d")
    with open(p, "rb") as f: h = hashlib.sha256(f.read()).hexdigest()
    print(f"{name:22s} rows={len(df):6d}  cols={df.shape[1]:2d}  sha256={h}")

report_dates.dt.strftime("%Y-%m-%d").to_csv(os.path.join(OUT["reporting_set_hour"], "reporting_set_dates.txt"),
                                            index=False, header=False)

print("\n--- split check ---")
print("days total", len(day), "| reporting days", len(report_dates),
      f"({len(report_dates)/len(day):.1%})")
print("hours total", len(hour), "| reporting", len(hour_rep),
      f"({len(hour_rep)/len(hour):.1%})", "| analysis", len(hour_ana))
print("date overlap:", set(hour_rep.dteday) & set(hour_ana.dteday))
print("casual mean  rep %.1f  ana %.1f" % (hour_rep.casual.mean(), hour_ana.casual.mean()))
print("columns:", list(hour_ana.columns))
