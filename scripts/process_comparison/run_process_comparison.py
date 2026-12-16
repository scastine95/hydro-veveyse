"""
Applied hydrology - Veveyse catchment - comparison of the impact of different hydrological processes
"""
#%% 0. Imports and configuration
import os, sys
PROJECT_ROOT = r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Hydrology\02_Exercises\Final model"
SCENARIO     = "process_comparison"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join("scripts", "baseline"))
sys.path.insert(0, os.path.join("scripts", SCENARIO))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lumped_model_baseline import run_lumped, all_metrics

AREA_KM2 = 64.43

# File paths 
OBS_PATH = os.path.join("data", "CAMELS_CH_obs_based_2486.csv")
SIM_PATH = os.path.join("data", "CAMELS_CH_sim_based_2486.csv")

OUT_DIR = os.path.join("outputs", SCENARIO)
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Working directory : {os.getcwd()}")
print(f"Reading data from  : {os.path.abspath('data')}")
print(f"Writing outputs to : {os.path.abspath(OUT_DIR)}")

FULL_START = pd.Timestamp("1981-01-01"); WARMUP_END = pd.Timestamp("1982-12-31")
CAL_START  = pd.Timestamp("1983-01-01"); CAL_END    = pd.Timestamp("2009-12-31")
VAL_START  = pd.Timestamp("2010-01-01"); VAL_END    = pd.Timestamp("2020-12-31")

#%% 1. Load data
obs = pd.read_csv(OBS_PATH); sim = pd.read_csv(SIM_PATH)
obs["date"] = pd.to_datetime(obs["date"], dayfirst=True)
sim["date"] = pd.to_datetime(sim["date"], dayfirst=True)
obs = obs.rename(columns={"discharge_vol(m3/s)": "Qobs_m3s",
                          "discharge_spec(mm/d)": "Qobs_mmd",
                          "precipitation(mm/d)": "P_station",
                          "temperature_mean(degC)": "T_mean",
                          "swe(mm)": "SWE_obs"})
sim = sim.rename(columns={"discharge_vol_sim(m3/s)": "Qsim_camels_m3s",
                          "discharge_spec_sim(mm/d)": "Qsim_camels_mmd",
                          "precipitation_sim(mm/d)": "P_camels",
                          "temperature_sim(degC)": "T_sim",
                          "pet_sim(mm/d)": "PET_camels"})
df = pd.merge(obs[["date","Qobs_m3s","Qobs_mmd","P_station","T_mean","SWE_obs"]],
              sim[["date","Qsim_camels_m3s","Qsim_camels_mmd","P_camels","T_sim","PET_camels"]],
              on="date", how="inner")

mask_full = (df["date"] >= FULL_START) & (df["date"] <= VAL_END)
df_full = df.loc[mask_full].sort_values("date").reset_index(drop=True)
dates = df_full["date"].values
mask_cal = ((df_full["date"] >= CAL_START) & (df_full["date"] <= CAL_END)).values
mask_val = ((df_full["date"] >= VAL_START) & (df_full["date"] <= VAL_END)).values

P        = df_full["P_camels"].values
T        = df_full["T_mean"].values
PET      = df_full["PET_camels"].values
Qobs_mmd = df_full["Qobs_mmd"].values

#%% 2. Calibrated parameters
final_params = dict(k=0.20, s_max=50.0, mf=3.0, t_melt=1.0,
                    t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0)


variants = {
    "Baseline (calibrated)":    dict(params=final_params,                              PET_scale=1.0),
    "No ET":                    dict(params=final_params,                              PET_scale=0.0),
    "No interception":          dict(params={**final_params, "icep_threshold": 0.0},   PET_scale=1.0),
    "No snow (all rain)":       dict(params={**final_params, "t_min": -100.0,
                                             "t_max": -99.0, "mf": 0.0},               PET_scale=1.0),
    "Quick runoff ON (β=0.2)":  dict(params={**final_params, "beta_quick": 0.2},       PET_scale=1.0),
}

#%% Run each variant and compute metrics
results = {}
for name, v in variants.items():
    PET_var = PET * v["PET_scale"]
    out = run_lumped(P, T, PET_var, swe0=0.0, s0=75.0, **v["params"])
    cal_m = all_metrics(Qobs_mmd[mask_cal], out["q"][mask_cal])
    val_m = all_metrics(Qobs_mmd[mask_val], out["q"][mask_val])
    results[name] = {"q": out["q"], "cal": cal_m, "val": val_m}

#%% Comparison table
rows = []
for name, r in results.items():
    rows.append({
        "Variant": name,
        "KGE_cal":    r["cal"]["KGE"],
        "NSE_cal":    r["cal"]["NSE"],
        "NSElog_cal": r["cal"]["NSE-log"],
        "Bias_cal":   r["cal"]["Bias [%]"],
        "KGE_val":    r["val"]["KGE"],
        "NSE_val":    r["val"]["NSE"],
        "NSElog_val": r["val"]["NSE-log"],
        "Bias_val":   r["val"]["Bias [%]"],
    })
comparison_df = pd.DataFrame(rows).set_index("Variant")
print("\n" + "=" * 90)
print(" PROCESS TOGGLE COMPARISON")
print("=" * 90)
print(comparison_df.round(2).to_string())

# Compute "change vs baseline" row for each metric
baseline_cal = results["Baseline (calibrated)"]["cal"]
print("\n--- Change in KGE_cal vs baseline ---")
for name, r in results.items():
    delta = r["cal"]["KGE"] - baseline_cal["KGE"]
    print(f"  {name:<32s} ΔKGE = {delta:+.3f}")

#%% Side-by-side hydrographs for an illustrative year
EVENT_START = pd.Timestamp("2004-10-01")
EVENT_END   = pd.Timestamp("2005-09-30")
m_evt = ((df_full["date"] >= EVENT_START) & (df_full["date"] <= EVENT_END)).values
dates_evt = df_full["date"].values[m_evt]
Qobs_evt_mmd = Qobs_mmd[m_evt]
P_evt = P[m_evt]

conv = AREA_KM2 / 86.4   # mm/d → m³/s
Qobs_evt_m3s = Qobs_evt_mmd * conv

C_OBS = "#2E8B57"; C_PRECIP = "#1E90FF"; C_LINE = "#333333"
variant_colors = ["#8A2BE2", "#D62728", "#2CA02C", "#1F77B4", "#FF7F0E"]

fig, axes = plt.subplots(3, 2, figsize=(15, 12))
for i, ((name, r), color) in enumerate(zip(results.items(), variant_colors)):
    ax = axes.flat[i]
    Qmod_evt_m3s = r["q"][m_evt] * conv
    ax.plot(dates_evt, Qobs_evt_m3s, color=C_OBS, lw=1.2, label="Qobs")
    ax.plot(dates_evt, Qmod_evt_m3s, color=color, lw=1.2, label=name, alpha=0.9)
    ymax_Q = np.nanmax([np.nanmax(Qobs_evt_m3s), np.nanmax(Qmod_evt_m3s)]) * 1.15
    if not np.isfinite(ymax_Q) or ymax_Q <= 0: ymax_Q = 1.0
    ax.set_ylim(0, ymax_Q)
    ax.set_ylabel("Q [m³/s]")
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    axP = ax.twinx()
    axP.bar(dates_evt, P_evt, color=C_PRECIP, width=1.0, alpha=0.4)
    ymax_P = np.nanmax(P_evt) * 1.1 if np.nanmax(P_evt) > 0 else 1.0
    axP.set_ylim(ymax_P * 4, 0)
    axP.set_ylabel("P [mm/d]", color=C_PRECIP)
    axP.tick_params(axis="y", colors=C_PRECIP)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for lbl in ax.get_xticklabels(): lbl.set_rotation(30)
    # Annotate metrics on calibration (full period)
    cal = r["cal"]
    txt = (f"Full cal:  KGE={cal['KGE']:+.2f}\n"
           f"NSE={cal['NSE']:+.2f}  Bias={cal['Bias [%]']:+.0f}%")
    ax.text(0.01, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=8, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

# KGE_cal bar chart summary
ax = axes.flat[5]
names = list(results.keys())
short_names = ["Baseline", "No ET", "No Icep", "No Snow", "+Quick"]
kge_vals = [results[n]["cal"]["KGE"] for n in names]
bias_vals = [results[n]["cal"]["Bias [%]"] for n in names]
x = np.arange(len(names))
w = 0.38
ax.bar(x - w/2, kge_vals, w, color=variant_colors, label="KGE_cal")
ax.set_xticks(x); ax.set_xticklabels(short_names, rotation=45, ha="right")
ax.set_ylabel("KGE (calibration)")
ax.set_title("KGE across process toggles", fontsize=11, fontweight="bold")
ax.axhline(0, color="black", lw=0.6)
ax.grid(axis="y", alpha=0.3)
for xi, v in zip(x - w/2, kge_vals):
    ax.text(xi, v + (0.02 if v > 0 else -0.08), f"{v:+.2f}", ha="center", fontsize=9)
# Also show bias as a second axis
axB = ax.twinx()
axB.plot(x, bias_vals, "o-", color="gray", markersize=8, label="Bias [%]")
axB.set_ylabel("Bias [%]", color="gray")
axB.tick_params(axis="y", colors="gray")
for xi, v in zip(x, bias_vals):
    axB.text(xi, v + 5, f"{v:+.0f}%", ha="center", color="gray", fontsize=8)

plt.suptitle(f"Process toggle analysis — illustrative water year "
             f"{EVENT_START.year}-{EVENT_END.year}  (same calibrated parameter set in all variants)",
             fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_process_toggles.png"), dpi=150, bbox_inches="tight")

# Export the comparison table
comparison_df.round(3).to_csv(os.path.join(OUT_DIR, "process_toggles_comparison.csv"))
print(f"\nFiles written to {os.path.abspath(OUT_DIR)}:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")

plt.show()

# %%
