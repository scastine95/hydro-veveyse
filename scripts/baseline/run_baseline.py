"""
Applied hydrology - Veveyse catchment - Baseline model run
"""
#%% 0. Imports and configuration
import os, sys
PROJECT_ROOT = r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Hydrology\02_Exercises\Final model"
SCENARIO     = "baseline"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join("scripts", SCENARIO))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lumped_model_baseline import (run_lumped, kge, nse, nse_log, bias,
                           all_metrics, water_balance)

AREA_KM2 = 64.43   # catchment area (Veveyse)

# File paths 
OBS_PATH = os.path.join("data", "CAMELS_CH_obs_based_2486.csv")
SIM_PATH = os.path.join("data", "CAMELS_CH_sim_based_2486.csv")

OUT_DIR = os.path.join("outputs", SCENARIO)
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Working directory : {os.getcwd()}")
print(f"Reading data from  : {os.path.abspath('data')}")
print(f"Writing outputs to : {os.path.abspath(OUT_DIR)}")

# Periods
FULL_START = pd.Timestamp("1981-01-01")
WARMUP_END = pd.Timestamp("1982-12-31")
CAL_START  = pd.Timestamp("1983-01-01")
CAL_END    = pd.Timestamp("2009-12-31")
VAL_START  = pd.Timestamp("2010-01-01")
VAL_END    = pd.Timestamp("2020-12-31")

# Plot colours
C_OBS    = "#2E8B57"
C_MOD    = "#8A2BE2"
C_CAMELS = "#D97706"
C_PRECIP = "#1E90FF"
C_LINE   = "#333333"
C_CAL    = "#8A2BE2"
C_VAL    = "#D97706"

#%% 1. Load CSVs
obs = pd.read_csv(OBS_PATH)
sim = pd.read_csv(SIM_PATH)

obs["date"] = pd.to_datetime(obs["date"], dayfirst=True)
sim["date"] = pd.to_datetime(sim["date"], dayfirst=True)

obs = obs.rename(columns={
    "discharge_vol(m3/s)":    "Qobs_m3s",
    "discharge_spec(mm/d)":   "Qobs_mmd",
    "precipitation(mm/d)":    "P_station",        
    "temperature_mean(degC)": "T_mean",
    "swe(mm)":                "SWE_obs",
})
sim = sim.rename(columns={
    "discharge_vol_sim(m3/s)":  "Qsim_camels_m3s",   
    "discharge_spec_sim(mm/d)": "Qsim_camels_mmd",   
    "precipitation_sim(mm/d)":  "P_camels",          
    "temperature_sim(degC)":    "T_sim",            
    "pet_sim(mm/d)":            "PET_camels",        
})

df = pd.merge(
    obs[["date", "Qobs_m3s", "Qobs_mmd", "P_station", "T_mean", "SWE_obs"]],
    sim[["date", "Qsim_camels_m3s", "Qsim_camels_mmd",
         "P_camels", "T_sim", "PET_camels"]],
    on="date", how="inner",
)

mask_full = (df["date"] >= FULL_START) & (df["date"] <= VAL_END)
df_full = df.loc[mask_full].sort_values("date").reset_index(drop=True)
dates = df_full["date"].values

mask_warmup = ((df_full["date"] >= FULL_START) & (df_full["date"] <= WARMUP_END)).values
mask_cal    = ((df_full["date"] >= CAL_START)  & (df_full["date"] <= CAL_END)).values
mask_val    = ((df_full["date"] >= VAL_START)  & (df_full["date"] <= VAL_END)).values

print(f"Full period : {df_full['date'].min().date()} → {df_full['date'].max().date()} ({len(df_full)} days)")
print(f"  Warmup    : {mask_warmup.sum():>5} days")
print(f"  Calibration: {mask_cal.sum():>5} days")
print(f"  Validation: {mask_val.sum():>5} days")

#%% 1b. Precipitation forcing HOMOGENEITY check 

Pc_full = df_full["P_camels"].values
Ps_full = df_full["P_station"].values
dts_full = pd.to_datetime(df_full["date"]).values

mask_pp = ~(np.isnan(Pc_full) | np.isnan(Ps_full))
Pc = Pc_full[mask_pp]; Ps = Ps_full[mask_pp]; dts_pp = dts_full[mask_pp]
cum_c = np.cumsum(Pc); cum_s = np.cumsum(Ps)

mid = len(cum_s) // 2
slope_h1 = np.polyfit(cum_s[:mid], cum_c[:mid], 1)[0]
slope_h2 = np.polyfit(cum_s[mid:], cum_c[mid:], 1)[0]
overall  = cum_c[-1] / cum_s[-1]
print("\n--- Precipitation homogeneity (double-mass CAMELS vs station) ---")
print(f"  Overall CAMELS/station ratio             : {overall:.3f}")
print(f"  Double-mass slope, first-half period     : {slope_h1:.3f}")
print(f"  Double-mass slope, second-half period    : {slope_h2:.3f}")
print(f"  Relative change between halves           : {(slope_h2 - slope_h1)/slope_h1*100:+.1f} %")
print("  (A relative change > ~5% suggests non-homogeneity in one of the series.)")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5))

axA.plot(dts_pp, cum_c, color=C_CAMELS, lw=1.3, label="CAMELS (interp. obs)")
axA.plot(dts_pp, cum_s, color=C_PRECIP, lw=1.3, label="VEV station")
axA.set_xlabel("Date"); axA.set_ylabel("Cumulative precipitation [mm]")
axA.set_title("Cumulative precipitation over time")
axA.legend(loc="upper left"); axA.grid(alpha=0.3)

axB.plot(cum_s, cum_c, color=C_LINE, lw=1.3, label="double-mass curve")
lim = max(cum_s[-1], cum_c[-1]) * 1.05
axB.plot([0, lim], [0, lim], color="red", lw=0.8, ls="--", label="1:1")
axB.plot(cum_s[:mid], np.polyval(np.polyfit(cum_s[:mid], cum_c[:mid], 1), cum_s[:mid]),
         color=C_CAL, lw=1.0, ls=":", label=f"1st-half fit (slope {slope_h1:.3f})")
axB.plot(cum_s[mid:], np.polyval(np.polyfit(cum_s[mid:], cum_c[mid:], 1), cum_s[mid:]),
         color=C_VAL, lw=1.0, ls=":", label=f"2nd-half fit (slope {slope_h2:.3f})")
axB.set_xlabel("Cumulative station precipitation [mm]")
axB.set_ylabel("Cumulative CAMELS precipitation [mm]")
axB.set_xlim(0, lim); axB.set_ylim(0, lim)
axB.set_title("Double-mass curve  (straight = homogeneous; kink = inhomogeneity)")
axB.legend(loc="upper left", fontsize=8); axB.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_precip_homogeneity.png"), dpi=150, bbox_inches="tight")

#%% 2. Model input arrays and helpers
P   = df_full["P_camels"].values
T   = df_full["T_mean"].values
PET = df_full["PET_camels"].values
Qobs_mmd = df_full["Qobs_mmd"].values

def score_run(Qsim, Qobs, mask_cal, mask_val):
    return {
        "KGE_cal": kge(Qobs[mask_cal], Qsim[mask_cal]),
        "KGE_val": kge(Qobs[mask_val], Qsim[mask_val]),
    }

def run_and_score(params, P, T, PET, Qobs, mask_cal, mask_val,
                  swe0=0.0, s0=75.0):
    out = run_lumped(P, T, PET, swe0=swe0, s0=s0, **params)
    return score_run(out["q"], Qobs, mask_cal, mask_val), out

# Parameter dictionaries
# Baseline = reference point for OAT sensitivity (starting guess).
baseline_params = dict(
    k=0.10, s_max=150.0, mf=4.0, t_melt=0.0,
    t_min=0.0, t_max=2.0, icep_threshold=1.0, beta_quick=0.0,
)
# Final = calibrated set produced by the OAT → 2D grid 
# These are the values whose performance and robustness will be evaluated
final_params = dict(
    k=0.20, s_max=50.0, mf=3.0, t_melt=1.0,
    t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0,
)

#%% 3. Baseline run
baseline_scores, baseline_out = run_and_score(
    baseline_params, P, T, PET, Qobs_mmd, mask_cal, mask_val,
    swe0=0.0, s0=75.0,
)
print("\n--- Baseline performance (KGE) ---")
print(f"           {'CAL':>10}   {'VAL':>10}")
print(f"  KGE     {baseline_scores['KGE_cal']:>+10.3f}   {baseline_scores['KGE_val']:>+10.3f}")

#%% 4. OAT sensitivity sweep (calibration-driving)
sweeps = {
    "k":              [0.02, 0.05, 0.10, 0.20, 0.40],
    "s_max":          [50, 100, 150, 250, 400, 600],
    "mf":             [1.0, 2.5, 4.0, 6.0, 8.0, 12.0],
    "t_melt":         [-2.0, -1.0, 0.0, 1.0, 2.0],
    "t_min":          [-3.0, -2.0, -1.0, 0.0, 1.0],
    "t_max":          [1.0, 2.0, 3.0, 4.0, 5.0],
    "icep_threshold": [0.0, 0.5, 1.0, 2.0, 4.0],
    "beta_quick":     [0.0, 0.05, 0.10, 0.20, 0.30],
}

rows = [{"param": "baseline", "value": np.nan, **baseline_scores}]
for param, values in sweeps.items():
    for v in values:
        p = baseline_params.copy()
        p[param] = v
        scores, _ = run_and_score(p, P, T, PET, Qobs_mmd, mask_cal, mask_val,
                                  swe0=0.0, s0=75.0)
        rows.append({"param": param, "value": v, **scores})
sens = pd.DataFrame(rows)
print(f"\n--- OAT sweep complete ({len(sens)} runs) ---")

#%% 5. OAT small multiples
params_list = list(sweeps.keys())
n_params    = len(params_list)
n_cols      = 3
n_rows      = int(np.ceil(n_params / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.0 * n_rows), sharey=False)
axes = axes.flatten()
for i, param in enumerate(params_list):
    ax = axes[i]
    sub = sens[sens["param"] == param].sort_values("value")
    ax.plot(sub["value"], sub["KGE_cal"], "o-",  color=C_MOD,    label="KGE (cal)")
    ax.plot(sub["value"], sub["KGE_val"], "s--", color=C_CAMELS, label="KGE (val)", alpha=0.75)
    ax.axvline(baseline_params[param], color=C_LINE, lw=0.8, ls="--", alpha=0.6)
    ax.axhline(0.0, color=C_LINE, lw=0.5, alpha=0.3)
    ax.set_title(f"{param}  (baseline = {baseline_params[param]})")
    ax.set_xlabel(param); ax.set_ylabel("KGE")
    ax.set_ylim(0.0, 1.0); ax.grid(alpha=0.3)
    if i == 0: ax.legend(loc="lower right", fontsize=8)
for j in range(n_params, len(axes)):
    axes[j].axis("off")
plt.suptitle("OAT sensitivity: KGE vs parameter value", fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sensitivity_sweeps.png"), dpi=150, bbox_inches="tight")

#%% 6. Tornado plot
tornado = (
    sens[sens["param"] != "baseline"]
    .groupby("param")["KGE_cal"]
    .agg(lo="min", hi="max")
    .assign(swing=lambda d: d["hi"] - d["lo"])
    .sort_values("swing", ascending=True)
)
baseline_kge = baseline_scores["KGE_cal"]
fig, ax = plt.subplots(figsize=(8, 0.6 * len(tornado) + 1))
y = np.arange(len(tornado))
ax.barh(y, tornado["hi"] - tornado["lo"], left=tornado["lo"],
        color=C_MOD, alpha=0.75, edgecolor=C_LINE)
ax.axvline(baseline_kge, color=C_LINE, lw=1.5, ls="--",
           label=f"baseline KGE = {baseline_kge:+.2f}")
ax.set_yticks(y); ax.set_yticklabels(tornado.index)
ax.set_xlabel("KGE (calibration) — range across OAT sweep")
ax.set_title("Parameter sensitivity — swing in KGE_cal (tornado)")
ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sensitivity_tornado.png"), dpi=150)
print("\n--- Tornado (parameter importance) ---")
print(tornado[["lo", "hi", "swing"]].round(3).sort_values("swing", ascending=False).to_string())

#%% 7. 2D grid (k × s_max)
k_grid    = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
smax_grid = [50, 100, 150, 200, 300, 400]
grid_fixed = {k_: v_ for k_, v_ in final_params.items() if k_ not in ("k", "s_max")}

KGE_cal_grid = np.full((len(smax_grid), len(k_grid)), np.nan)
KGE_val_grid = np.full((len(smax_grid), len(k_grid)), np.nan)
for i, smax in enumerate(smax_grid):
    for j, k_ in enumerate(k_grid):
        p = dict(k=k_, s_max=smax, **grid_fixed)
        sc, _ = run_and_score(p, P, T, PET, Qobs_mmd, mask_cal, mask_val,
                              swe0=0.0, s0=75.0)
        KGE_cal_grid[i, j] = sc["KGE_cal"]
        KGE_val_grid[i, j] = sc["KGE_val"]

i_best, j_best = np.unravel_index(np.nanargmax(KGE_cal_grid), KGE_cal_grid.shape)
print(f"\n--- 2D grid best cell: k={k_grid[j_best]}, s_max={smax_grid[i_best]}, "
      f"KGE_cal={KGE_cal_grid[i_best, j_best]:+.3f}, KGE_val={KGE_val_grid[i_best, j_best]:+.3f} ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
vmin = min(np.nanmin(KGE_cal_grid), np.nanmin(KGE_val_grid))
vmax = max(np.nanmax(KGE_cal_grid), np.nanmax(KGE_val_grid))
for ax, grid, title in [(ax1, KGE_cal_grid, "KGE — calibration"),
                         (ax2, KGE_val_grid, "KGE — validation")]:
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(k_grid))); ax.set_xticklabels(k_grid)
    ax.set_yticks(range(len(smax_grid))); ax.set_yticklabels(smax_grid)
    ax.set_xlabel("k"); ax.set_ylabel("s_max [mm]"); ax.set_title(title)
    ax.plot(j_best, i_best, marker="*", markersize=22,
            markerfacecolor="red", markeredgecolor="white", markeredgewidth=1.5)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v < 0.5 * (vmin + vmax) else "black", fontsize=8)
    plt.colorbar(im, ax=ax, label="KGE")
plt.suptitle("2D parameter sensitivity: k × s_max (red star = best KGE_cal)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sensitivity_2d_grid.png"), dpi=150, bbox_inches="tight")

# ======================================================================
#                      FINAL EVALUATION SECTION
# ======================================================================

#%% 8. Full metrics suite on the FINAL calibrated parameter set
final_scores, final_out = run_and_score(
    final_params, P, T, PET, Qobs_mmd, mask_cal, mask_val, swe0=0.0, s0=75.0,
)
Qmod_mmd = final_out["q"]

print("\n" + "=" * 70)
print(" FINAL EVALUATION on calibrated parameter set")
print("=" * 70)
print("\n--- Calibrated parameters ---")
for k_, v_ in final_params.items():
    print(f"  {k_:<16} = {v_}")

cal_metrics = all_metrics(Qobs_mmd[mask_cal], Qmod_mmd[mask_cal])
val_metrics = all_metrics(Qobs_mmd[mask_val], Qmod_mmd[mask_val])

metrics_df = pd.DataFrame({"Calibration": cal_metrics, "Validation": val_metrics})
print("\n--- Full metrics suite (KGE = calibration driver; others = diagnostics) ---")
print(metrics_df.round(3).to_string())

# Water balance 
wb = water_balance(
    P[mask_cal],
    {kk: vv[mask_cal] if hasattr(vv, "__len__") else vv
     for kk, vv in final_out.items() if kk != "swe_end" and kk != "s_end"}
    | {"swe_end": final_out["swe"][mask_cal][-1],
       "s_end":   final_out["s"][mask_cal][-1]},
    swe0=final_out["swe"][mask_warmup][-1],
    s0=final_out["s"][mask_warmup][-1],
)
print("\n--- Water balance, calibration slice [mm total] ---")
for kk, vv in wb.items():
    print(f"   {kk:10s} = {vv:+10.2f}")

#%% 9. Cal vs Val bar chart 
metrics_skill = ["KGE", "NSE", "NSE-log"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5),
                                gridspec_kw={"width_ratios": [3, 1]})
x = np.arange(len(metrics_skill))
w = 0.38
cal_vals = [cal_metrics[m] for m in metrics_skill]
val_vals = [val_metrics[m] for m in metrics_skill]
ax1.bar(x - w/2, cal_vals, w, color=C_CAL, label="Calibration (1983-2009)")
ax1.bar(x + w/2, val_vals, w, color=C_VAL, label="Validation (2010-2020)")
ax1.axhline(0, color=C_LINE, lw=0.6)
ax1.set_xticks(x); ax1.set_xticklabels(metrics_skill)
ax1.set_ylabel("metric value")
ax1.set_ylim(min(-0.2, min(cal_vals + val_vals) - 0.05), 1.0)
ax1.set_title("Model skill — calibration vs validation (KGE drives calibration)")
for xi, cv, vv in zip(x, cal_vals, val_vals):
    ax1.text(xi - w/2, cv + 0.02, f"{cv:+.3f}", ha="center", fontsize=9)
    ax1.text(xi + w/2, vv + 0.02, f"{vv:+.3f}", ha="center", fontsize=9)
ax1.legend(loc="lower right"); ax1.grid(axis="y", alpha=0.3)

# Bias panel (separate because it's in %)
ax2.bar([0 - w/2], [cal_metrics["Bias [%]"]], w, color=C_CAL)
ax2.bar([0 + w/2], [val_metrics["Bias [%]"]], w, color=C_VAL)
ax2.axhline(0, color=C_LINE, lw=0.6)
ax2.set_xticks([0]); ax2.set_xticklabels(["Bias"])
ax2.set_ylabel("Bias [%]"); ax2.set_title("Volume bias")
ax2.text(-w/2, cal_metrics["Bias [%]"] + 0.3,
         f"{cal_metrics['Bias [%]']:+.1f}%", ha="center", fontsize=9)
ax2.text( w/2, val_metrics["Bias [%]"] + 0.3,
         f"{val_metrics['Bias [%]']:+.1f}%", ha="center", fontsize=9)
ax2.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_metrics_cal_vs_val.png"), dpi=150)

#%% 10. Scatter plot Qobs vs Qmod (log-log)

fig, (axc, axv) = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for ax, m, label in [(axc, mask_cal, "Calibration (1983-2009)"),
                      (axv, mask_val, "Validation (2010-2020)")]:
    o = Qobs_mmd[m]; s = Qmod_mmd[m]
    valid = ~(np.isnan(o) | np.isnan(s))
    o = o[valid]; s = s[valid]
    floor = 1e-3
    ax.scatter(np.maximum(o, floor), np.maximum(s, floor),
               s=5, alpha=0.3, color=C_MOD, edgecolor="none")
    lim_hi = max(np.nanmax(o), np.nanmax(s)) * 1.1
    ax.plot([floor, lim_hi], [floor, lim_hi], color=C_LINE, lw=1.2, ls="--", label="1:1")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(floor, lim_hi); ax.set_ylim(floor, lim_hi)
    ax.set_xlabel("Qobs [mm/d]"); ax.set_ylabel("Qmod [mm/d]")
    ax.set_title(label)
    ax.legend(loc="upper left"); ax.grid(which="both", alpha=0.3)
    kge_v = kge(o, s); nse_v = nse(o, s)
    ax.text(0.98, 0.02, f"KGE={kge_v:+.2f}\nNSE={nse_v:+.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
plt.suptitle("Scatter: observed vs modelled daily discharge (log-log)", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_scatter.png"), dpi=150, bbox_inches="tight")

#%% 11. Residual analysis

residuals = Qmod_mmd - Qobs_mmd
valid_all = ~(np.isnan(Qobs_mmd) | np.isnan(Qmod_mmd))
dates_dt = df_full["date"].values

m_cv = (mask_cal | mask_val) & valid_all
dt_cv  = df_full["date"].values[m_cv]
res_cv = residuals[m_cv]
qob_cv = Qobs_mmd[m_cv]
mo_cv  = pd.DatetimeIndex(df_full["date"].values[m_cv]).month

fig, axes = plt.subplots(3, 1, figsize=(13, 10))

# (a) residuals vs time
ax = axes[0]
ax.scatter(dt_cv, res_cv, s=3, alpha=0.25, color=C_MOD, edgecolor="none",
           label="daily residual")
roll = pd.Series(res_cv, index=pd.DatetimeIndex(dt_cv)).rolling("365D").mean()
ax.plot(roll.index, roll.values, color=C_LINE, lw=1.2, label="365-day rolling mean")
ax.axhline(0, color="black", lw=0.6)
ax.axvline(np.datetime64(VAL_START), color=C_VAL, lw=1.0, ls="--",
           label="cal / val boundary")
ax.set_ylabel("Residual Qmod−Qobs [mm/d]")
ax.set_title("Residuals over time — look for trends, regime shifts, outliers")
ax.legend(loc="upper left"); ax.grid(alpha=0.3)

# (b) residuals vs Qobs 
ax = axes[1]
qob_pos = np.maximum(qob_cv, 1e-3)
ax.scatter(qob_pos, res_cv, s=3, alpha=0.25, color=C_MOD, edgecolor="none")
ax.set_xscale("log")
ax.axhline(0, color="black", lw=0.6)
ax.set_xlabel("Qobs [mm/d]"); ax.set_ylabel("Residual [mm/d]")
ax.set_title("Residuals vs observed flow — does bias depend on magnitude?")
ax.grid(which="both", alpha=0.3)

# (c) residuals by calendar month 
ax = axes[2]
data_per_month = [res_cv[mo_cv == m] for m in range(1, 13)]
bp = ax.boxplot(data_per_month, positions=range(1, 13), widths=0.6,
                showfliers=False, patch_artist=True,
                boxprops=dict(facecolor=C_MOD, alpha=0.55, edgecolor=C_LINE),
                medianprops=dict(color=C_LINE, lw=1.4))
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
ax.set_xlabel("Calendar month")
ax.set_ylabel("Residual [mm/d]")
ax.set_title("Residuals by month — seasonal bias (outliers hidden for readability)")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_residuals.png"), dpi=150, bbox_inches="tight")

#%% 12. Multiple event hydrographs with per-event metrics

EVENTS = [
    ("Autumn flood",        pd.Timestamp("1984-09-01"), pd.Timestamp("1984-11-30")),
    ("Summer convective",   pd.Timestamp("2010-08-04"), pd.Timestamp("2010-09-03")),
    ("Summer drought",      pd.Timestamp("2003-06-01"), pd.Timestamp("2003-09-30")),
    ("Spring snowmelt",     pd.Timestamp("2009-03-01"), pd.Timestamp("2009-05-31")),
]

conv = AREA_KM2 / 86.4       # mm/d → m³/s
Qobs_m3s = df_full["Qobs_m3s"].values
Qmod_m3s = Qmod_mmd * conv

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
event_rows = []
for ax, (lab, a, b) in zip(axes.flat, EVENTS):
    m = (dates >= np.datetime64(a)) & (dates <= np.datetime64(b))
    dt_i = dates[m]
    qo_i = Qobs_m3s[m]; qm_i = Qmod_m3s[m]; P_i = P[m]
    # Per-event metrics (on mm/d — same as the overall metrics, slice-level)
    met = all_metrics(Qobs_mmd[m], Qmod_mmd[m])
    event_rows.append({"event": lab, "start": a.date(), "end": b.date(), **met})

    ax.plot(dt_i, qo_i, color=C_OBS, lw=1.1, label="Qobs")
    ax.plot(dt_i, qm_i, color=C_MOD, lw=1.1, label="Qmod", alpha=0.85)
    ymax_Q = np.nanmax([np.nanmax(qo_i), np.nanmax(qm_i)]) * 1.15
    if not np.isfinite(ymax_Q) or ymax_Q <= 0: ymax_Q = 1.0
    ax.set_ylim(0, ymax_Q)
    ax.set_ylabel("Q [m³/s]")
    ax.set_title(f"{lab}   ({a.date()} → {b.date()})")
    axP = ax.twinx()
    axP.bar(dt_i, P_i, color=C_PRECIP, width=1.0, alpha=0.55)
    ymax_P = np.nanmax(P_i) * 1.1 if np.nanmax(P_i) > 0 else 1.0
    axP.set_ylim(ymax_P * 4, 0)
    axP.set_ylabel("P [mm/d]", color=C_PRECIP)
    axP.tick_params(axis="y", colors=C_PRECIP)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for lbl in ax.get_xticklabels(): lbl.set_rotation(0)
    # Annotation box with per-event metrics
    txt = (f"KGE={met['KGE']:+.2f}\nNSE={met['NSE']:+.2f}\n"
           f"NSE-log={met['NSE-log']:+.2f}\nBias={met['Bias [%]']:+.0f}%")
    ax.text(0.01, 0.98, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=8, fontweight="bold", color="black",
            zorder=10,
            bbox=dict(facecolor="white", alpha=0.95, edgecolor="0.3",
                       linewidth=0.6))
    if ax is axes.flat[0]:
        ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_events_multi.png"), dpi=150, bbox_inches="tight")

events_df = pd.DataFrame(event_rows).set_index("event")
print("\n--- Per-event metrics ---")
print(events_df[["start", "end", "KGE", "NSE", "NSE-log", "Bias [%]"]]
      .round({"KGE": 3, "NSE": 3, "NSE-log": 3, "Bias [%]": 1})
      .to_string())

#%% 13. Robustness sensitivity around the CALIBRATED point

def build_robust_sweeps(cv):
    """Narrow perturbation grids centered on the calibrated value cv."""
    s = {}
    # Multiplicative perturbations (±15%, ±30%) for strictly positive params
    for p in ("k", "s_max", "mf", "icep_threshold"):
        s[p] = [round(cv[p] * f, 4) for f in [0.70, 0.85, 1.00, 1.15, 1.30]]
    # Additive perturbations (°C) for the temperature parameters
    for p in ("t_melt", "t_min", "t_max"):
        s[p] = [round(cv[p] + d, 2) for d in [-1.0, -0.5, 0.0, 0.5, 1.0]]
    # beta_quick: additive offsets, clipped to [0, 1], de-duplicated
    b = cv["beta_quick"]
    s["beta_quick"] = sorted(set(round(max(0.0, min(1.0, b + d)), 3)
                                 for d in [-0.10, -0.05, 0.0, 0.05, 0.10]))
    return s

robust_sweeps = build_robust_sweeps(final_params)

rrows = []
rrows.append({"param": "calibrated", "value": np.nan,
              "KGE_cal": final_scores["KGE_cal"], "KGE_val": final_scores["KGE_val"]})
for param, values in robust_sweeps.items():
    for v in values:
        p = final_params.copy()
        p[param] = v
        sc, _ = run_and_score(p, P, T, PET, Qobs_mmd, mask_cal, mask_val,
                              swe0=0.0, s0=75.0)
        rrows.append({"param": param, "value": v, **sc})
robust = pd.DataFrame(rrows)

n_params_r = len(robust_sweeps)
n_cols_r   = 3
n_rows_r   = int(np.ceil(n_params_r / n_cols_r))
fig, axes = plt.subplots(n_rows_r, n_cols_r, figsize=(14, 3.0 * n_rows_r))
axes = axes.flatten()
for i, (param, values) in enumerate(robust_sweeps.items()):
    ax = axes[i]
    sub = robust[robust["param"] == param].sort_values("value")
    ax.plot(sub["value"], sub["KGE_cal"], "o-",  color=C_CAL, label="KGE (cal)")
    ax.plot(sub["value"], sub["KGE_val"], "s--", color=C_VAL, label="KGE (val)", alpha=0.8)
    ax.axvline(final_params[param], color=C_LINE, lw=1.2, ls="--", alpha=0.7,
               label=f"calibrated = {final_params[param]}")
    ax.axhline(final_scores["KGE_cal"], color=C_CAL, lw=0.6, alpha=0.4)
    ax.set_title(f"{param}  (calibrated = {final_params[param]})")
    ax.set_xlabel(param); ax.set_ylabel("KGE")
    # Narrow y range to zoom in on robustness, not absolute performance
    y_center = final_scores["KGE_cal"]
    ax.set_ylim(y_center - 0.25, y_center + 0.05)
    ax.grid(alpha=0.3)
    if i == 0: ax.legend(loc="lower right", fontsize=7)
for j in range(n_params_r, len(axes)):
    axes[j].axis("off")
plt.suptitle("Robustness around the calibrated parameter set "
             "(narrow perturbations, KGE)",
             fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_robustness.png"), dpi=150, bbox_inches="tight")

robust_swing = (
    robust[robust["param"] != "calibrated"]
    .groupby("param")["KGE_cal"]
    .agg(lo="min", hi="max")
    .assign(swing=lambda d: d["hi"] - d["lo"])
    .sort_values("swing", ascending=False)
)
print("\n--- Robustness of the calibrated point (swing in KGE_cal under small perturbations) ---")
print(robust_swing.round(4).to_string())
print("Smaller swing = more robust to small changes in that parameter.")

#%% 14. Water balance (1983–2020) 
mask_post_warmup = mask_cal | mask_val
start_idx = int(np.argmax(mask_post_warmup))
end_idx   = len(mask_post_warmup) - 1 - int(np.argmax(mask_post_warmup[::-1]))
n_days    = end_idx - start_idx + 1
n_years   = n_days / 365.25

s_start   = float(final_out["s"][start_idx - 1])   if start_idx > 0 else 75.0
swe_start = float(final_out["swe"][start_idx - 1]) if start_idx > 0 else 0.0

P_in     = float(np.sum(P[start_idx:end_idx + 1]))
Q_mod    = float(np.sum(final_out["q"][start_idx:end_idx + 1]))
ET_soil  = float(np.sum(final_out["et_actual"][start_idx:end_idx + 1]))
E_icep   = float(np.sum(final_out["evap_icep"][start_idx:end_idx + 1]))
dS       = float(final_out["s"][end_idx]   - s_start)
dSWE     = float(final_out["swe"][end_idx] - swe_start)
residual = P_in - (Q_mod + ET_soil + E_icep + dS + dSWE)

Q_obs_total = float(np.nansum(Qobs_mmd[start_idx:end_idx + 1]))
ET_ref      = P_in - Q_obs_total

# 4-column water-balance table
wb_rows = [
    ("P_in",     P_in,     P_in / n_years,     100.0),
    ("Q_out",    Q_mod,    Q_mod / n_years,    100 * Q_mod / P_in),
    ("ET_soil",  ET_soil,  ET_soil / n_years,  100 * ET_soil / P_in),
    ("E_icep",   E_icep,   E_icep / n_years,   100 * E_icep / P_in),
    ("dS",       dS,       dS / n_years,       100 * dS / P_in),
    ("dSWE",     dSWE,     dSWE / n_years,     100 * dSWE / P_in),
    ("Residual", residual, residual / n_years, 100 * residual / P_in),
]
wb_df = pd.DataFrame(wb_rows, columns=["Component", "Total [mm]",
                                       "Annual mean [mm/yr]", "Share of P [%]"]
                     ).set_index("Component")
wb_df.round(3).to_csv(os.path.join(OUT_DIR, "water_balance.csv"))
print(f"\n--- Water balance over 1983–2020 (post-warmup, {n_years:.1f} years) ---")
print(wb_df.round(1).to_string())

ET_mod_total_yr = (ET_soil + E_icep) / n_years
Q_mod_yr        = Q_mod / n_years
ET_ref_yr       = ET_ref / n_years
Q_obs_yr        = Q_obs_total / n_years
P_yr            = P_in / n_years

C_ET = "#80A868"; C_Q = "#1E90FF"
fig_wb, ax_wb = plt.subplots(figsize=(7, 5))
groups  = ["Observed reference\n(P − Qobs as ET)", "Baseline model"]
ET_vals = [ET_ref_yr, ET_mod_total_yr]
Q_vals  = [Q_obs_yr,  Q_mod_yr]
x_wb    = np.arange(len(groups))
w_wb    = 0.5

ax_wb.bar(x_wb, ET_vals, w_wb, color=C_ET, edgecolor="white",
          label="ET (soil + canopy)")
ax_wb.bar(x_wb, Q_vals,  w_wb, bottom=ET_vals, color=C_Q, edgecolor="white",
          label="Q (discharge)")

for i, (et, q) in enumerate(zip(ET_vals, Q_vals)):
    ax_wb.text(i, et / 2, f"ET\n{et:.0f} mm/yr", ha="center", va="center",
               fontsize=10, color="white", fontweight="bold")
    ax_wb.text(i, et + q / 2, f"Q\n{q:.0f} mm/yr", ha="center", va="center",
               fontsize=10, color="white", fontweight="bold")
    ax_wb.text(i, et + q + 25, f"P ≈ {et + q:.0f} mm/yr",
               ha="center", va="bottom", fontsize=9, color=C_LINE,
               fontweight="bold")

ax_wb.set_xticks(x_wb); ax_wb.set_xticklabels(groups)
ax_wb.set_ylabel("Water flux [mm/yr]")
ax_wb.set_title("Mean annual water balance (1983–2020)\nBaseline model vs observed reference",
                fontweight="bold")
ax_wb.legend(loc="upper right", frameon=False)
ax_wb.set_ylim(0, max(sum(v) for v in zip(ET_vals, Q_vals)) * 1.18)
ax_wb.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_water_balance.png"), dpi=150,
            bbox_inches="tight")

print(f"\nET deficit vs observed reference: {ET_ref_yr - ET_mod_total_yr:+.0f} mm/yr "
      f"(model ET = {ET_mod_total_yr:.0f}, reference = {ET_ref_yr:.0f})")
print(f"Q excess vs observed:             {Q_mod_yr - Q_obs_yr:+.0f} mm/yr "
      f"(model Q  = {Q_mod_yr:.0f}, observed = {Q_obs_yr:.0f})")

plt.show()

# --- Exports ---
sens.to_csv(os.path.join(OUT_DIR, "sensitivity_results.csv"), index=False)
pd.DataFrame(KGE_cal_grid, index=smax_grid, columns=k_grid)\
  .rename_axis(index="s_max", columns="k").to_csv(os.path.join(OUT_DIR, "sensitivity_2d_grid_KGE_cal.csv"))
robust.to_csv(os.path.join(OUT_DIR, "robustness_results.csv"), index=False)
events_df.to_csv(os.path.join(OUT_DIR, "event_metrics.csv"))
metrics_df.to_csv(os.path.join(OUT_DIR, "final_metrics_cal_vs_val.csv"))

print(f"\nFiles written to {os.path.abspath(OUT_DIR)}:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")

# %%
