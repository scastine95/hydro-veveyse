"""
Applied hydrology - Veveyse catchment - Field capacity + Grounwater  scenario run
"""
#%% 0. Imports and configuration
import os, sys
PROJECT_ROOT = r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Hydrology\02_Exercises\Final model"
SCENARIO     = "scenario_FC_GW"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join("scripts", SCENARIO))
import os
print(os.path.isdir(os.path.join("scripts", "scenario_FC_GW")))
print(os.listdir(os.path.join("scripts", "scenario_FC_GW")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lumped_model_scenario_FC_GW import (run_lumped, kge, nse, nse_log, bias,
                              all_metrics, water_balance)

AREA_KM2 = 64.43

# File paths 
OBS_PATH = os.path.join("data", "CAMELS_CH_obs_based_2486.csv")
SIM_PATH = os.path.join("data", "CAMELS_CH_sim_based_2486.csv")

OUT_DIR = os.path.join("outputs", SCENARIO)
os.makedirs(OUT_DIR, exist_ok=True)


print(f"Working directory : {os.getcwd()}")
print(f"Reading data from  : {os.path.abspath('data')}")
print(f"Writing outputs to : {os.path.abspath(OUT_DIR)}")

# Periods
FULL_START = pd.Timestamp("1981-01-01"); WARMUP_END = pd.Timestamp("1982-12-31")
CAL_START  = pd.Timestamp("1983-01-01"); CAL_END    = pd.Timestamp("2009-12-31")
VAL_START  = pd.Timestamp("2010-01-01"); VAL_END    = pd.Timestamp("2020-12-31")

# Colours
C_OBS = "#2E8B57"; C_MOD = "#8A2BE2"; C_CAMELS = "#D97706"
C_PRECIP = "#1E90FF"; C_LINE = "#333333"; C_CAL = "#8A2BE2"; C_VAL = "#D97706"

#%% 1. Load CSVs
obs = pd.read_csv(OBS_PATH); sim = pd.read_csv(SIM_PATH)
obs["date"] = pd.to_datetime(obs["date"], dayfirst=True)
sim["date"] = pd.to_datetime(sim["date"], dayfirst=True)
obs = obs.rename(columns={
    "discharge_vol(m3/s)": "Qobs_m3s", "discharge_spec(mm/d)": "Qobs_mmd",
    "precipitation(mm/d)": "P_station", "temperature_mean(degC)": "T_mean",
    "swe(mm)": "SWE_obs"})
sim = sim.rename(columns={
    "discharge_vol_sim(m3/s)": "Qsim_camels_m3s",
    "discharge_spec_sim(mm/d)": "Qsim_camels_mmd",
    "precipitation_sim(mm/d)": "P_camels",
    "temperature_sim(degC)": "T_sim", "pet_sim(mm/d)": "PET_camels"})
df = pd.merge(obs[["date","Qobs_m3s","Qobs_mmd","P_station","T_mean","SWE_obs"]],
              sim[["date","Qsim_camels_m3s","Qsim_camels_mmd","P_camels","T_sim","PET_camels"]],
              on="date", how="inner")

mask_full = (df["date"] >= FULL_START) & (df["date"] <= VAL_END)
df_full = df.loc[mask_full].sort_values("date").reset_index(drop=True)
dates = df_full["date"].values
mask_warmup = ((df_full["date"] >= FULL_START) & (df_full["date"] <= WARMUP_END)).values
mask_cal    = ((df_full["date"] >= CAL_START)  & (df_full["date"] <= CAL_END)).values
mask_val    = ((df_full["date"] >= VAL_START)  & (df_full["date"] <= VAL_END)).values

print(f"Full period : {df_full['date'].min().date()} → {df_full['date'].max().date()} ({len(df_full)} days)")
print(f"  Warmup/Cal/Val : {mask_warmup.sum()} / {mask_cal.sum()} / {mask_val.sum()} days")

#%% 2. Model input arrays, helpers and parameter dicts
P   = df_full["P_camels"].values
T   = df_full["T_mean"].values
PET = df_full["PET_camels"].values
Qobs_mmd = df_full["Qobs_mmd"].values

def score_run(Qsim, Qobs, mask_cal, mask_val):
    return {"KGE_cal": kge(Qobs[mask_cal], Qsim[mask_cal]),
            "KGE_val": kge(Qobs[mask_val], Qsim[mask_val])}

def run_and_score(params, swe0=0.0, s0=75.0, gw0=100.0):
    out = run_lumped(P, T, PET, swe0=swe0, s0=s0, gw0=gw0, **params)
    return score_run(out["q"], Qobs_mmd, mask_cal, mask_val), out

# this scenario adds the parameters f_perc and k_gw 
baseline_params = dict(
    k=0.3, s_max=150.0, mf=4.0, t_melt=0.0,
    t_min=0.0, t_max=2.0, icep_threshold=1.0, beta_quick=0.0,
    fc=40.0, k_perc=0.02, k_gw=0.05,
)

# Final = calibrated starter (refine after OAT + 2D grid).
final_params = dict(
    k=0.2, s_max=100.0, mf=3.0, t_melt=1.0,
    t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0,
    fc=50.0, k_perc=0.02, k_gw=0.005,
)

#%% 3. Baseline run
baseline_scores, baseline_out = run_and_score(baseline_params)
print("\n--- Baseline performance (KGE) ---")
print(f"  KGE_cal = {baseline_scores['KGE_cal']:+.3f}   KGE_val = {baseline_scores['KGE_val']:+.3f}")

#%% 4. OAT sensitivity sweep 
sweeps = {
    "k":              [0.05, 0.10, 0.20, 0.40, 0.60, 0.80],
    "s_max":          [50, 100, 150, 250, 400],
    "mf":             [1.0, 2.5, 4.0, 6.0, 8.0, 12.0],
    "t_melt":         [-2.0, -1.0, 0.0, 1.0, 2.0],
    "t_min":          [-3.0, -2.0, -1.0, 0.0, 1.0],
    "t_max":          [1.0, 2.0, 3.0, 4.0, 5.0],
    "icep_threshold": [0.0, 0.5, 1.0, 2.0, 4.0],
    "beta_quick":     [0.0, 0.05, 0.10, 0.20, 0.30],
    "fc":             [10, 20, 30, 40, 50, 70, 100],          # NEW
    "k_perc":         [0.005, 0.01, 0.02, 0.05, 0.10, 0.20],  # NEW
    "k_gw":           [0.005, 0.01, 0.02, 0.05, 0.10, 0.20],  # NEW
}

rows = [{"param": "baseline", "value": np.nan, **baseline_scores}]
for param, values in sweeps.items():
    for v in values:
        p = baseline_params.copy(); p[param] = v
        sc, _ = run_and_score(p)
        rows.append({"param": param, "value": v, **sc})
sens = pd.DataFrame(rows)
print(f"\n--- OAT sweep complete ({len(sens)} runs) ---")

#%% 5. OAT small multiples + tornado
params_list = list(sweeps.keys())
n_params = len(params_list); n_cols = 3; n_rows = int(np.ceil(n_params / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.0 * n_rows))
axes = axes.flatten()
for i, param in enumerate(params_list):
    ax = axes[i]
    sub = sens[sens["param"] == param].sort_values("value")
    ax.plot(sub["value"], sub["KGE_cal"], "o-",  color=C_MOD, label="KGE (cal)")
    ax.plot(sub["value"], sub["KGE_val"], "s--", color=C_CAMELS, label="KGE (val)", alpha=0.75)
    ax.axvline(baseline_params[param], color=C_LINE, lw=0.8, ls="--", alpha=0.6)
    ax.axhline(0.0, color=C_LINE, lw=0.5, alpha=0.3)
    ax.set_title(f"{param}  (baseline = {baseline_params[param]})")
    ax.set_xlabel(param); ax.set_ylabel("KGE"); ax.set_ylim(0.0, 1.0); ax.grid(alpha=0.3)
    if i == 0: ax.legend(loc="lower right", fontsize=8)
for j in range(n_params, len(axes)): axes[j].axis("off")
plt.suptitle("Option B (FC + GW) — OAT sensitivity (KGE)", fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "B_fig_sensitivity_sweeps.png"), dpi=150, bbox_inches="tight")

tornado = (sens[sens["param"] != "baseline"].groupby("param")["KGE_cal"]
           .agg(lo="min", hi="max").assign(swing=lambda d: d["hi"] - d["lo"])
           .sort_values("swing", ascending=True))
fig, ax = plt.subplots(figsize=(8, 0.6 * len(tornado) + 1))
y = np.arange(len(tornado))
ax.barh(y, tornado["hi"] - tornado["lo"], left=tornado["lo"],
        color=C_MOD, alpha=0.75, edgecolor=C_LINE)
ax.axvline(baseline_scores["KGE_cal"], color=C_LINE, lw=1.5, ls="--",
           label=f"baseline KGE = {baseline_scores['KGE_cal']:+.2f}")
ax.set_yticks(y); ax.set_yticklabels(tornado.index)
ax.set_xlabel("KGE (calibration) — range across OAT sweep")
ax.set_title("Option B (FC + GW) — parameter sensitivity (tornado)")
ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "B_fig_sensitivity_tornado.png"), dpi=150)
print("\n--- Tornado ---")
print(tornado[["lo", "hi", "swing"]].round(3).sort_values("swing", ascending=False).to_string())

#%% 6. 2D grid on the two slow-flow controls: fc × k_gw
# These two parameters were chosen as they shape the model's low-flow and recession behaviour
fc_grid   = [10, 20, 30, 40, 50, 70, 100]
kgw_grid  = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
grid_fixed = {kk: vv for kk, vv in final_params.items() if kk not in ("fc", "k_gw")}

KGE_cal_grid = np.full((len(fc_grid), len(kgw_grid)), np.nan)
KGE_val_grid = np.full((len(fc_grid), len(kgw_grid)), np.nan)
for i, fc_ in enumerate(fc_grid):
    for j, kgw in enumerate(kgw_grid):
        p = dict(fc=fc_, k_gw=kgw, **grid_fixed)
        sc, _ = run_and_score(p)
        KGE_cal_grid[i, j] = sc["KGE_cal"]; KGE_val_grid[i, j] = sc["KGE_val"]
i_best, j_best = np.unravel_index(np.nanargmax(KGE_cal_grid), KGE_cal_grid.shape)
print(f"\n--- 2D grid best cell: fc={fc_grid[i_best]}, k_gw={kgw_grid[j_best]}, "
      f"KGE_cal={KGE_cal_grid[i_best, j_best]:+.3f}, KGE_val={KGE_val_grid[i_best, j_best]:+.3f} ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
vmin = min(np.nanmin(KGE_cal_grid), np.nanmin(KGE_val_grid))
vmax = max(np.nanmax(KGE_cal_grid), np.nanmax(KGE_val_grid))
for ax, grid, title in [(ax1, KGE_cal_grid, "KGE — calibration"),
                        (ax2, KGE_val_grid, "KGE — validation")]:
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis",
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(kgw_grid))); ax.set_xticklabels(kgw_grid)
    ax.set_yticks(range(len(fc_grid)));  ax.set_yticklabels(fc_grid)
    ax.set_xlabel("k_gw"); ax.set_ylabel("fc"); ax.set_title(title)
    ax.plot(j_best, i_best, marker="*", markersize=22,
            markerfacecolor="red", markeredgecolor="white", markeredgewidth=1.5)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v < 0.5*(vmin+vmax) else "black", fontsize=8)
    plt.colorbar(im, ax=ax, label="KGE")
plt.suptitle("Option B (FC + GW) — 2D grid fc × k_gw (red star = best KGE_cal)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "B_fig_sensitivity_2d_grid.png"), dpi=150, bbox_inches="tight")

# ======================================================================
# FINAL EVALUATION
# ======================================================================
# Refine final_params here based on the 2D grid and OAT above <<<

#%% 7. Full metrics on the final calibrated set
final_scores, final_out = run_and_score(final_params)
Qmod_mmd = final_out["q"]

print("\n" + "=" * 70)
print(" FINAL EVALUATION — Option B (3-storage: FC + groundwater)")
print("=" * 70)
print("\n--- Calibrated parameters ---")
for kk, vv in final_params.items(): print(f"  {kk:<16} = {vv}")

cal_metrics = all_metrics(Qobs_mmd[mask_cal], Qmod_mmd[mask_cal])
val_metrics = all_metrics(Qobs_mmd[mask_val], Qmod_mmd[mask_val])
metrics_df = pd.DataFrame({"Calibration": cal_metrics, "Validation": val_metrics})
print("\n--- Full metrics suite ---")
print(metrics_df.round(3).to_string())

# Water balance (now including groundwater change dGW)
wb = water_balance(
    P[mask_cal],
    {kk: vv[mask_cal] if hasattr(vv, "__len__") else vv
     for kk, vv in final_out.items() if kk not in ("swe_end", "s_end", "gw_end")}
    | {"swe_end": final_out["swe"][mask_cal][-1],
       "s_end":   final_out["s"][mask_cal][-1],
       "gw_end":  final_out["gw"][mask_cal][-1]},
    swe0=final_out["swe"][mask_warmup][-1],
    s0=final_out["s"][mask_warmup][-1],
    gw0=final_out["gw"][mask_warmup][-1],
)
print("\n--- Water balance, calibration slice [mm total] ---")
for kk, vv in wb.items(): print(f"   {kk:10s} = {vv:+10.2f}")

#%% 8. Event-based analysis
EVENTS = [
    ("Summer convective",   pd.Timestamp("2010-08-04"), pd.Timestamp("2010-09-03")),
    ("Summer drought",      pd.Timestamp("2003-06-01"), pd.Timestamp("2003-09-30")),
    ("Autumn flood",        pd.Timestamp("1984-09-01"), pd.Timestamp("1984-11-30")),
    ("Spring snowmelt",     pd.Timestamp("2009-03-01"), pd.Timestamp("2009-05-31")),
]
conv = AREA_KM2 / 86.4
Qobs_m3s = df_full["Qobs_m3s"].values
Qmod_m3s = Qmod_mmd * conv

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
event_rows = []
for ax, (lab, a, b) in zip(axes.flat, EVENTS):
    m = (dates >= np.datetime64(a)) & (dates <= np.datetime64(b))
    dt_i = dates[m]; qo_i = Qobs_m3s[m]; qm_i = Qmod_m3s[m]; P_i = P[m]
    met = all_metrics(Qobs_mmd[m], Qmod_mmd[m])
    event_rows.append({"event": lab, "start": a.date(), "end": b.date(), **met})
    ax.plot(dt_i, qo_i, color=C_OBS, lw=1.1, label="Qobs")
    ax.plot(dt_i, qm_i, color=C_MOD, lw=1.1, label="Qmod", alpha=0.85)
    ymax_Q = np.nanmax([np.nanmax(qo_i), np.nanmax(qm_i)]) * 1.15
    if not np.isfinite(ymax_Q) or ymax_Q <= 0: ymax_Q = 1.0
    ax.set_ylim(0, ymax_Q); ax.set_ylabel("Q [m³/s]")
    ax.set_title(f"{lab}   ({a.date()} → {b.date()})")
    axP = ax.twinx(); axP.bar(dt_i, P_i, color=C_PRECIP, width=1.0, alpha=0.55)
    ymax_P = np.nanmax(P_i) * 1.1 if np.nanmax(P_i) > 0 else 1.0
    axP.set_ylim(ymax_P * 4, 0); axP.set_ylabel("P [mm/d]", color=C_PRECIP)
    axP.tick_params(axis="y", colors=C_PRECIP)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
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
plt.savefig(os.path.join(OUT_DIR, "B_fig_events_multi.png"), dpi=150, bbox_inches="tight")

events_df = pd.DataFrame(event_rows).set_index("event")
print("\n--- Per-event metrics (Option B, FC + GW) ---")
print(events_df[["start", "end", "KGE", "NSE", "NSE-log", "Bias [%]"]]
      .round({"KGE": 3, "NSE": 3, "NSE-log": 3, "Bias [%]": 1}).to_string())

plt.show()
sens.to_csv(os.path.join(OUT_DIR, "B_sensitivity_results.csv"), index=False)
events_df.to_csv(os.path.join(OUT_DIR, "B_event_metrics.csv"))
metrics_df.to_csv(os.path.join(OUT_DIR, "B_final_metrics_cal_vs_val.csv"))

print(f"\nFiles written to {os.path.abspath(OUT_DIR)}:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")

# %%
