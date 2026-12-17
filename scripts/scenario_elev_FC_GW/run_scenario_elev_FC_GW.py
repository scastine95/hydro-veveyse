"""
Applied hydrology - Veveyse catchment - Combined scenario run
(Elevation bands + Field capacity + Groundwater reservoir)

Evaluates the combined model and compares it against the three predecessors:
  1. Baseline (2 storages, fully lumped)
  2. Elevation bands only (2 storages, 2 bands)
  3. FC + GW only (3 storages, 1 band)
  4. Combined elevation + FC + GW (3 storages, 2 bands) ← this script's scenario

The combined model inherits the FC + GW calibrated parameters without
re-calibration (see note in lumped_model_scenario_elev_FC_GW.py).
"""
#%% 0. Imports and configuration
import os, sys
PROJECT_ROOT = r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Hydrology\02_Exercises\Final model"
SCENARIO     = "scenario_elev_FC_GW"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join("scripts", "baseline"))
sys.path.insert(0, os.path.join("scripts", "scenario_elevation"))
sys.path.insert(0, os.path.join("scripts", "scenario_FC_GW"))
sys.path.insert(0, os.path.join("scripts", SCENARIO))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lumped_model_baseline            import run_lumped as run_baseline
from lumped_model_scenario_elevation  import run_lumped_elevation
from lumped_model_scenario_FC_GW      import run_lumped as run_fcgw
from lumped_model_scenario_elev_FC_GW import (run_lumped as run_combined,
                                              all_metrics, water_balance)

AREA_KM2 = 64.43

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

# Colours — consistent with the rest of the deck
C_OBS     = "#2E8B57"      # observed (green)
C_BASE    = "#8A2BE2"      # baseline (purple/pink)
C_ELEV    = "#D97706"      # elevation-only (orange)
C_FCGW    = "#1E90FF"      # FC + GW only (blue)
C_COMB    = "#C71585"      # combined (magenta — distinct from the others)
C_PRECIP  = "#1E90FF"
C_LINE    = "#333333"

#%% 1. Load CSVs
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
mask_post_warmup = mask_cal | mask_val

P        = df_full["P_camels"].values
T        = df_full["T_mean"].values
PET      = df_full["PET_camels"].values
Qobs_mmd = df_full["Qobs_mmd"].values

print(f"Full period : {df_full['date'].min().date()} → {df_full['date'].max().date()} ({len(df_full)} days)")
print(f"  Warmup/Cal/Val : {(~mask_post_warmup).sum()} / {mask_cal.sum()} / {mask_val.sum()} days")

#%% 2. Parameter sets and elevation configuration
# Baseline (2 storages, 1 band) — calibrated in run_baseline.py
params_baseline = dict(k=0.20, s_max=50.0, mf=3.0, t_melt=1.0,
                       t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0)

# FC + GW (3 storages, 1 band) — calibrated in run_scenario_FC_GW.py
params_fcgw = dict(k=0.2, s_max=100.0, mf=3.0, t_melt=1.0,
                   t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0,
                   fc=50.0, k_perc=0.02, k_gw=0.005)

# Combined uses the FC+GW calibration (no re-calibration, see lumped file)
params_combined = dict(params_fcgw)

# Elevation band configuration (same as scenario_elevation)
ELEV_BANDS = ((0.5, 845.7), (0.5, 1351.1))
CATCH_ELEV = 1098.0
LAPSE      = 0.0065

#%% 3. Run all 4 variants
out_base = run_baseline(P, T, PET, swe0=0.0, s0=75.0, **params_baseline)
out_elev = run_lumped_elevation(P, T, PET,
                                elev_bands=ELEV_BANDS, catch_elev=CATCH_ELEV, lapse=LAPSE,
                                swe0=0.0, s0=75.0, **params_baseline)
out_fcgw = run_fcgw(P, T, PET, swe0=0.0, s0=75.0, gw0=100.0, **params_fcgw)
out_comb = run_combined(P, T, PET,
                        elev_bands=ELEV_BANDS, catch_elev=CATCH_ELEV, lapse=LAPSE,
                        swe0=0.0, s0=75.0, gw0=100.0, **params_combined)

#%% 4. Overall comparison table (cal + val metrics for all 4 variants)
def summarize(out, mask):
    return all_metrics(Qobs_mmd[mask], out["q"][mask])

variants = [("Baseline (2 storages, 1 band)",     out_base),
            ("+ Elevation bands only (2 bands)",   out_elev),
            ("+ FC + GW only (3 storages)",        out_fcgw),
            ("+ Elevation + FC + GW (combined)",   out_comb)]

rows = []
for name, out in variants:
    cal = summarize(out, mask_cal)
    val = summarize(out, mask_val)
    rows.append({"Variant": name,
                 "KGE_cal":    cal["KGE"],       "KGE_val":    val["KGE"],
                 "NSE_cal":    cal["NSE"],       "NSE_val":    val["NSE"],
                 "NSElog_cal": cal["NSE-log"],   "NSElog_val": val["NSE-log"],
                 "Bias_cal":   cal["Bias [%]"],  "Bias_val":   val["Bias [%]"]})
comparison_df = pd.DataFrame(rows).set_index("Variant")

print("\n" + "=" * 100)
print(" 4-MODEL COMPARISON — CALIBRATION (1983-2009) and VALIDATION (2010-2020)")
print("=" * 100)
print(comparison_df.round(3).to_string())

#%% 5. Per-event metrics for all 4 variants
EVENTS = [
    ("Autumn flood",        pd.Timestamp("1984-09-01"), pd.Timestamp("1984-11-30")),
    ("Summer convective",   pd.Timestamp("2010-08-04"), pd.Timestamp("2010-09-03")),
    ("Summer drought",      pd.Timestamp("2003-06-01"), pd.Timestamp("2003-09-30")),
    ("Spring snowmelt",     pd.Timestamp("2009-03-01"), pd.Timestamp("2009-05-31")),
]

event_rows = []
for lab, a, b in EVENTS:
    m = (dates >= np.datetime64(a)) & (dates <= np.datetime64(b))
    row = {"event": lab, "start": a.date(), "end": b.date()}
    for short, out in [("baseline", out_base), ("elev", out_elev),
                       ("fcgw", out_fcgw), ("combined", out_comb)]:
        met = all_metrics(Qobs_mmd[m], out["q"][m])
        row[f"KGE_{short}"]    = met["KGE"]
        row[f"Bias_{short}_%"] = met["Bias [%]"]
    event_rows.append(row)
events_df = pd.DataFrame(event_rows).set_index("event")

print("\n" + "=" * 100)
print(" PER-EVENT KGE AND BIAS — ALL 4 VARIANTS")
print("=" * 100)
cols_kge = ["KGE_baseline", "KGE_elev", "KGE_fcgw", "KGE_combined"]
print(events_df[cols_kge].round(2).to_string())

#%% 6. Figure 1 — multi-event hydrographs for the COMBINED model
conv = AREA_KM2 / 86.4   # mm/d → m³/s
Qobs_m3s = df_full["Qobs_m3s"].values
Qmod_m3s = out_comb["q"] * conv

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for ax, (lab, a, b) in zip(axes.flat, EVENTS):
    m = (dates >= np.datetime64(a)) & (dates <= np.datetime64(b))
    dt_i = dates[m]; qo_i = Qobs_m3s[m]; qm_i = Qmod_m3s[m]; P_i = P[m]
    met = all_metrics(Qobs_mmd[m], out_comb["q"][m])

    ax.plot(dt_i, qo_i, color=C_OBS, lw=1.1, label="Qobs")
    ax.plot(dt_i, qm_i, color=C_COMB, lw=1.1, label="Qmod (combined)", alpha=0.9)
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

    txt = (f"KGE={met['KGE']:+.2f}\nNSE={met['NSE']:+.2f}\n"
           f"NSE-log={met['NSE-log']:+.2f}\nBias={met['Bias [%]']:+.0f}%")
    ax.text(0.01, 0.98, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=8, fontweight="bold", color="black",
            zorder=10,
            bbox=dict(facecolor="white", alpha=0.95, edgecolor="0.3",
                     linewidth=0.6))
    ax.legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_events_multi.png"), dpi=150, bbox_inches="tight")

#%% 7. Figure 2 — Per-event KGE comparison across all 4 variants
fig, ax = plt.subplots(figsize=(10, 5))
ev_labels = [r["event"] for r in event_rows]
x = np.arange(len(ev_labels))
w = 0.2

ax.bar(x - 1.5*w, events_df["KGE_baseline"], w, color=C_BASE,  label="Baseline",             edgecolor="white")
ax.bar(x - 0.5*w, events_df["KGE_elev"],     w, color=C_ELEV,  label="Elevation bands only", edgecolor="white")
ax.bar(x + 0.5*w, events_df["KGE_fcgw"],     w, color=C_FCGW,  label="FC + GW only",         edgecolor="white")
ax.bar(x + 1.5*w, events_df["KGE_combined"], w, color=C_COMB,  label="Combined",             edgecolor="white")

ax.axhline(0, color=C_LINE, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(ev_labels)
ax.set_ylabel("Per-event KGE")
ax.set_title("Per-event KGE across the 4 model variants", fontweight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_events_KGE_comparison.png"), dpi=150, bbox_inches="tight")

#%% 8. Figure 3 — Overall KGE comparison (cal vs val, all 4 variants)
fig, ax = plt.subplots(figsize=(10, 5))
variant_labels = ["Baseline", "+ Elev bands", "+ FC + GW", "+ Elev + FC + GW\n(combined)"]
kge_cal = comparison_df["KGE_cal"].values
kge_val = comparison_df["KGE_val"].values
x = np.arange(len(variant_labels))
w = 0.38

bars_cal = ax.bar(x - w/2, kge_cal, w, color=C_BASE,  label="Calibration (1983-2009)", edgecolor="white")
bars_val = ax.bar(x + w/2, kge_val, w, color=C_ELEV, label="Validation  (2010-2020)",  edgecolor="white")

for bar, v in zip(bars_cal, kge_cal):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_LINE)
for bar, v in zip(bars_val, kge_val):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_LINE)

ax.set_xticks(x); ax.set_xticklabels(variant_labels)
ax.set_ylabel("KGE")
ax.set_ylim(0, max(kge_cal.max(), kge_val.max()) * 1.18)
ax.set_title("Overall KGE across model variants", fontweight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_overall_KGE_comparison.png"), dpi=150, bbox_inches="tight")

#%% 9. Water balance (1983-2020, combined model)
start_idx = int(np.argmax(mask_post_warmup))
end_idx   = len(mask_post_warmup) - 1 - int(np.argmax(mask_post_warmup[::-1]))
n_days    = end_idx - start_idx + 1
n_years   = n_days / 365.25

s_start   = float(out_comb["s"][start_idx - 1])   if start_idx > 0 else 75.0
swe_start = float(out_comb["swe"][start_idx - 1]) if start_idx > 0 else 0.0
gw_start  = float(out_comb["gw"][start_idx - 1])  if start_idx > 0 else 100.0

P_in     = float(np.sum(P[start_idx:end_idx + 1]))
Q_mod    = float(np.sum(out_comb["q"][start_idx:end_idx + 1]))
ET_soil  = float(np.sum(out_comb["et_actual"][start_idx:end_idx + 1]))
E_icep   = float(np.sum(out_comb["evap_icep"][start_idx:end_idx + 1]))
dS       = float(out_comb["s"][end_idx]   - s_start)
dSWE     = float(out_comb["swe"][end_idx] - swe_start)
dGW      = float(out_comb["gw"][end_idx]  - gw_start)
residual = P_in - (Q_mod + ET_soil + E_icep + dS + dSWE + dGW)

wb_rows = [
    ("P_in",     P_in,     P_in / n_years,     100.0),
    ("Q_out",    Q_mod,    Q_mod / n_years,    100 * Q_mod / P_in),
    ("ET_soil",  ET_soil,  ET_soil / n_years,  100 * ET_soil / P_in),
    ("E_icep",   E_icep,   E_icep / n_years,   100 * E_icep / P_in),
    ("dS",       dS,       dS / n_years,       100 * dS / P_in),
    ("dSWE",     dSWE,     dSWE / n_years,     100 * dSWE / P_in),
    ("dGW",      dGW,      dGW / n_years,      100 * dGW / P_in),
    ("Residual", residual, residual / n_years, 100 * residual / P_in),
]
wb_df = pd.DataFrame(wb_rows, columns=["Component", "Total [mm]",
                                       "Annual mean [mm/yr]", "Share of P [%]"]
                     ).set_index("Component")

print(f"\n--- Water balance of the COMBINED model (1983-2020, {n_years:.1f} yr) ---")
print(wb_df.round(1).to_string())

Q_obs_yr = float(np.nansum(Qobs_mmd[start_idx:end_idx + 1])) / n_years
ET_ref_yr = P_in / n_years - Q_obs_yr
print(f"\nReference (observed closure):  Qobs = {Q_obs_yr:.0f} mm/yr, "
      f"ET_ref = P - Qobs = {ET_ref_yr:.0f} mm/yr")
print(f"Combined model residual bias (Q): {100*(Q_mod/n_years - Q_obs_yr)/Q_obs_yr:+.1f} %")

#%% 10. Exports
comparison_df.round(3).to_csv(os.path.join(OUT_DIR, "scenario_comparison.csv"))
events_df.round(3).to_csv(os.path.join(OUT_DIR, "event_metrics_all_variants.csv"))
wb_df.round(3).to_csv(os.path.join(OUT_DIR, "water_balance_combined.csv"))

print(f"\nFiles written to {os.path.abspath(OUT_DIR)}:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")

plt.show()

# %%
