"""
Applied hydrology - Veveyse catchment - Elevation bands scenario run 
"""
#%% 0. Imports and configuration
import os, sys
PROJECT_ROOT = r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Hydrology\02_Exercises\Final model"
SCENARIO     = "scenario_elevation"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join("scripts", "baseline"))
sys.path.insert(0, os.path.join("scripts", SCENARIO))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lumped_model_baseline import run_lumped, all_metrics
from lumped_model_scenario_elevation import run_lumped_elevation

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

#%% 2. Calibrated parameters (same as baseline model)
final_params = dict(k=0.20, s_max=50.0, mf=3.0, t_melt=1.0,
                    t_min=0.0, t_max=2.0, icep_threshold=1.5, beta_quick=0.0)

# Elevation band configuration for Veveyse (mean altitude for each band calculated using DEM:swissALTIRegio, see Github in data folder)
ELEV_BANDS = ((0.5, 845.7), (0.5, 1351.1))
CATCH_ELEV = 1098.0   # catchment-mean elevation
LAPSE      = 0.0065   # °C/m (= -6.5 °C/km)

#%% 3. Run baseline and 2-band scenario
out_baseline = run_lumped(P, T, PET, swe0=0.0, s0=75.0, **final_params)
out_elev     = run_lumped_elevation(P, T, PET, elev_bands=ELEV_BANDS,
                                     catch_elev=CATCH_ELEV, lapse=LAPSE,
                                     swe0=0.0, s0=75.0, **final_params)

#%% 4. Comparison table
def summarize(out, mask):
    return all_metrics(Qobs_mmd[mask], out["q"][mask])

rows = []
for name, out in [("Baseline (fully lumped)", out_baseline),
                   ("2 elevation bands",       out_elev)]:
    cal = summarize(out, mask_cal)
    val = summarize(out, mask_val)
    rows.append({"Variant": name,
                 "KGE_cal":    cal["KGE"],
                 "NSE_cal":    cal["NSE"],
                 "NSElog_cal": cal["NSE-log"],
                 "Bias_cal":   cal["Bias [%]"],
                 "KGE_val":    val["KGE"],
                 "NSE_val":    val["NSE"],
                 "NSElog_val": val["NSE-log"],
                 "Bias_val":   val["Bias [%]"]})
comparison_df = pd.DataFrame(rows).set_index("Variant")
print("\n" + "=" * 90)
print(" ELEVATION BAND COMPARISON")
print("=" * 90)
print(comparison_df.round(3).to_string())

# Delta
d_kge_cal = comparison_df["KGE_cal"].iloc[1] - comparison_df["KGE_cal"].iloc[0]
d_kge_val = comparison_df["KGE_val"].iloc[1] - comparison_df["KGE_val"].iloc[0]
d_bias_cal = comparison_df["Bias_cal"].iloc[1] - comparison_df["Bias_cal"].iloc[0]
print(f"\n--- Change by adding elevation bands ---")
print(f"  ΔKGE_cal  = {d_kge_cal:+.3f}")
print(f"  ΔKGE_val  = {d_kge_val:+.3f}")
print(f"  ΔBias_cal = {d_bias_cal:+.1f} %")

#%% 5. Figure 1 (spring hydrograph where elevation matters most)
EVENT_START = pd.Timestamp("2001-02-01")
EVENT_END   = pd.Timestamp("2001-06-30")
m_evt = ((df_full["date"] >= EVENT_START) & (df_full["date"] <= EVENT_END)).values
dates_evt = df_full["date"].values[m_evt]
conv = AREA_KM2 / 86.4
Qobs_evt = df_full["Qobs_m3s"].values[m_evt]
Qmod_base_evt = out_baseline["q"][m_evt] * conv
Qmod_elev_evt = out_elev["q"][m_evt] * conv
P_evt = P[m_evt]

C_OBS = "#2E8B57"; C_BASE = "#8A2BE2"; C_ELEV = "#D97706"; C_PRECIP = "#1E90FF"
C_LOW = "#F47835"; C_HIGH = "#2A7FFF"

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})

ax1.plot(dates_evt, Qobs_evt,    color=C_OBS,  lw=1.4, label="Qobs")
ax1.plot(dates_evt, Qmod_base_evt, color=C_BASE, lw=1.2, label="Qmod (fully lumped)", alpha=0.9)
ax1.plot(dates_evt, Qmod_elev_evt, color=C_ELEV, lw=1.2, ls="--", label="Qmod (2 elevation bands)", alpha=0.9)
ax1.set_ylabel("Q [m³/s]")
ax1.set_title(f"Spring snowmelt event (Feb-Jun 2001) — lumped vs 2-elevation-band model",
              fontweight="bold")
ax1.legend(loc="upper left"); ax1.grid(alpha=0.3)
axP = ax1.twinx()
axP.bar(dates_evt, P_evt, color=C_PRECIP, width=1.0, alpha=0.4)
ymax_P = np.nanmax(P_evt) * 1.1 if np.nanmax(P_evt) > 0 else 1.0
axP.set_ylim(ymax_P * 4, 0)
axP.set_ylabel("P [mm/d]", color=C_PRECIP)
axP.tick_params(axis="y", colors=C_PRECIP)

SWE_base_evt = out_baseline["swe"][m_evt]
SWE_elev_evt = out_elev["swe"][m_evt]
SWE_low_evt  = out_elev["swe_bands"][m_evt, 0]
SWE_high_evt = out_elev["swe_bands"][m_evt, 1]

ax2.plot(dates_evt, SWE_base_evt, color=C_BASE, lw=1.2, label="SWE (fully lumped)")
ax2.plot(dates_evt, SWE_elev_evt, color=C_ELEV, lw=1.2, ls="--", label="SWE (2-band avg)")
ax2.plot(dates_evt, SWE_low_evt,  color=C_LOW,  lw=1.0, alpha=0.7, label="SWE low band (900 m)")
ax2.plot(dates_evt, SWE_high_evt, color=C_HIGH, lw=1.0, alpha=0.7, label="SWE high band (1400 m)")
ax2.set_ylabel("SWE [mm]")
ax2.set_xlabel("Date")
ax2.set_title("Snow water equivalent — the 2-band model lets high-elevation snow persist later")
ax2.legend(loc="upper right", fontsize=9); ax2.grid(alpha=0.3)
ax2.xaxis.set_major_locator(mdates.MonthLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_elevation_hydrograph.png"), dpi=150, bbox_inches="tight")

#%% 6. Figure 2 — mean annual cycle of discharge
df_daily = pd.DataFrame({
    "date":  df_full["date"],
    "Qobs":  Qobs_mmd,
    "Qbase": out_baseline["q"],
    "Qelev": out_elev["q"],
})
mask_eval = (mask_cal | mask_val)
df_daily = df_daily.loc[mask_eval].copy()
df_daily["doy"] = df_daily["date"].dt.dayofyear
df_daily = df_daily[df_daily["doy"] <= 365]
annual = df_daily.groupby("doy")[["Qobs", "Qbase", "Qelev"]].mean()

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(annual.index, annual["Qobs"],  color=C_OBS,  lw=1.6, label="Qobs")
ax.plot(annual.index, annual["Qbase"], color=C_BASE, lw=1.2, label="Qmod (fully lumped)", alpha=0.9)
ax.plot(annual.index, annual["Qelev"], color=C_ELEV, lw=1.2, ls="--", label="Qmod (2 bands)", alpha=0.9)
ax.set_xlabel("Day of year")
ax.set_ylabel("Mean daily discharge [mm/d]")
ax.set_title("Mean annual cycle of discharge — where elevation bands shift the melt peak",
             fontweight="bold")
month_starts = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
month_labels = ["J","F","M","A","M","J","J","A","S","O","N","D"]
ax.set_xticks(month_starts); ax.set_xticklabels(month_labels)
ax.set_xlim(1, 365)
ax.legend(loc="upper right"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_elevation_annual_cycle.png"), dpi=150, bbox_inches="tight")

#%% 7. Multiple event hydrographs with per-event metrics
Qmod_mmd = out_elev["q"]
conv = AREA_KM2 / 86.4
Qobs_m3s = df_full["Qobs_m3s"].values
Qmod_m3s = Qmod_mmd * conv

EVENTS = [
    ("Summer convective",   pd.Timestamp("2010-08-04"), pd.Timestamp("2010-09-03")),
    ("Summer drought",      pd.Timestamp("2003-06-01"), pd.Timestamp("2003-09-30")),
    ("Autumn flood",        pd.Timestamp("1984-09-01"), pd.Timestamp("1984-11-30")),
    ("Spring snowmelt",     pd.Timestamp("2009-03-01"), pd.Timestamp("2009-05-31")),
]

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
event_rows = []
for ax, (lab, a, b) in zip(axes.flat, EVENTS):
    m = (dates >= np.datetime64(a)) & (dates <= np.datetime64(b))
    dt_i = dates[m]
    qo_i = Qobs_m3s[m]; qm_i = Qmod_m3s[m]; P_i = P[m]
    met = all_metrics(Qobs_mmd[m], Qmod_mmd[m])
    event_rows.append({"event": lab, "start": a.date(), "end": b.date(), **met})

    ax.plot(dt_i, qo_i, color=C_OBS, lw=1.1, label="Qobs")
    ax.plot(dt_i, qm_i, color=C_ELEV, lw=1.1, label="Qmod", alpha=0.85)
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

events_df = pd.DataFrame(event_rows).set_index("event")
print("\n--- Per-event metrics (Elevation bands) ---")
print(events_df[["start", "end", "KGE", "NSE", "NSE-log", "Bias [%]"]]
      .round({"KGE": 3, "NSE": 3, "NSE-log": 3, "Bias [%]": 1}).to_string())

#%% 8. Export
comparison_df.round(3).to_csv(os.path.join(OUT_DIR, "elevation_bands_comparison.csv"))
events_df.to_csv(os.path.join(OUT_DIR, "event_metrics.csv"))
print(f"\nFiles written to {os.path.abspath(OUT_DIR)}:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")

plt.show()

# %%
