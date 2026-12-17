"""
Lumped model combining the two scenario additions:
  - Elevation bands (from scenario_elevation): the snow module is disaggregated
    into n elevation bands, each with its own temperature (lapse-rate corrected
    from the catchment mean) and its own SWE state. Band-level snowfall,
    rainfall and snowmelt are area-weighted before feeding the soil module.
  - Field capacity + groundwater (from scenario_FC_GW): the soil reservoir has
    a field-capacity threshold FC below which no drainage occurs; soil excess
    above FC is split into direct interflow (k·excess) and percolation
    (k_perc·excess) into a parallel groundwater reservoir that releases
    baseflow at rate k_gw.

Structure: 2 (or n) elevation bands over one lumped soil reservoir in parallel
with a lumped groundwater reservoir.

The soil / GW parameters are inherited from the FC + GW scenario's calibration
(k=0.2, s_max=100, fc=50, k_perc=0.02, k_gw=0.005). The elevation bands only
touch the snow sub-module, so the FC + GW soil / GW calibration should remain
close to optimal. A dedicated re-calibration is left as a possible extension.
"""
import numpy as np


def run_lumped(P, T, PET,
               elev_bands=((0.5, 845.7), (0.5, 1351.1)),
               catch_elev=1098.0, lapse=0.0065,
               k=0.2, s_max=100.0, mf=3.0, t_melt=1.0,
               t_min=0.0, t_max=2.0, icep_threshold=1.5,
               beta_quick=0.0, fc=50.0, k_perc=0.02, k_gw=0.005,
               s0=None, swe0=0.0, gw0=100.0):
    """
    Run the combined elevation-bands + FC + GW model.

    Parameters
    ----------
    P, T, PET : 1-D arrays of daily catchment-mean precipitation [mm/d],
        temperature [°C] and potential ET [mm/d].
    elev_bands : sequence of (area_fraction, mean_elevation_m) pairs.
        Area fractions must sum to 1. Default: two equal-area bands at
        845.7 m and 1351.1 m (Veveyse Swisstopo DEM).
    catch_elev : catchment-mean elevation [m]. Default 1098 m (Veveyse).
    lapse : temperature lapse rate [°C/m]. Default 0.0065.
    k, s_max, mf, t_melt, t_min, t_max, icep_threshold, beta_quick :
        standard baseline parameters.
    fc : field-capacity threshold on the soil reservoir [mm].
    k_perc : percolation rate from soil to groundwater (fraction of soil
        excess above FC per day).
    k_gw : baseflow release rate from groundwater [1/d].
    s0, swe0, gw0 : initial soil, snow-water-equivalent and groundwater
        storages [mm]. s0 defaults to 0.5 * s_max.

    Returns
    -------
    dict with time series ('swe', 'snowmelt', 'evap_icep', 'et_actual',
        'precip_net', 'q_quick', 'q_drain', 'q_perc', 'q_base',
        'q_overflow', 'q', 's', 'gw', 'snowfall', 'rainfall',
        'swe_bands'), per-band SWE array of shape (n, n_bands),
        and final states ('swe_end', 's_end', 'gw_end', 'swe_bands_end').
    """
    P = np.asarray(P, dtype=float)
    T = np.asarray(T, dtype=float)
    PET = np.asarray(PET, dtype=float)
    n = len(P)
    n_bands = len(elev_bands)

    area_fracs = np.array([b[0] for b in elev_bands])
    band_elevs = np.array([b[1] for b in elev_bands])
    # Temperature offset per band (negative when band is higher than catch mean)
    T_offsets = -lapse * (band_elevs - catch_elev)

    # Per-band SWE state
    swe_bands = np.full(n_bands, swe0, dtype=float)

    out = {name: np.zeros(n) for name in
           ["swe", "snowmelt", "evap_icep", "et_actual", "precip_net",
            "q_quick", "q_drain", "q_perc", "q_base", "q_overflow",
            "q", "s", "gw"]}
    out["snowfall"] = np.zeros(n)
    out["rainfall"] = np.zeros(n)
    out["swe_bands"] = np.zeros((n, n_bands))

    s_prev = 0.5 * s_max if s0 is None else s0
    gw_prev = gw0

    for i in range(n):
        # ===== Snow module — PER BAND =====
        catch_snowfall = 0.0
        catch_rainfall = 0.0
        catch_melt = 0.0
        catch_swe = 0.0
        for b in range(n_bands):
            T_b = T[i] + T_offsets[b]
            # Snow / rain partition for this band
            alpha_b = np.clip((t_max - T_b) / (t_max - t_min), 0.0, 1.0)
            snowfall_b = P[i] * alpha_b
            rainfall_b = P[i] * (1.0 - alpha_b)
            # Degree-day melt using band temperature
            melt_b = min(swe_bands[b] + snowfall_b,
                         mf * max(T_b - t_melt, 0.0))
            swe_bands[b] = swe_bands[b] + snowfall_b - melt_b

            # Area-weighted aggregation to catchment scale
            catch_snowfall += area_fracs[b] * snowfall_b
            catch_rainfall += area_fracs[b] * rainfall_b
            catch_melt     += area_fracs[b] * melt_b
            catch_swe      += area_fracs[b] * swe_bands[b]
            out["swe_bands"][i, b] = swe_bands[b]

        # ===== Interception (lumped) =====
        icep = min(catch_rainfall, icep_threshold)
        evap_icep = min(PET[i], icep)
        unloading = icep - evap_icep
        precip_net = catch_rainfall - icep + unloading + catch_melt
        pet_transp = PET[i] - evap_icep

        # ===== Quick runoff bypass =====
        q_quick = beta_quick * precip_net
        precip_to_soil = precip_net - q_quick

        # ===== Soil module (lumped) =====
        et_stressed = pet_transp * (s_prev / s_max) ** 0.5
        et_actual = min(et_stressed, s_prev)

        s_new = s_prev + precip_to_soil - et_actual
        s_new = max(0.0, s_new)

        # FC threshold: nothing drains until s_new > fc
        excess = max(0.0, s_new - fc)
        q_drain = k * excess          # interflow, direct to stream
        q_perc  = k_perc * excess     # percolation, recharges GW

        q_overflow = max(0.0, s_new - q_drain - q_perc - s_max)

        s_prev = s_new - q_drain - q_perc - q_overflow

        # ===== Groundwater reservoir =====
        gw_new = gw_prev + q_perc
        q_base = k_gw * gw_new
        gw_prev = gw_new - q_base

        # ===== Total discharge =====
        q = q_quick + q_overflow + q_drain + q_base

        out["swe"][i]        = catch_swe
        out["snowmelt"][i]   = catch_melt
        out["snowfall"][i]   = catch_snowfall
        out["rainfall"][i]   = catch_rainfall
        out["evap_icep"][i]  = evap_icep
        out["et_actual"][i]  = et_actual
        out["precip_net"][i] = precip_net
        out["q_quick"][i]    = q_quick
        out["q_drain"][i]    = q_drain
        out["q_perc"][i]     = q_perc
        out["q_base"][i]     = q_base
        out["q_overflow"][i] = q_overflow
        out["q"][i]          = q
        out["s"][i]          = s_prev
        out["gw"][i]         = gw_prev

    out["swe_end"] = catch_swe
    out["s_end"]   = s_prev
    out["gw_end"]  = gw_prev
    out["swe_bands_end"] = swe_bands.copy()
    return out


# ================================================================
# Objective functions (identical to the ones in scenario_FC_GW)
# ================================================================
def _clean(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    m = ~(np.isnan(obs) | np.isnan(sim))
    return obs[m], sim[m]


def kge(obs, sim):
    o, s = _clean(obs, sim)
    if len(o) == 0: return float("nan")
    r = np.corrcoef(o, s)[0, 1]
    alpha = s.std() / o.std() if o.std() > 0 else np.nan
    beta = s.mean() / o.mean() if o.mean() > 0 else np.nan
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def nse(obs, sim):
    o, s = _clean(obs, sim)
    if len(o) == 0: return float("nan")
    denom = ((o - o.mean()) ** 2).sum()
    if denom == 0: return float("nan")
    return float(1 - ((o - s) ** 2).sum() / denom)


def nse_log(obs, sim, eps=0.01):
    o, s = _clean(obs, sim)
    if len(o) == 0: return float("nan")
    o = np.log(np.maximum(o, 0.0) + eps)
    s = np.log(np.maximum(s, 0.0) + eps)
    denom = ((o - o.mean()) ** 2).sum()
    if denom == 0: return float("nan")
    return float(1 - ((o - s) ** 2).sum() / denom)


def bias(obs, sim):
    o, s = _clean(obs, sim)
    if len(o) == 0 or o.mean() == 0: return float("nan")
    return float((s.mean() - o.mean()) / o.mean() * 100)


def all_metrics(obs, sim):
    return {"KGE": kge(obs, sim), "NSE": nse(obs, sim),
            "NSE-log": nse_log(obs, sim), "Bias [%]": bias(obs, sim)}


def water_balance(P, out, swe0=0.0, s0=75.0, gw0=100.0):
    """Water balance for the combined model (elevation bands + FC + GW)."""
    total_in  = float(np.sum(P))
    total_out = float(np.sum(out["q"]) + np.sum(out["et_actual"])
                      + np.sum(out["evap_icep"]))
    d_s   = float(out["s_end"]   - s0)
    d_swe = float(out["swe_end"] - swe0)
    d_gw  = float(out["gw_end"]  - gw0)
    residual = total_in - total_out - d_s - d_swe - d_gw
    return {"P_in": total_in, "Q_out": float(np.sum(out["q"])),
            "ET_out": float(np.sum(out["et_actual"])),
            "Eicep_out": float(np.sum(out["evap_icep"])),
            "dS": d_s, "dSWE": d_swe, "dGW": d_gw, "residual": residual}
