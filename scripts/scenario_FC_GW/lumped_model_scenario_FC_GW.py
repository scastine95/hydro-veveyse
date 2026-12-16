import numpy as np

# Lumped model with field capacity + groundwater storage

def snow_fraction(T, t_min=0.0, t_max=2.0):
    T = np.asarray(T, dtype=float)
    return np.clip((t_max - T) / (t_max - t_min), 0.0, 1.0)


def run_lumped(P, T, PET, k=0.3, s_max=150.0, mf=4.0, t_melt=0.0,
               t_min=0.0, t_max=2.0, icep_threshold=1.0,
               beta_quick=0.0, fc=40.0, k_perc=0.02, k_gw=0.05,
               s0=None, swe0=0.0, gw0=100.0):
    P = np.asarray(P, dtype=float)
    T = np.asarray(T, dtype=float)
    PET = np.asarray(PET, dtype=float)
    n = len(P)

    alpha = snow_fraction(T, t_min, t_max)
    snowfall = P * alpha
    rainfall = P * (1.0 - alpha)

    out = {name: np.zeros(n) for name in
           ["swe", "snowmelt", "evap_icep", "et_actual", "precip_net",
            "q_quick", "q_drain", "q_perc", "q_base", "q_overflow",
            "q", "s", "gw"]}
    out["snowfall"] = snowfall
    out["rainfall"] = rainfall

    swe = swe0
    s_prev = 0.5 * s_max if s0 is None else s0
    gw_prev = gw0

    for i in range(n):
        # 1-2. snow
        melt = min(swe + snowfall[i], mf * max(T[i] - t_melt, 0.0))
        swe = swe + snowfall[i] - melt

        icep = min(rainfall[i], icep_threshold)
        evap_icep = min(PET[i], icep)
        unloading = icep - evap_icep
        precip_net = rainfall[i] - icep + unloading + melt
        pet_transp = PET[i] - evap_icep

        q_quick = beta_quick * precip_net
        precip_to_soil = precip_net - q_quick

        et_stressed = pet_transp * (s_prev / s_max) ** 0.5
        et_actual = min(et_stressed, s_prev)

        s_new = s_prev + precip_to_soil - et_actual
        s_new = max(0.0, s_new)

        excess = max(0.0, s_new - fc)
        q_drain = k * excess           # interflow, direct to stream
        q_perc  = k_perc * excess      # percolation, recharges GW

        q_overflow = max(0.0, s_new - q_drain - q_perc - s_max)

        s_prev = s_new - q_drain - q_perc - q_overflow

        gw_new = gw_prev + q_perc
        q_base = k_gw * gw_new
        gw_prev = gw_new - q_base

        q = q_quick + q_overflow + q_drain + q_base

        out["swe"][i] = swe
        out["snowmelt"][i] = melt
        out["evap_icep"][i] = evap_icep
        out["et_actual"][i] = et_actual
        out["precip_net"][i] = precip_net
        out["q_quick"][i] = q_quick
        out["q_drain"][i] = q_drain
        out["q_perc"][i] = q_perc
        out["q_base"][i] = q_base
        out["q_overflow"][i] = q_overflow
        out["q"][i] = q
        out["s"][i] = s_prev
        out["gw"][i] = gw_prev

    out["swe_end"] = swe
    out["s_end"] = s_prev
    out["gw_end"] = gw_prev
    return out


# --------- Objective functions (unchanged from Ex4_final) ---------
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
    """Water balance for the 3-storage model with FC + GW."""
    total_in  = float(np.sum(P))
    total_out = float(np.sum(out["q"]) + np.sum(out["et_actual"]) + np.sum(out["evap_icep"]))
    d_s   = float(out["s_end"]   - s0)
    d_swe = float(out["swe_end"] - swe0)
    d_gw  = float(out["gw_end"]  - gw0)
    residual = total_in - total_out - d_s - d_swe - d_gw
    return {"P_in": total_in, "Q_out": float(np.sum(out["q"])),
            "ET_out": float(np.sum(out["et_actual"])),
            "Eicep_out": float(np.sum(out["evap_icep"])),
            "dS": d_s, "dSWE": d_swe, "dGW": d_gw, "residual": residual}
