import numpy as np

# Lumped model with elevation bands
def run_lumped_elevation(P, T, PET,
                         elev_bands=((0.5, 845.7), (0.5, 1351.1)),
                         catch_elev=1098.0, lapse=0.0065,
                         k=0.1, s_max=100.0, mf=4.0, t_melt=0.0,
                         t_min=0.0, t_max=2.0, icep_threshold=1.0,
                         beta_quick=0.0,
                         s0=None, swe0=0.0):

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
            "q_quick", "q_drain", "q_overflow", "q", "s"]}
    out["snowfall"] = np.zeros(n)
    out["rainfall"] = np.zeros(n)
    out["swe_bands"] = np.zeros((n, n_bands))   # per-band SWE for diagnostics

    s_prev = 0.5 * s_max if s0 is None else s0

    for i in range(n):
        catch_snowfall = 0.0
        catch_rainfall = 0.0
        catch_melt = 0.0
        catch_swe = 0.0
        for b in range(n_bands):
            T_b = T[i] + T_offsets[b]
            # snow fraction for this band
            alpha_b = np.clip((t_max - T_b) / (t_max - t_min), 0.0, 1.0)
            snowfall_b = P[i] * alpha_b
            rainfall_b = P[i] * (1.0 - alpha_b)
            # degree-day melt using band temperature
            melt_b = min(swe_bands[b] + snowfall_b, mf * max(T_b - t_melt, 0.0))
            swe_bands[b] = swe_bands[b] + snowfall_b - melt_b

            # catchment-area-weighted aggregation
            catch_snowfall += area_fracs[b] * snowfall_b
            catch_rainfall += area_fracs[b] * rainfall_b
            catch_melt     += area_fracs[b] * melt_b
            catch_swe      += area_fracs[b] * swe_bands[b]
            out["swe_bands"][i, b] = swe_bands[b]

        icep = min(catch_rainfall, icep_threshold)
        evap_icep = min(PET[i], icep)
        unloading = icep - evap_icep
        precip_net = catch_rainfall - icep + unloading + catch_melt
        pet_transp = PET[i] - evap_icep

        q_quick = beta_quick * precip_net
        precip_to_soil = precip_net - q_quick

        et_stressed = pet_transp * (s_prev / s_max) ** 0.5
        et_actual = min(et_stressed, s_prev)

        s_new = s_prev + precip_to_soil - et_actual
        s_new = max(0.0, s_new)
        q_drain = k * s_new
        q_overflow = max(0.0, s_new - q_drain - s_max)
        q = q_quick + q_drain + q_overflow
        s_prev = s_new - (q_drain + q_overflow)

        out["swe"][i]        = catch_swe
        out["snowmelt"][i]   = catch_melt
        out["snowfall"][i]   = catch_snowfall
        out["rainfall"][i]   = catch_rainfall
        out["evap_icep"][i]  = evap_icep
        out["et_actual"][i]  = et_actual
        out["precip_net"][i] = precip_net
        out["q_quick"][i]    = q_quick
        out["q_drain"][i]    = q_drain
        out["q_overflow"][i] = q_overflow
        out["q"][i]          = q
        out["s"][i]          = s_prev

    out["swe_end"] = catch_swe
    out["s_end"]   = s_prev
    out["swe_bands_end"] = swe_bands.copy()
    return out
