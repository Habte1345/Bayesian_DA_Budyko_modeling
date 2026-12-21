# src/model.py
"""
Monthly two-layer parsimonious hydrologic model (PHM): soil store S and groundwater store G.

Governing equations (manuscript Eqs. 1a-1c)
    S(t+dt) = S(t) + P(t) - ET(t) - Per(t) - Qq(t)          (1a)
    G(t+dt) = G(t) + Per(t) - Qb(t)                          (1b)
    Q(t)    = Qq(t) + Qb(t)                                  (1c)

Groundwater has a single recharge path, percolation Per, as in the abcd model
(Thomas, 1981) and the dynamic water balance model (Zhang et al., 2008).

Order of operations within a month
    1. Rain enters the soil store            S1 = S(t) + P(t)
    2. Quickflow from saturation excess      X  = max(S1 - Smax, 0),  Qq = Cqq * X
       (the remaining excess (1 - Cqq) X stays in the soil store)
                                             S2 = S1 - Qq
    3. Evapotranspiration from the soil      ET (scenario-dependent, see below), 0 <= ET <= S2
    4. Percolation to groundwater            Per = Kperc * (S2 - ET)
                                             S(t+dt) = S2 - ET - Per
    5. Groundwater and baseflow              G* = G(t) + Per,  Qb = Kb * G*,  G(t+dt) = G* - Qb
    6. Streamflow                            Q = Qq + Qb

Mass balance (exact)
    [S(t+dt) - S(t)] + [G(t+dt) - G(t)] = P - ET - Qq - Qb = P - ET - Q

ET formulations (et_method); all are capped at the soil water S2
    "SACSMA" : ET given as an input series (CAMELS SAC-SMA ET); used only to calibrate the
               PHM parameters (channel 1):  ET = min(ET_SACSMA, S2)
    "BASE"   : PET scaling (manuscript Eq. 2) with the soil-moisture control of the bucket model
               (ET = PET * S / Sb, with the soil capacity Sb = Smax)
                   ET = Ke * PET * min(1, S2 / Smax),   0 < Ke <= 1;   calibrated: Ke
    "BUDYKO" : Horton Index (Abeshu & Li, 2021, Eq. 13), written with ET + Qb:
                   ET = HI(PET / (ET + Qb(ET)); lambda) * (ET + Qb(ET)),
                   Qb(ET) = Kb * (G(t) + Kperc * (S2 - ET)),
               on [0, min(S2, PET)]. g(ET) = rhs - ET is strictly decreasing, so the
               root is unique (Brent's method); if g(min(S2, PET)) >= 0 the month is
               water- or energy-limited and ET = min(S2, PET).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------
# Parameters
# ---------------------------------------------------------
@dataclass(frozen=True)
class ModelParams:
    Smax: float            # soil storage capacity [mm]
    Kperc: float           # percolation fraction per month [-]
    Kb: float              # baseflow fraction per month [-]
    Cqq: float             # quickflow fraction of saturation excess [-]
    lam: float | tuple = np.nan  # Horton Index lambda [-] (BUDYKO; fixed, from calibrate_hi_lambda.py);
                                 # one value, or 12 values for January..December (seasonal lambda)
    Ke: float = np.nan     # PET scaling [-]                  (BASE)


# ---------------------------------------------------------
# Horton Index, Eq. 13 (conjugate, numerically stable form)
# ---------------------------------------------------------
def horton_index(eai, lam):
    eai = np.asarray(eai, dtype=float)
    c = lam * (2.0 - lam)
    disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
    return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


def _et_hi(S2: float, G: float, PET: float, p: ModelParams, xtol: float = 1e-10) -> float:
    """Implicit Horton Index ET (see module docstring)."""
    e_max = min(S2, PET)
    if e_max <= 0.0:
        return 0.0
    c = p.lam * (2.0 - p.lam)
    base = p.Kb * (G + p.Kperc * S2)            # Qb at ET = 0
    k = 1.0 - p.Kb * p.Kperc                    # d(ET + Qb)/dET

    def g(E):
        D = k * E + base                        # ET + Qb(ET)
        if D <= 0.0:
            return -E
        y = PET / D
        hi = 2.0 * y / ((1.0 + y) + sqrt(max((1.0 + y) ** 2 - 4.0 * c * y, 0.0)))
        return D * hi - E

    if g(e_max) >= 0.0:
        return e_max
    if g(0.0) <= 0.0:
        return 0.0
    return brentq(g, 0.0, e_max, xtol=xtol)


def _et_base(S2: float, PET: float, p: ModelParams) -> float:
    """ET = Ke * PET * S / Smax, with S / Smax <= 1 and ET <= S2."""
    return min(p.Ke * PET * min(1.0, max(S2, 0.0) / p.Smax), S2)


# ---------------------------------------------------------
# One monthly step (Eqs. 1a-1c)
# ---------------------------------------------------------
def two_store_model_step(S: float, G: float, P: float, PET: float,
                         p: ModelParams, et_method: str = "BUDYKO", et_in: float = np.nan) -> dict:
    """Advance one month. Fluxes in mm/month, states in mm. et_in: given ET ("SACSMA")."""
    S0, G0 = float(S), float(G)
    P = max(float(P), 0.0) if np.isfinite(P) else 0.0
    PET = max(float(PET), 0.0) if np.isfinite(PET) else 0.0

    # 1-2. rain into the soil, quickflow from saturation excess
    S1 = S0 + P
    X = max(S1 - p.Smax, 0.0)
    Qq = p.Cqq * X
    S2 = S1 - Qq

    # 3. evapotranspiration from the soil
    if et_method == "BUDYKO":
        ET = _et_hi(S2, G0, PET, p)
    elif et_method == "BASE":
        ET = _et_base(S2, PET, p)
    elif et_method == "SACSMA":
        e = max(float(et_in), 0.0) if np.isfinite(et_in) else 0.0
        ET = min(e, S2)
    else:
        raise ValueError(f"Unknown et_method: {et_method!r}")

    # 4. percolation (the only recharge of G)
    Per = p.Kperc * (S2 - ET)
    S_next = S2 - ET - Per

    # 5. groundwater and baseflow
    G_star = G0 + Per
    Qb = p.Kb * G_star
    G_next = G_star - Qb

    # 6. streamflow
    Q = Qq + Qb
    dS = (S_next - S0) + (G_next - G0)

    return {
        "S": S_next, "G": G_next, "S2": S2,
        "E": ET, "Q": Q, "Qs": Qq, "Qb": Qb, "Perc": Per,
        "W": P - Qq,                      # catchment wetting (Horton Index)
        "dS": dS,                         # total storage change (soil + groundwater)
        "mass_residual": P - ET - Q - dS,
    }


# ---------------------------------------------------------
# Full run
# ---------------------------------------------------------
def run_model(P: np.ndarray, PET: np.ndarray, p: ModelParams, S0: float, G0: float,
              et_method: str = "BUDYKO", ET_in: np.ndarray | None = None) -> dict:
    """Run over a monthly series starting in January; returns arrays of states and fluxes.
    ET_in: given ET series, required for et_method "SACSMA".
    If p.lam holds 12 values, month t uses p.lam[t % 12] (January..December)."""
    n = len(P)
    if et_method == "SACSMA" and ET_in is None:
        raise ValueError("et_method 'SACSMA' needs the ET_in series.")
    keys = ["S", "G", "S2", "E", "Q", "Qs", "Qb", "Perc", "W", "dS", "mass_residual"]
    out = {k: np.empty(n) for k in keys}
    S, G = float(S0), float(G0)
    monthly_lam = np.ndim(p.lam) == 1
    if monthly_lam and len(p.lam) != 12:
        raise ValueError("Seasonal lambda needs 12 values (January..December).")
    p_month = [replace(p, lam=float(p.lam[k])) for k in range(12)] if monthly_lam else None
    for t in range(n):
        pt = p_month[t % 12] if monthly_lam else p
        r = two_store_model_step(S, G, P[t], PET[t], pt, et_method,
                                 ET_in[t] if ET_in is not None else np.nan)
        for k in keys:
            out[k][t] = r[k]
        S, G = r["S"], r["G"]
    return out



# # src/model.py
# """
# Monthly two-layer parsimonious hydrologic model (PHM): soil store S and groundwater store G.

# Governing equations (manuscript Eqs. 1a-1c)
#     S(t+dt) = S(t) + P(t) - ET(t) - Per(t) - Qq(t)          (1a)
#     G(t+dt) = G(t) + Per(t) - Qb(t)                          (1b)
#     Q(t)    = Qq(t) + Qb(t)                                  (1c)

# Groundwater has a single recharge path, percolation Per, as in the abcd model
# (Thomas, 1981) and the dynamic water balance model (Zhang et al., 2008).

# Order of operations within a month
#     1. Rain enters the soil store            S1 = S(t) + P(t)
#     2. Quickflow from saturation excess      X  = max(S1 - Smax, 0),  Qq = Cqq * X
#        (the remaining excess (1 - Cqq) X stays in the soil store)
#                                              S2 = S1 - Qq
#     3. Evapotranspiration from the soil      ET (scenario-dependent, see below), 0 <= ET <= S2
#     4. Percolation to groundwater            Per = Kperc * (S2 - ET)
#                                              S(t+dt) = S2 - ET - Per
#     5. Groundwater and baseflow              G* = G(t) + Per,  Qb = Kb * G*,  G(t+dt) = G* - Qb
#     6. Streamflow                            Q = Qq + Qb

# Mass balance (exact)
#     [S(t+dt) - S(t)] + [G(t+dt) - G(t)] = P - ET - Qq - Qb = P - ET - Q

# ET formulations (et_method)
#     "BASE"   : PET scaling with soil-moisture stress
#                    ET = min(Ke * PET * min(1, S2 / Sfc) ** beta, S2),
#                    Sfc = 0.3 * Smax (field capacity), beta = 2 (fixed; only Ke is calibrated)
#     "BUDYKO" : Horton Index (Abeshu & Li, 2021, Eq. 13). With W = P - Qq,
#                W - dS = ET + Qb, so ET solves
#                    ET = HI(PET / (ET + Qb(ET)); lambda) * (ET + Qb(ET)),
#                    Qb(ET) = Kb * (G(t) + Kperc * (S2 - ET)),
#                on [0, min(S2, PET)]. g(ET) = rhs - ET is strictly decreasing, so the
#                root is unique (Brent's method); if g(min(S2, PET)) >= 0 the month is
#                water- or energy-limited and ET = min(S2, PET).
# """

# from dataclasses import dataclass
# from math import sqrt

# import numpy as np
# from scipy.optimize import brentq


# # ---------------------------------------------------------
# # Parameters
# # ---------------------------------------------------------
# @dataclass(frozen=True)
# class ModelParams:
#     Smax: float            # soil storage capacity [mm]
#     Kperc: float           # percolation fraction per month [-]
#     Kb: float              # baseflow fraction per month [-]
#     Cqq: float             # quickflow fraction of saturation excess [-]
#     lam: float = np.nan    # Horton Index lambda [-]          (BUDYKO; always passed in)
#     Ke: float = np.nan     # PET scaling [-]                  (BASE; always passed in)


# # Soil-moisture stress of the BASE ET (fixed, not calibrated)
# SFC_FRAC = 0.30            # field capacity as a fraction of Smax
# BETA_ET = 2.0              # stress exponent


# # ---------------------------------------------------------
# # Horton Index, Eq. 13 (conjugate, numerically stable form)
# # ---------------------------------------------------------
# def horton_index(eai, lam):
#     """Horton Index, Eq. 13 (Abeshu & Li, 2021), conjugate (numerically stable) form."""
#     c = lam * (2.0 - lam)
#     if np.isscalar(eai):                                   # single value (used inside _et_hi)
#         return 2.0 * eai / ((1.0 + eai) + sqrt(max((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)))
#     eai = np.asarray(eai, dtype=float)                     # arrays (calibration, checks)
#     disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
#     return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


# def _et_hi(S2: float, G: float, PET: float, p: ModelParams) -> float:
#     """ET = HI(PET / (ET + Qb); lambda) * (ET + Qb),  Qb = Kb * (G + Kperc * (S2 - ET)), on [0, min(S2, PET)]."""
#     e_max = min(S2, PET)
#     if e_max <= 0.0:
#         return 0.0

#     def g(ET):
#         D = ET + p.Kb * (G + p.Kperc * (S2 - ET))          # ET + Qb
#         return horton_index(PET / D, p.lam) * D - ET if D > 0.0 else -ET

#     if g(e_max) >= 0.0:
#         return e_max
#     if g(0.0) <= 0.0:
#         return 0.0
#     return brentq(g, 0.0, e_max, xtol=1e-10)


# def _et_base(S2: float, PET: float, p: ModelParams) -> float:
#     stress = min(1.0, max(S2, 0.0) / max(SFC_FRAC * p.Smax, 1e-12)) ** BETA_ET
#     return min(p.Ke * PET * stress, S2)


# # ---------------------------------------------------------
# # One monthly step (Eqs. 1a-1c)
# # ---------------------------------------------------------
# def two_store_model_step(S: float, G: float, P: float, PET: float,
#                          p: ModelParams, et_method: str = "BUDYKO") -> dict:
#     """Advance one month. Fluxes in mm/month, states in mm."""
#     S0, G0 = float(S), float(G)
#     P = max(float(P), 0.0) if np.isfinite(P) else 0.0
#     PET = max(float(PET), 0.0) if np.isfinite(PET) else 0.0

#     # 1-2. rain into the soil, quickflow from saturation excess
#     S1 = S0 + P
#     X = max(S1 - p.Smax, 0.0)
#     Qq = p.Cqq * X
#     S2 = S1 - Qq

#     # 3. evapotranspiration from the soil
#     if et_method == "BUDYKO":
#         ET = _et_hi(S2, G0, PET, p)
#     elif et_method == "BASE":
#         ET = _et_base(S2, PET, p)
#     else:
#         raise ValueError(f"Unknown et_method: {et_method!r}")

#     # 4. percolation (the only recharge of G)
#     Per = p.Kperc * (S2 - ET)
#     S_next = S2 - ET - Per

#     # 5. groundwater and baseflow
#     G_star = G0 + Per
#     Qb = p.Kb * G_star
#     G_next = G_star - Qb

#     # 6. streamflow
#     Q = Qq + Qb
#     dS = (S_next - S0) + (G_next - G0)

#     return {
#         "S": S_next, "G": G_next,
#         "E": ET, "Q": Q, "Qs": Qq, "Qb": Qb, "Perc": Per,
#         "W": P - Qq,                      # catchment wetting (Horton Index)
#         "dS": dS,                         # total storage change (soil + groundwater)
#         "mass_residual": P - ET - Q - dS,
#     }


# # ---------------------------------------------------------
# # Full run
# # ---------------------------------------------------------
# def run_model(P: np.ndarray, PET: np.ndarray, p: ModelParams, S0: float, G0: float,
#               et_method: str = "BUDYKO") -> dict:
#     """Run over a monthly series; returns arrays of states and fluxes."""
#     n = len(P)
#     keys = ["S", "G", "E", "Q", "Qs", "Qb", "Perc", "W", "dS", "mass_residual"]
#     out = {k: np.empty(n) for k in keys}
#     S, G = float(S0), float(G0)
#     for t in range(n):
#         r = two_store_model_step(S, G, P[t], PET[t], p, et_method)
#         for k in keys:
#             out[k][t] = r[k]
#         S, G = r["S"], r["G"]
#     return out







# # src/model.py
# from dataclasses import dataclass
# import numpy as np


# # ---------------------------------------------------------
# # Model Parameters Dataclass
# # ---------------------------------------------------------
# @dataclass(frozen=True)
# class ModelParams:
#     Smax: float
#     Kperc: float
#     Kb: float
#     Ke: float
#     Cqq: float

#     # soil-moisture stress parameters
#     Sfc_frac: float = 0.30   # field capacity fraction of Smax
#     beta_et: float = 2.0     # nonlinearity for ET stress


# # ---------------------------------------------------------
# # Soil moisture stress function
# # ---------------------------------------------------------
# def soil_moisture_stress(S: float, Smax: float, Sfc_frac: float, beta: float) -> float:
#     """
#     Stress in [0,1]. ET increases with S.
#     """
#     Smax = max(float(Smax), 1e-12)
#     Sfc = max(float(Sfc_frac) * Smax, 1e-6)
#     S = float(S)

#     x = np.clip(S / Sfc, 0.0, 1.0)
#     return float(x ** float(beta))


# # ---------------------------------------------------------
# # Two-Store Model Hydrologic Time Step
# # ---------------------------------------------------------
# def two_store_model_step(
#     S_curr, G_curr, P_t, PET_t, params: ModelParams, ET_override=None
# ):
#     """
#     One timestep update.

#     Returns:
#         S_next, G_next, ET, Q, Qs, Qb, Perc, dS

#     Notes:
#       - dS is soil storage change over the timestep: S_next - S_prev
#         This is provided explicitly so Budyko can use P_eff = P - dS.
#       - Mass balance (soil store): S_next = S_prev + P - Qs - ET - Perc
#     """
#     # keep previous soil storage for dS
#     S_prev = float(S_curr)

#     # inputs
#     P_t = max(float(P_t) if np.isfinite(P_t) else 0.0, 0.0)
#     PET_t = max(float(PET_t) if np.isfinite(PET_t) else 0.0, 0.0)

#     S_curr = float(S_curr) + P_t
#     G_curr = float(G_curr)

#     # -----------------------------------------------------
#     # 2. Quickflow from saturation-excess runoff
#     # -----------------------------------------------------
#     overflow = max(S_curr - float(params.Smax), 0.0)

#     Cqq = float(params.Cqq)
#     if not np.isfinite(Cqq) or Cqq < 0.0:
#         Cqq = 0.0

#     Qs_t_calc = Cqq * overflow
#     Qs_t = min(max(Qs_t_calc, 0.0), S_curr)
#     S_curr -= Qs_t
#     S_curr = max(S_curr, 0.0)

#     # -----------------------------------------------------
#     # 3. Evapotranspiration loss (STATE-DEPENDENT)
#     # -----------------------------------------------------
#     if ET_override is not None and np.isfinite(float(ET_override)):
#         ET_pot = max(float(ET_override), 0.0)
#         ET_t = min(ET_pot, S_curr)
#     else:
#         # Potential ET
#         Ke = float(params.Ke)
#         if not np.isfinite(Ke) or Ke < 0.0:
#             Ke = 0.0
#         ET_pot = Ke * PET_t

#         # moisture stress depends on S
#         stress = soil_moisture_stress(
#             S=S_curr,
#             Smax=float(params.Smax),
#             Sfc_frac=float(params.Sfc_frac),
#             beta=float(params.beta_et),
#         )

#         ET_act = ET_pot * stress

#         # water availability
#         ET_t = min(max(ET_act, 0.0), S_curr)

#     S_curr -= ET_t
#     S_curr = max(S_curr, 0.0)

#     # -----------------------------------------------------
#     # 4. Percolation from soil to groundwater
#     # -----------------------------------------------------
#     Kperc = float(params.Kperc)
#     if not np.isfinite(Kperc) or Kperc < 0.0:
#         Kperc = 0.0

#     Perc_t_calc = Kperc * S_curr
#     Perc_t = min(max(Perc_t_calc, 0.0), S_curr)
#     S_curr -= Perc_t
#     S_curr = max(S_curr, 0.0)

#     # -----------------------------------------------------
#     # 5. Groundwater update and baseflow recession
#     # -----------------------------------------------------
#     G_curr += Perc_t

#     Kb = float(params.Kb)
#     if not np.isfinite(Kb) or Kb < 0.0:
#         Kb = 0.0

#     Qb_t_calc = Kb * G_curr
#     Qb_t = min(max(Qb_t_calc, 0.0), G_curr)
#     G_curr -= Qb_t
#     G_curr = max(G_curr, 0.0)

#     # -----------------------------------------------------
#     # 6. Total streamflow
#     # -----------------------------------------------------
#     Q_t = Qs_t + Qb_t

#     # soil storage change over the timestep
#     dS = float(S_curr - S_prev)

#     return S_curr, G_curr, ET_t, Q_t, Qs_t, Qb_t, Perc_t, dS





























