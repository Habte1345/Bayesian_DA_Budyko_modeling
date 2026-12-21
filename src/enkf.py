"""
enkf.py — state-only ensemble Kalman filter for the two-store PHM, following
Moradkhani, Sorooshian, Gupta & Houser (2005, Adv. Water Resour. 28, 135-147),
Section 2 (state estimation), as written in the manuscript (Eqs. 4-12).
Parameters come from channel 1 (PHM with SAC-SMA ET given) and are held fixed.

Forecast model and observation (one PHM engine)
    Forecast      the Base PHM ensemble: ET_ke = Ke * PET * min(1, S2 / Smax)
    Observation   ET_B, the monthly ET of a separate deterministic Budyko PHM run
                  (same parameters; Horton Index ET with the fixed lambda and that run's own Qb,
                  Abeshu & Li, 2021, Eq. 13). ET_B is computed before the filter runs and
                  is not computed from the forecast ensemble's states.

Monthly cycle (each member i; steps of src/model.py)
    1-2  forecast    S1 = S + P_i,  Qq = Cqq * max(S1 - Smax, 0),  S2 = S1 - Qq
    3    prediction  ET_ke,i = min(Ke * PET_i * min(1, S2 / Smax), S2)               (9)
         update      d_i = K (ET_B,i - ET_ke,i)                                       (12)
                     K = cov(S2, ET_ke) / (var(ET_ke) + R),  R = (rho * ET_B)^2        (11)
                     ET_B,i = ET_B + v_i,  sd(v) = rho * ET_B                          (10)
                     v_i centred to zero ensemble mean and rescaled by sqrt(n / (n - 1))
                     (perturbed observations as in DAPPER, dapper/da_methods/ensemble.py)
         transfer    S2_i+ = S2_i + d_i,  G*_i = G_i + Per_i - d_i,
                     with -S2_i <= d_i <= G_i + Per_f,i  (Per_f: prior percolation)
    3-6  month recomputed from S2+: ET, Per = Kperc (S2+ - ET), S = S2+ - ET - Per,
         G* = G + Per - d, Qb = Kb G*, G = G* - Qb, Q = Qq + Qb
    The updated variable is S2, the soil water from which ET is computed. The water for
    the update is moved between the soil store and the water reaching the groundwater
    store in that month (G + Per), so the update creates or removes no water (water-balance constraint, after
    Pan & Wood, 2006, J. Hydrometeorol. 7, 534-547): when ET_B > ET_ke, water moves from G
    to S2 (more ET, less Qb); when ET_B < ET_ke, from S2 to G. ET and Q reported for
    month t are those of the recomputed month. Forcing perturbation (Eq. 8):
    P_i, PET_i = u (1 + gamma z). Open loop: the same ensemble and random draws, without updates.

    Ensemble check NRR = Ra / E[Ra],  E[Ra] = sqrt((n + 1) / (2 n))  (Moradkhani et al., 2005,
    Eqs. 14-18), from the prior ET_ke ensemble against ET_B.
    Tuning        gamma, rho and n chosen so that NRR is closest to 1; see tune_basin()

  Initial ensemble: S0, G0 from the warm-up plus Gaussian spread (sd = init_std_frac * Smax).
  Perturbed forcings below zero are set to zero. The transfer is limited so that
  S2+ >= 0 and d <= G + Per_f; the part of K (ET_B,i - ET_ke,i) removed by these limits is
  recorded. If G* would still fall below zero it is set to zero and the added water is
  recorded in mass_residual.

Water balance
  transfer=True (default): each member's month closes exactly, P - ET - Q - dS = 0.
  transfer=False: standard EnKF; S2 alone is updated (G unchanged), and the month closes with
  the update counted as an addition, P - ET - Q - dS + increment = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ModelParams


# ============================================================
# Configuration
# ============================================================
@dataclass
class EnKFConfig:
    nens: int = 50             # ensemble size n (tuned with NRR)
    gamma: float = 0.05        # forcing (P, PET) error sd as fraction of value, Eq. 8
    rho: float = 0.10          # observation (ET_B) error sd as fraction of value, Eq. 10
    proc_std_frac: float = 0.0  # additive state noise, sd as fraction of Smax
    init_std_frac: float = 0.05  # initial-state ensemble spread, sd as fraction of Smax
    seed: int = 42
    transfer: bool = True      # True: update water moved from/to G + Per (no water created);
                               # False: water added to/removed from S2 only (standard EnKF)


def _et_base(S2: np.ndarray, PET: np.ndarray, p: ModelParams) -> np.ndarray:
    """Base ET of src/model.py for an ensemble: min(Ke * PET * min(1, S2 / Smax), S2)."""
    return np.minimum(p.Ke * PET * np.minimum(1.0, np.maximum(S2, 0.0) / p.Smax), S2)


# ============================================================
# Ensemble filter
# ============================================================
def run_enkf(P: np.ndarray, PET: np.ndarray, p: ModelParams, et_obs: np.ndarray,
             S0: float, G0: float, cfg: EnKFConfig, assimilate: bool = True) -> dict:
    """
    Run the filter over the monthly series with the Base PHM as forecast model and
    et_obs (ET_B, the ET of the separate Budyko PHM run) as observation. With
    assimilate=False the same perturbed ensemble is propagated without updates
    (open loop); the random draws are identical in both modes.

    Returns (length-T arrays unless noted)
      ET_f, Q_f, Qb_f     ensemble means of ET, Q and Qb of the month (after the update)
      ET_f_sd, Q_f_sd     ensemble standard deviations of ET and Q
      Q_f_p05, Q_f_p95    Q percentiles
      ET_f_ens            (T, n) prior ET_ke ensemble (before the update), for NRR
      ET_prior            prior ET_ke ensemble mean
      ET_obs, ET_obs_sd   observation ET_B and its error sd (rho * ET_B)
      S_a, G_a            end-of-month ensemble means of S and G
      increment           mean water moved from G + Per to S2 by the update [mm] (negative: S2 to G);
                          with transfer=False, mean water added to S2 [mm]
      bound_adjust        mean of the transfer removed by the limits S2+ >= 0, d <= G + Per_f [mm]
      innovation          ET_B - mean(ET_ke)
      assimilated         bool, observation used at t
      dS_f, mass_residual storage change (S + G) minus water added by the update (transfer=False),
                          and P - ET - Q - dS_f of the ensemble mean
    """
    n, T = int(cfg.nens), len(P)
    rng = np.random.default_rng(cfg.seed)
    Smax = p.Smax

    rng0 = np.random.default_rng(cfg.seed + 1)                  # initial ensemble
    S = np.maximum(S0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0)
    G = np.maximum(G0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0)

    keys = ["ET_f", "Q_f", "Qb_f", "ET_f_sd", "Q_f_sd", "Q_f_p05", "Q_f_p95", "ET_prior",
            "ET_obs", "ET_obs_sd", "S_a", "G_a", "increment", "bound_adjust", "innovation",
            "dS_f", "mass_residual"]
    out = {k: np.full(T, np.nan) for k in keys}
    out["assimilated"] = np.zeros(T, dtype=bool)
    out["ET_f_ens"] = np.full((T, n), np.nan)

    for t in range(T):
        # ---- random draws (always drawn, so DA and open loop share them) ----
        zP = rng.standard_normal(n)
        zE = rng.standard_normal(n)
        zS = rng.standard_normal(n)
        zG = rng.standard_normal(n)
        zY = rng.standard_normal(n)

        P_t = P[t] if np.isfinite(P[t]) else 0.0
        E_t = PET[t] if np.isfinite(PET[t]) else 0.0
        Pi = np.maximum(P_t + cfg.gamma * P_t * zP, 0.0)          # Eq. 8
        Ei = np.maximum(E_t + cfg.gamma * E_t * zE, 0.0)

        # ---- steps 1-2: rain and quickflow (Eq. 7) ----
        S_prev, G_prev = S.copy(), G.copy()
        S1 = S + Pi
        Qq = p.Cqq * np.maximum(S1 - Smax, 0.0)
        S2 = S1 - Qq

        # ---- step 3: prior Base ET (Eq. 9) ----
        ET0 = _et_base(S2, Ei, p)
        out["ET_f_ens"][t] = ET0
        out["ET_prior"][t] = ET0.mean()

        # ---- observation ET_B from the separate Budyko PHM run (Eq. 6) ----
        y = float(et_obs[t]) if np.isfinite(et_obs[t]) else np.nan
        out["ET_obs"][t] = y
        out["ET_obs_sd"][t] = cfg.rho * y

        # ---- update of S2 with water moved from/to G (Eqs. 10-12) ----
        S2a = S2
        d = np.zeros(n)
        if assimilate and np.isfinite(y) and y > 0.0:
            sd_y = cfg.rho * y
            R = sd_y ** 2
            v = (zY - zY.mean()) * np.sqrt(n / (n - 1.0))         # centred perturbations
            y_i = y + sd_y * v                                    # Eq. 10
            Ya = ET0 - ET0.mean()
            Syy = Ya @ Ya / (n - 1)
            if Syy + R > 0.0:
                Sxy = (S2 - S2.mean()) @ Ya / (n - 1)
                K = Sxy / (Syy + R)                               # Eq. 11
                d_raw = K * (y_i - ET0)                           # Eq. 12
                if cfg.transfer:
                    Per_f = p.Kperc * (S2 - ET0)                  # prior percolation
                    d = np.clip(d_raw, -S2, G + Per_f)            # S2+ >= 0, G* >= 0
                else:
                    d = np.maximum(d_raw, -S2)                    # S2+ >= 0, water added
                S2a = S2 + d
                out["bound_adjust"][t] = (d - d_raw).mean()
                out["innovation"][t] = y - ET0.mean()
                out["assimilated"][t] = True
        out["increment"][t] = d.mean()

        # ---- steps 3-6 from the updated S2 and G ----
        ET = _et_base(S2a, Ei, p)
        Per = p.Kperc * (S2a - ET)
        S = S2a - ET - Per
        G_star = np.maximum(G + Per - d, 0.0) if cfg.transfer else G + Per
        Qb = p.Kb * G_star
        G = G_star - Qb
        Q = Qq + Qb
        if cfg.proc_std_frac > 0.0:
            S = np.maximum(S + cfg.proc_std_frac * Smax * zS, 0.0)
            G = np.maximum(G + cfg.proc_std_frac * Smax * zG, 0.0)

        out["ET_f"][t], out["Q_f"][t], out["Qb_f"][t] = ET.mean(), Q.mean(), Qb.mean()
        out["ET_f_sd"][t], out["Q_f_sd"][t] = ET.std(ddof=1), Q.std(ddof=1)
        out["Q_f_p05"][t], out["Q_f_p95"][t] = np.percentile(Q, [5, 95])
        added = 0.0 if cfg.transfer else d.mean()                 # water added by the update
        dS_f = (S + G).mean() - (S_prev + G_prev).mean() - added
        out["dS_f"][t] = dS_f
        out["mass_residual"][t] = Pi.mean() - ET.mean() - Q.mean() - dS_f
        out["S_a"][t], out["G_a"][t] = S.mean(), G.mean()

    return out


# ============================================================
# Normalized RMSE ratio (Eqs. 14-18)
# ============================================================
def nrr(ens: np.ndarray, obs: np.ndarray) -> float:
    """
    Normalized RMSE ratio, Moradkhani et al. (2005) Eqs. 14-18.
    ens (T, n) forecast ensemble of the observed variable; obs (T,).

    R1 is the time-averaged RMSE of the ensemble mean and R2 the mean RMSE of
    the members (both root of the time-mean squared error), consistent with
    E[Ra] = sqrt((n+1)/2n), which is derived from mean squared errors.
    NRR > 1 too little spread, NRR < 1 too much spread.
    """
    m = np.isfinite(obs) & np.all(np.isfinite(ens), axis=1)
    ens, obs = ens[m], obs[m]
    T, n = ens.shape
    if T < 2 or n < 2:
        return np.nan
    R1 = np.sqrt(np.mean((ens.mean(axis=1) - obs) ** 2))              # Eq. 15
    R2 = np.mean(np.sqrt(np.mean((ens - obs[:, None]) ** 2, axis=0)))  # Eq. 16
    Ra = R1 / R2                                                       # Eq. 14
    return float(Ra / np.sqrt((n + 1) / (2.0 * n)))                    # Eqs. 17, 18


# ============================================================
# Hyper-parameter tuning for one basin (Sections 2.2-2.3)
# ============================================================
def tune_basin(P: np.ndarray, PET: np.ndarray, p: ModelParams, et_obs: np.ndarray,
               S0: float, G0: float, base: EnKFConfig, combos: list[tuple],
               mask: np.ndarray) -> list[tuple]:
    """
    NRR of the forecast ET ensemble against ET_B over the months in mask for each
    (gamma, rho, nens) in combos. Returns [(gamma, rho, nens, NRR), ...].
    """
    out = []
    for gamma, rho, nens in combos:
        cfg = EnKFConfig(nens=int(nens), gamma=float(gamma), rho=float(rho),
                         proc_std_frac=base.proc_std_frac, init_std_frac=base.init_std_frac,
                         seed=base.seed)
        a = run_enkf(P, PET, p, et_obs, S0, G0, cfg, assimilate=True)
        out.append((gamma, rho, nens, nrr(a["ET_f_ens"][mask], a["ET_obs"][mask])))
    return out







# """
# enkf.py — state-only ensemble Kalman filter for the two-store PHM, following
# Moradkhani, Sorooshian, Gupta & Houser (2005, Adv. Water Resour. 28, 135-147),
# Section 2 (state estimation). Parameters are calibrated outside the DA and held
# fixed, so the dual parameter filter of their Section 3 is not used.

# Algorithm (equation numbers of Moradkhani et al., 2005)
#     Forecast      x_i(t+1) = f(x_i+(t), u_i(t), theta) + w_i(t)                 (4)
#                   u_i(t)   = u(t) + zeta_i(t),  sd(zeta) = gamma * u(t)          (5, 12)
#     Prediction    yhat_i   = h(x_i(t+1)) = model ET of member i                  (10)
#     Obs. replicate y_i     = y + eta_i,  sd(eta) = sigma_y(t)                    (9, 13)
#     Gain          K = Sigma_xy (Sigma_yy + R(t))^-1,  R(t) = sigma_y(t)^2         (11)
#     Update        x_i+ = x_i + K (y_i - yhat_i)                                   (8)
#     Ensemble check NRR = Ra / E[Ra],  E[Ra] = sqrt((n + 1) / (2 n))               (14-18)
#     Tuning        gamma and n chosen so that NRR is closest to 1 (Sections 2.2-2.3);
#                   see tune_basin()

# Observation error sigma_y(t)
#   obs_error = "hi_residual" (default): derived from data, not tuned. sigma_HI is the RMSE
#   between data HI = E/(E + Qb) and Eq. 13 HI(EAI; lambda) over 2000-2009 (E = SAC-SMA ET,
#   Qb = baseflow of the same model run). sigma_y(t) = |ET_HI(HI + sigma_HI) - ET_HI(HI - sigma_HI)| / 2,
#   i.e. the HI error carried through the implicit inversion of Eq. 13, bounded below by
#   obs_sd_min_frac * y. Months with HI near 1 (inversion poorly conditioned) get large sigma_y.
#   obs_error = "rho": sigma_y(t) = rho * y (Moradkhani et al., 2005, Eq. 13).
#   State x = [S, G]. Initial ensemble: S0, G0 from the warm-up plus Gaussian spread
#   (sd = init_std_frac * Smax), bounded as below. Forcing u = [P, PET]. Error sd proportional to magnitude
#   (gamma, rho as fractions). Perturbed forcings below zero are set to zero.
#   After the update S >= 0 and G >= 0 (the soil store may hold water above Smax,
#   as in the model, Eq. 1a); the amount added by these bounds is recorded.

# Observation y (Budyko / Horton Index ET)
#   ET_HI(t) solves  E = HI(PET / (E + Qb); lambda) * (E + Qb)   (Abeshu & Li, 2021, Eq. 13,
#   W - dS = E + Qb) from PET, observed baseflow Qb and the calibrated lambda only (no model
#   state). g(E) = rhs - E is non-increasing on [0, PET] with g(0) >= 0 >= g(PET); the root is
#   found by Brent's method. Months with Qb < qb_min are treated as missing (HI -> 1 as Qb -> 0
#   and E is not identifiable).

# Water balance
#   Each member's forecast step closes exactly (src/model.py). The analysis adds
#   increment(t) = mean(S+G)_analysis - mean(S+G)_forecast, so for the ensemble mean
#   P - ET - Q - dS_forecast = 0 and dS_total = dS_forecast + increment.
# """

# from __future__ import annotations

# from dataclasses import dataclass
# from math import sqrt

# import numpy as np
# from scipy.optimize import brentq

# from .model import ModelParams, horton_index, two_store_model_step


# # ============================================================
# # Configuration
# # ============================================================
# @dataclass
# class EnKFConfig:
#     nens: int = 50             # ensemble size n (tuned with NRR, Section 2.2)
#     gamma: float = 0.05        # forcing (P, PET) error sd as fraction of value, Eq. 12
#     rho: float = 0.10          # observation error sd as fraction of value, Eq. 13 (obs_error = "rho")
#     obs_error: str = "hi_residual"  # "hi_residual" (sigma_y from the Horton Index residual) or "rho"
#     obs_sd_min_frac: float = 0.05  # lower bound of sigma_y as fraction of y (obs_error = "hi_residual")
#     proc_std_frac: float = 0.0  # additive state noise w (Eq. 4), sd as fraction of Smax
#     init_std_frac: float = 0.2  # initial-state ensemble spread, sd as fraction of Smax
#     qb_min: float = 0.1        # mm/month; ET_HI treated as missing below this baseflow
#     seed: int = 42


# # ============================================================
# # Observation: Budyko (Horton Index) ET from PET, observed baseflow and lambda
# # ============================================================
# def _et_hi_inverse(ep: float, qb: float, c: float, dh: float = 0.0) -> float:
#     """Root of E = (HI(PET / (E + Qb)) + dh) (E + Qb) on [0, PET] (Eq. 13 with HI shifted by dh)."""
#     def g(E):
#         D = E + qb
#         y = ep / D
#         hi = 2.0 * y / ((1.0 + y) + sqrt(max((1.0 + y) ** 2 - 4.0 * c * y, 0.0)))
#         return D * (hi + dh) - E

#     if g(ep) >= 0.0:
#         return ep
#     if g(0.0) <= 0.0:
#         return 0.0
#     return brentq(g, 0.0, ep, xtol=1e-10)


# def _valid_month(ep, qb, qb_min) -> bool:
#     return bool(np.isfinite(ep) and np.isfinite(qb) and ep > 0.0 and qb >= qb_min)


# def budyko_et_observation(PET: np.ndarray, Qb: np.ndarray, lam: float,
#                           qb_min: float = 0.1) -> np.ndarray:
#     PET = np.asarray(PET, dtype=float)
#     Qb = np.asarray(Qb, dtype=float)
#     out = np.full(PET.shape, np.nan)
#     c = lam * (2.0 - lam)
#     for t in range(PET.size):
#         if _valid_month(PET[t], Qb[t], qb_min):
#             out[t] = _et_hi_inverse(PET[t], Qb[t], c)
#     return out


# def hi_residual_sigma(E: np.ndarray, PET: np.ndarray, Qb: np.ndarray, lam: float,
#                     mask: np.ndarray, min_wetting: float = 1.0) -> float:
#     """
#     RMSE between data HI = E / (E + Qb) and Eq. 13 HI(PET / (E + Qb); lambda) over the
#     months in mask (same definition and month screening as the lambda calibration).
#     """
#     E, PET, Qb = (np.asarray(v, dtype=float) for v in (E, PET, Qb))
#     wet = E + Qb
#     m = mask & np.isfinite(wet) & np.isfinite(PET) & (wet >= min_wetting) & (E >= 0) & (PET >= 0)
#     if m.sum() < 12:
#         return np.nan
#     r = E[m] / wet[m] - horton_index(PET[m] / wet[m], lam)
#     return float(np.sqrt(np.mean(r ** 2)))


# def obs_error_sd(PET: np.ndarray, Qb: np.ndarray, y: np.ndarray, lam: float,
#                  sigma_hi: float, min_frac: float = 0.05) -> np.ndarray:
#     """sigma_y(t): HI error sigma_hi carried through the inversion of Eq. 13."""
#     PET, Qb, y = (np.asarray(v, dtype=float) for v in (PET, Qb, y))
#     out = np.full(y.shape, np.nan)
#     c = lam * (2.0 - lam)
#     for t in range(y.size):
#         if not np.isfinite(y[t]):
#             continue
#         e_hi = _et_hi_inverse(PET[t], Qb[t], c, +sigma_hi)
#         e_lo = _et_hi_inverse(PET[t], Qb[t], c, -sigma_hi)
#         out[t] = max(0.5 * abs(e_hi - e_lo), min_frac * y[t])
#     return out


# # ============================================================
# # Ensemble filter
# # ============================================================
# def run_enkf(P: np.ndarray, PET: np.ndarray, y_obs: np.ndarray, p: ModelParams,
#              S0: float, G0: float, cfg: EnKFConfig, assimilate: bool = True,
#              et_method: str = "BUDYKO", y_sd: np.ndarray | None = None) -> dict:
#     """
#     Run the filter over the monthly series. With assimilate=False the same
#     perturbed ensemble is propagated without updates (open loop); the random
#     draws are identical in both modes. y_sd: observation error sd per month
#     (obs_error = "hi_residual"); if None, sd = rho * y.

#     Returns (length-T arrays unless noted)
#       ET_f, Q_f           forecast (prior) ensemble means of ET and Q
#       ET_f_sd, Q_f_sd     forecast ensemble standard deviations
#       Q_f_p05, Q_f_p95    forecast Q percentiles
#       ET_f_ens            (T, n) forecast ET ensemble, for NRR
#       S_a, G_a            analysis ensemble means (forecast means if no update)
#       increment           mean(S+G) analysis - forecast [mm]
#       bound_adjust        part of the increment caused by the state bounds [mm]
#       innovation          y - mean(yhat)
#       assimilated         bool, observation used at t
#       dS_f, mass_residual forecast storage change and P - ET - Q - dS_f of the mean
#     """
#     n, T = int(cfg.nens), len(P)
#     rng = np.random.default_rng(cfg.seed)
#     Smax = p.Smax

#     rng0 = np.random.default_rng(cfg.seed + 1)                  # initial ensemble
#     S = np.maximum(S0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0)
#     G = np.maximum(G0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0)

#     keys = ["ET_f", "Q_f", "ET_f_sd", "Q_f_sd", "Q_f_p05", "Q_f_p95", "S_a", "G_a",
#             "increment", "bound_adjust", "innovation", "dS_f", "mass_residual"]
#     out = {k: np.full(T, np.nan) for k in keys}
#     out["assimilated"] = np.zeros(T, dtype=bool)
#     out["ET_f_ens"] = np.full((T, n), np.nan)

#     ET = np.empty(n)
#     Q = np.empty(n)
#     Sf = np.empty(n)
#     Gf = np.empty(n)
#     Pi = np.empty(n)
#     Ei = np.empty(n)

#     for t in range(T):
#         # ---- random draws (always drawn, so DA and open loop share them) ----
#         zP = rng.standard_normal(n)
#         zE = rng.standard_normal(n)
#         zS = rng.standard_normal(n)
#         zG = rng.standard_normal(n)
#         zY = rng.standard_normal(n)

#         P_t = P[t] if np.isfinite(P[t]) else 0.0
#         E_t = PET[t] if np.isfinite(PET[t]) else 0.0
#         np.maximum(P_t + cfg.gamma * P_t * zP, 0.0, out=Pi)      # Eqs. 5, 12
#         np.maximum(E_t + cfg.gamma * E_t * zE, 0.0, out=Ei)

#         # ---- forecast (Eq. 4) ----
#         S_prev, G_prev = S.copy(), G.copy()
#         for i in range(n):
#             r = two_store_model_step(S[i], G[i], Pi[i], Ei[i], p, et_method)
#             Sf[i], Gf[i], ET[i], Q[i] = r["S"], r["G"], r["E"], r["Q"]
#         if cfg.proc_std_frac > 0.0:                               # additive w (Eq. 4)
#             Sf = np.maximum(Sf + cfg.proc_std_frac * Smax * zS, 0.0)
#             Gf = np.maximum(Gf + cfg.proc_std_frac * Smax * zG, 0.0)

#         out["ET_f"][t], out["Q_f"][t] = ET.mean(), Q.mean()
#         out["ET_f_sd"][t], out["Q_f_sd"][t] = ET.std(ddof=1), Q.std(ddof=1)
#         out["Q_f_p05"][t], out["Q_f_p95"][t] = np.percentile(Q, [5, 95])
#         out["ET_f_ens"][t] = ET
#         dS_f = (Sf + Gf).mean() - (S_prev + G_prev).mean()
#         out["dS_f"][t] = dS_f
#         out["mass_residual"][t] = Pi.mean() - ET.mean() - Q.mean() - dS_f

#         y = y_obs[t]
#         Sa, Ga = Sf.copy(), Gf.copy()
#         if assimilate and np.isfinite(y) and y > 0.0:
#             # ---- update (Eqs. 8, 9, 11, 13) ----
#             sd_y = y_sd[t] if y_sd is not None and np.isfinite(y_sd[t]) else cfg.rho * y
#             R = sd_y ** 2
#             y_i = y + sd_y * zY                                   # Eq. 9
#             X = np.vstack([Sf, Gf])                               # (2, n)
#             Xa = X - X.mean(axis=1, keepdims=True)
#             Ya = ET - ET.mean()
#             Syy = Ya @ Ya / (n - 1)
#             if Syy + R > 0.0:
#                 Sxy = Xa @ Ya / (n - 1)                           # (2,)
#                 K = Sxy / (Syy + R)                               # Eq. 11
#                 Xu = X + np.outer(K, y_i - ET)                    # Eq. 8
#                 Sa = np.maximum(Xu[0], 0.0)
#                 Ga = np.maximum(Xu[1], 0.0)
#                 out["bound_adjust"][t] = (Sa + Ga).mean() - (Xu[0] + Xu[1]).mean()
#                 out["innovation"][t] = y - ET.mean()
#                 out["assimilated"][t] = True

#         out["increment"][t] = (Sa + Ga).mean() - (Sf + Gf).mean()
#         out["S_a"][t], out["G_a"][t] = Sa.mean(), Ga.mean()
#         S, G = Sa, Ga

#     return out


# # ============================================================
# # Normalized RMSE ratio (Eqs. 14-18)
# # ============================================================
# def nrr(ens: np.ndarray, obs: np.ndarray) -> float:
#     """
#     Normalized RMSE ratio, Moradkhani et al. (2005) Eqs. 14-18.
#     ens (T, n) forecast ensemble of the observed variable; obs (T,).

#     R1 is the time-averaged RMSE of the ensemble mean and R2 the mean RMSE of
#     the members (both root of the time-mean squared error), consistent with
#     E[Ra] = sqrt((n+1)/2n), which is derived from mean squared errors.
#     NRR > 1 too little spread, NRR < 1 too much spread.
#     """
#     m = np.isfinite(obs) & np.all(np.isfinite(ens), axis=1)
#     ens, obs = ens[m], obs[m]
#     T, n = ens.shape
#     if T < 2 or n < 2:
#         return np.nan
#     R1 = np.sqrt(np.mean((ens.mean(axis=1) - obs) ** 2))              # Eq. 15
#     R2 = np.mean(np.sqrt(np.mean((ens - obs[:, None]) ** 2, axis=0)))  # Eq. 16
#     Ra = R1 / R2                                                       # Eq. 14
#     return float(Ra / np.sqrt((n + 1) / (2.0 * n)))                    # Eqs. 17, 18


# # ============================================================
# # Hyper-parameter tuning for one basin (Sections 2.2-2.3)
# # ============================================================
# def tune_basin(P: np.ndarray, PET: np.ndarray, y_obs: np.ndarray, p: ModelParams,
#                S0: float, G0: float, base: EnKFConfig, combos: list[tuple],
#                mask: np.ndarray, y_sd: np.ndarray | None = None) -> list[tuple]:
#     """
#     NRR of the forecast ET ensemble over the months in mask for each
#     (gamma, rho, nens) in combos. Returns [(gamma, rho, nens, NRR), ...].
#     With y_sd given (obs_error = "hi_residual") rho is not used.
#     """
#     out = []
#     for gamma, rho, nens in combos:
#         cfg = EnKFConfig(nens=int(nens), gamma=float(gamma), rho=float(rho),
#                          obs_error=base.obs_error, obs_sd_min_frac=base.obs_sd_min_frac,
#                          proc_std_frac=base.proc_std_frac, init_std_frac=base.init_std_frac,
#                          qb_min=base.qb_min, seed=base.seed)
#         a = run_enkf(P, PET, y_obs, p, S0, G0, cfg, assimilate=True, y_sd=y_sd)
#         out.append((gamma, rho, nens, nrr(a["ET_f_ens"][mask], y_obs[mask])))
#     return out












# """
# enkf.py — state-only ensemble Kalman filter for the two-store PHM, following
# Moradkhani, Sorooshian, Gupta & Houser (2005, Adv. Water Resour. 28, 135-147),
# Section 2 (state estimation). Parameters are calibrated outside the DA and held
# fixed, so the dual parameter filter of their Section 3 is not used.

# Algorithm (equation numbers of Moradkhani et al., 2005)
#     Forecast      x_i(t+1) = f(x_i+(t), u_i(t), theta) + w_i(t)                 (4)
#                   u_i(t)   = u(t) + zeta_i(t),  sd(zeta) = gamma * u(t)          (5, 12)
#     Prediction    yhat_i   = h(x_i(t+1)) = model ET of member i                  (10)
#     Obs. replicate y_i     = y + eta_i,  sd(eta) = rho * y                       (9, 13)
#     Gain          K = Sigma_xy (Sigma_yy + Sigma_y)^-1                            (11)
#     Update        x_i+ = x_i + K (y_i - yhat_i)                                   (8)
#     Ensemble check NRR = Ra / E[Ra],  E[Ra] = sqrt((n + 1) / (2 n))               (14-18)
#     Tuning        gamma, rho and n chosen so that NRR is closest to 1 (Sections 2.2-2.3);
#                   see tune_basin()
#   State x = [S, G]. Initial ensemble: S0, G0 from the warm-up plus Gaussian spread
#   (sd = init_std_frac * Smax), bounded as below. Forcing u = [P, PET]. Error sd proportional to magnitude
#   (gamma, rho as fractions). Perturbed forcings below zero are set to zero.
#   After the update S is kept in [0, Smax] and G >= 0; the amount removed or added
#   by these bounds is recorded.

# Observation y (Budyko / Horton Index ET)
#   ET_HI(t) solves  E = HI(PET / (E + Qb); lambda) * (E + Qb)   (Abeshu & Li, 2021, Eq. 13,
#   W - dS = E + Qb) from PET, observed baseflow Qb and the calibrated lambda only (no model
#   state). g(E) = rhs - E is non-increasing on [0, PET] with g(0) >= 0 >= g(PET); the root is
#   found by Brent's method. Months with Qb < qb_min are treated as missing (HI -> 1 as Qb -> 0
#   and E is not identifiable).

# Water balance
#   Each member's forecast step closes exactly (src/model.py). The analysis adds
#   increment(t) = mean(S+G)_analysis - mean(S+G)_forecast, so for the ensemble mean
#   P - ET - Q - dS_forecast = 0 and dS_total = dS_forecast + increment.
# """

# from __future__ import annotations

# from dataclasses import dataclass
# from math import sqrt

# import numpy as np
# from scipy.optimize import brentq

# from .model import ModelParams, horton_index, two_store_model_step


# # ============================================================
# # Configuration
# # ============================================================
# @dataclass
# class EnKFConfig:
#     nens: int = 50             # ensemble size n (tuned with NRR, Section 2.2)
#     gamma: float = 0.05        # forcing (P, PET) error sd as fraction of value, Eq. 12
#     rho: float = 0.10          # observation error sd as fraction of value, Eq. 13
#     proc_std_frac: float = 0.0  # additive state noise w (Eq. 4), sd as fraction of Smax
#     init_std_frac: float = 0.2  # initial-state ensemble spread, sd as fraction of Smax
#     qb_min: float = 0.1        # mm/month; ET_HI treated as missing below this baseflow
#     seed: int = 42


# # ============================================================
# # Observation: Budyko (Horton Index) ET from PET, observed baseflow and lambda
# # ============================================================
# def budyko_et_observation(PET: np.ndarray, Qb: np.ndarray, lam: float,
#                           qb_min: float = 0.1) -> np.ndarray:
#     PET = np.asarray(PET, dtype=float)
#     Qb = np.asarray(Qb, dtype=float)
#     out = np.full(PET.shape, np.nan)
#     c = lam * (2.0 - lam)
#     for t in range(PET.size):
#         ep, qb = PET[t], Qb[t]
#         if not (np.isfinite(ep) and np.isfinite(qb)) or ep <= 0.0 or qb < qb_min:
#             continue

#         def g(E):
#             D = E + qb
#             y = ep / D
#             hi = 2.0 * y / ((1.0 + y) + sqrt(max((1.0 + y) ** 2 - 4.0 * c * y, 0.0)))
#             return D * hi - E

#         out[t] = ep if g(ep) >= 0.0 else brentq(g, 0.0, ep, xtol=1e-10)
#     return out


# # ============================================================
# # Ensemble filter
# # ============================================================
# def run_enkf(P: np.ndarray, PET: np.ndarray, y_obs: np.ndarray, p: ModelParams,
#              S0: float, G0: float, cfg: EnKFConfig, assimilate: bool = True,
#              et_method: str = "BUDYKO") -> dict:
#     """
#     Run the filter over the monthly series. With assimilate=False the same
#     perturbed ensemble is propagated without updates (open loop); the random
#     draws are identical in both modes.

#     Returns (length-T arrays unless noted)
#       ET_f, Q_f           forecast (prior) ensemble means of ET and Q
#       ET_f_sd, Q_f_sd     forecast ensemble standard deviations
#       Q_f_p05, Q_f_p95    forecast Q percentiles
#       ET_f_ens            (T, n) forecast ET ensemble, for NRR
#       S_a, G_a            analysis ensemble means (forecast means if no update)
#       increment           mean(S+G) analysis - forecast [mm]
#       bound_adjust        part of the increment caused by the state bounds [mm]
#       innovation          y - mean(yhat)
#       assimilated         bool, observation used at t
#       dS_f, mass_residual forecast storage change and P - ET - Q - dS_f of the mean
#     """
#     n, T = int(cfg.nens), len(P)
#     rng = np.random.default_rng(cfg.seed)
#     Smax = p.Smax

#     rng0 = np.random.default_rng(cfg.seed + 1)                  # initial ensemble
#     S = np.clip(S0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0, Smax)
#     G = np.maximum(G0 + cfg.init_std_frac * Smax * rng0.standard_normal(n), 0.0)

#     keys = ["ET_f", "Q_f", "ET_f_sd", "Q_f_sd", "Q_f_p05", "Q_f_p95", "S_a", "G_a",
#             "increment", "bound_adjust", "innovation", "dS_f", "mass_residual"]
#     out = {k: np.full(T, np.nan) for k in keys}
#     out["assimilated"] = np.zeros(T, dtype=bool)
#     out["ET_f_ens"] = np.full((T, n), np.nan)

#     ET = np.empty(n)
#     Q = np.empty(n)
#     Sf = np.empty(n)
#     Gf = np.empty(n)
#     Pi = np.empty(n)
#     Ei = np.empty(n)

#     for t in range(T):
#         # ---- random draws (always drawn, so DA and open loop share them) ----
#         zP = rng.standard_normal(n)
#         zE = rng.standard_normal(n)
#         zS = rng.standard_normal(n)
#         zG = rng.standard_normal(n)
#         zY = rng.standard_normal(n)

#         P_t = P[t] if np.isfinite(P[t]) else 0.0
#         E_t = PET[t] if np.isfinite(PET[t]) else 0.0
#         np.maximum(P_t + cfg.gamma * P_t * zP, 0.0, out=Pi)      # Eqs. 5, 12
#         np.maximum(E_t + cfg.gamma * E_t * zE, 0.0, out=Ei)

#         # ---- forecast (Eq. 4) ----
#         S_prev, G_prev = S.copy(), G.copy()
#         for i in range(n):
#             r = two_store_model_step(S[i], G[i], Pi[i], Ei[i], p, et_method)
#             Sf[i], Gf[i], ET[i], Q[i] = r["S"], r["G"], r["E"], r["Q"]
#         if cfg.proc_std_frac > 0.0:                               # additive w (Eq. 4)
#             Sf = np.clip(Sf + cfg.proc_std_frac * Smax * zS, 0.0, Smax)
#             Gf = np.maximum(Gf + cfg.proc_std_frac * Smax * zG, 0.0)

#         out["ET_f"][t], out["Q_f"][t] = ET.mean(), Q.mean()
#         out["ET_f_sd"][t], out["Q_f_sd"][t] = ET.std(ddof=1), Q.std(ddof=1)
#         out["Q_f_p05"][t], out["Q_f_p95"][t] = np.percentile(Q, [5, 95])
#         out["ET_f_ens"][t] = ET
#         dS_f = (Sf + Gf).mean() - (S_prev + G_prev).mean()
#         out["dS_f"][t] = dS_f
#         out["mass_residual"][t] = Pi.mean() - ET.mean() - Q.mean() - dS_f

#         y = y_obs[t]
#         Sa, Ga = Sf.copy(), Gf.copy()
#         if assimilate and np.isfinite(y) and y > 0.0:
#             # ---- update (Eqs. 8, 9, 11, 13) ----
#             R = (cfg.rho * y) ** 2
#             y_i = y + cfg.rho * y * zY                            # Eq. 9
#             X = np.vstack([Sf, Gf])                               # (2, n)
#             Xa = X - X.mean(axis=1, keepdims=True)
#             Ya = ET - ET.mean()
#             Syy = Ya @ Ya / (n - 1)
#             if Syy + R > 0.0:
#                 Sxy = Xa @ Ya / (n - 1)                           # (2,)
#                 K = Sxy / (Syy + R)                               # Eq. 11
#                 Xu = X + np.outer(K, y_i - ET)                    # Eq. 8
#                 Sa = np.clip(Xu[0], 0.0, Smax)
#                 Ga = np.maximum(Xu[1], 0.0)
#                 out["bound_adjust"][t] = (Sa + Ga).mean() - (Xu[0] + Xu[1]).mean()
#                 out["innovation"][t] = y - ET.mean()
#                 out["assimilated"][t] = True

#         out["increment"][t] = (Sa + Ga).mean() - (Sf + Gf).mean()
#         out["S_a"][t], out["G_a"][t] = Sa.mean(), Ga.mean()
#         S, G = Sa, Ga

#     return out


# # ============================================================
# # Normalized RMSE ratio (Eqs. 14-18)
# # ============================================================
# def nrr(ens: np.ndarray, obs: np.ndarray) -> float:
#     """
#     Normalized RMSE ratio, Moradkhani et al. (2005) Eqs. 14-18.
#     ens (T, n) forecast ensemble of the observed variable; obs (T,).

#     R1 is the time-averaged RMSE of the ensemble mean and R2 the mean RMSE of
#     the members (both root of the time-mean squared error), consistent with
#     E[Ra] = sqrt((n+1)/2n), which is derived from mean squared errors.
#     NRR > 1 too little spread, NRR < 1 too much spread.
#     """
#     m = np.isfinite(obs) & np.all(np.isfinite(ens), axis=1)
#     ens, obs = ens[m], obs[m]
#     T, n = ens.shape
#     if T < 2 or n < 2:
#         return np.nan
#     R1 = np.sqrt(np.mean((ens.mean(axis=1) - obs) ** 2))              # Eq. 15
#     R2 = np.mean(np.sqrt(np.mean((ens - obs[:, None]) ** 2, axis=0)))  # Eq. 16
#     Ra = R1 / R2                                                       # Eq. 14
#     return float(Ra / np.sqrt((n + 1) / (2.0 * n)))                    # Eqs. 17, 18


# # ============================================================
# # Hyper-parameter tuning for one basin (Sections 2.2-2.3)
# # ============================================================
# def tune_basin(P: np.ndarray, PET: np.ndarray, y_obs: np.ndarray, p: ModelParams,
#                S0: float, G0: float, base: EnKFConfig, combos: list[tuple],
#                mask: np.ndarray) -> list[tuple]:
#     """
#     NRR of the forecast ET ensemble over the months in mask for each
#     (gamma, rho, nens) in combos. Returns [(gamma, rho, nens, NRR), ...].
#     """
#     out = []
#     for gamma, rho, nens in combos:
#         cfg = EnKFConfig(nens=int(nens), gamma=float(gamma), rho=float(rho),
#                          proc_std_frac=base.proc_std_frac, init_std_frac=base.init_std_frac,
#                          qb_min=base.qb_min, seed=base.seed)
#         a = run_enkf(P, PET, y_obs, p, S0, G0, cfg, assimilate=True)
#         out.append((gamma, rho, nens, nrr(a["ET_f_ens"][mask], y_obs[mask])))
#     return out










# """
# enkf.py — State-only Ensemble Kalman Filter (EnKF / EnSRF) for a two-store
# hydrological model.

# Design decisions
# ----------------
# * **State vector**: X = [S, G]  (soil store, groundwater store).
#   Model parameters are calibrated externally and held fixed.
# * **Update scheme**: deterministic square-root EnKF (EnSRF, Whitaker &
#   Hamill 2002).  No perturbed observations are required, so the update is
#   free of sampling noise from the observation perturbations that afflict
#   the classic stochastic EnKF (Burgers et al. 1998).
# * **Sequential scalar updates**: when both ET and Q observations are
#   available at the same time step they are assimilated one at a time
#   (ET first, then Q).  Sequential scalar updates preserve the
#   deterministic square-root property while avoiding the matrix inversions
#   that a joint update would require.
# * **Multiplicative inflation**: applied to ensemble *anomalies* after
#   every analysis step to counteract variance underestimation caused by
#   finite ensemble size and model error.
# * **Relative observation error**: final R is
#       R_std_eff = max(R_abs_std, R_frac * |y_obs|)
#   allowing the error floor to scale with the magnitude of the observation.
# """

# from __future__ import annotations

# from dataclasses import dataclass, field
# from typing import NamedTuple

# import numpy as np

# from .model import ModelParams, two_store_model_step


# # ============================================================
# # CONFIG
# # ============================================================

# @dataclass
# class EnKFConfig:
#     """
#     State-only EnKF / EnSRF configuration.

#     Attributes
#     ----------
#     nens : int
#         Ensemble size.  Larger ensembles reduce sampling error but cost
#         more compute.  Typical range: 50–500.
#     inflation : float
#         Multiplicative covariance inflation factor (≥ 1.0).
#         ``inflation = 1.0`` means no inflation.  Values around 1.01–1.10
#         are common for hydrological applications.
#     R_ET_std, R_Q_std : float
#         Absolute observation-error standard deviations for ET and Q.
#     R_ET_frac, R_Q_frac : float
#         Fractional (relative) observation-error coefficients.  The
#         effective std is ``max(R_abs_std, R_frac * |y_obs|)``.
#     proc_S_std, proc_G_std : float
#         Standard deviation of additive Gaussian process noise injected
#         into S and G before each forecast step.  Keeps the ensemble from
#         collapsing in the state dimensions.
#     P_std_frac, PET_std_frac : float
#         Multiplicative forcing-perturbation fractions.  Each ensemble
#         member receives an independently perturbed precipitation and PET.
#     """

#     nens: int = 300

#     # Multiplicative inflation applied to anomalies after each analysis.
#     inflation: float = 1.0

#     # Absolute observation-error standard deviations.
#     R_ET_std: float = 20.0
#     R_Q_std: float = 100.0

#     # Relative (fractional) observation-error coefficients.
#     R_ET_frac: float = 0.0
#     R_Q_frac: float = 0.0

#     # Process (state) perturbation.
#     proc_S_std: float = 0.3
#     proc_G_std: float = 0.7

#     # Forcing perturbation (multiplicative, applied per member).
#     P_std_frac: float = 0.10
#     PET_std_frac: float = 0.03


# # ============================================================
# # DIAGNOSTIC OUTPUT
# # ============================================================

# class EnKFDiagnostics(NamedTuple):
#     """Per-time-step filter diagnostics.

#     Attributes
#     ----------
#     innov_ET : float or None
#         Innovation (y_obs − H*x_f mean) for ET; None if no observation.
#     innov_Q : float or None
#         Innovation for Q; None if no observation.
#     spread_S : float
#         Prior ensemble standard deviation of S.
#     spread_G : float
#         Prior ensemble standard deviation of G.
#     spread_Q : float
#         Prior ensemble standard deviation of predicted Q.
#     """

#     innov_ET: float | None
#     innov_Q: float | None
#     spread_S: float
#     spread_G: float
#     spread_Q: float


# # ============================================================
# # HELPERS
# # ============================================================

# def _validate_state_ensemble(X: np.ndarray) -> tuple[int, int]:
#     """Validate shape and finiteness of a (2, nens) state ensemble.

#     Returns
#     -------
#     nstate, nens : int
#     """
#     X = np.asarray(X, dtype=float)
#     if X.ndim != 2:
#         raise ValueError(f"Expected X shape (2, nens), got {X.shape}")
#     nstate, nens = X.shape
#     if nstate != 2:
#         raise ValueError("Expected X shape (2, nens) where states are [S, G].")
#     if nens < 2:
#         raise ValueError("EnKF requires at least two ensemble members.")
#     if not np.all(np.isfinite(X)):
#         raise ValueError("State ensemble contains non-finite values.")
#     return nstate, nens


# def _clip_state_ensemble(
#     X: np.ndarray,
#     Smax: float,
#     Gmax: float,
# ) -> np.ndarray:
#     """Clip all ensemble members to physically valid bounds [0, Smax] × [0, Gmax]."""
#     X = np.asarray(X, dtype=float).copy()
#     X[0, :] = np.clip(X[0, :], 0.0, float(Smax))
#     X[1, :] = np.clip(X[1, :], 0.0, float(Gmax))
#     return X


# def _effective_R_std(R_abs_std: float, R_frac: float, y_obs: float) -> float:
#     """Compute the effective observation-error standard deviation.

#     Uses the larger of the absolute and relative floors:
#         R_eff = max(R_abs_std, R_frac * |y_obs|)

#     This prevents the Kalman gain from becoming unreasonably large for
#     very small observations while still allowing error to scale with
#     observation magnitude when appropriate.
#     """
#     return max(float(R_abs_std), float(R_frac) * abs(float(y_obs)))


# def _apply_multiplicative_inflation(
#     X: np.ndarray,
#     inflation: float,
# ) -> np.ndarray:
#     """Inflate ensemble anomalies by a multiplicative factor.

#     Multiplicative inflation scales the deviation of each member from the
#     ensemble mean, leaving the mean unchanged:

#         X_i ← x̄ + λ (X_i − x̄)

#     where λ ≥ 1 is the inflation factor.  This counteracts variance
#     underestimation caused by finite ensemble size and unrepresented
#     model errors (Anderson & Anderson 1999).

#     Parameters
#     ----------
#     X : ndarray, shape (2, nens)
#         Ensemble matrix (modified in-place on a copy).
#     inflation : float
#         Multiplicative factor λ.  Must be ≥ 1.0; values below 1.0 are
#         silently clamped to 1.0 (deflation is never intentional here).

#     Returns
#     -------
#     ndarray, shape (2, nens)
#     """
#     lam = max(float(inflation), 1.0)
#     if lam == 1.0:
#         return X.copy()
#     X = np.asarray(X, dtype=float).copy()
#     x_mean = np.mean(X, axis=1, keepdims=True)
#     X = x_mean + lam * (X - x_mean)
#     return X


# # ============================================================
# # FORECAST — single member
# # ============================================================

# def propagate_one_member(
#     S_curr: float,
#     G_curr: float,
#     P_t: float,
#     PET_t: float,
#     params: ModelParams,
#     Smax: float,
#     Gmax: float,
#     rng: np.random.Generator,
#     proc_S_std: float = 0.0,
#     proc_G_std: float = 0.0,
#     P_std_frac: float = 0.0,
#     PET_std_frac: float = 0.0,
#     ET_override: float | None = None,
# ) -> tuple[float, float, float, float]:
#     """Propagate a single ensemble member one time step forward.

#     Process noise is added to the *states before the model step* so that
#     the perturbed states (not the post-step outputs) are clipped first.
#     This ensures Q and ET are consistent with the clipped, perturbed
#     initial states rather than being computed from unclipped states.

#     Parameters
#     ----------
#     S_curr, G_curr : float
#         Current soil and groundwater stores.
#     P_t, PET_t : float
#         Precipitation and potential evapotranspiration at time t.
#     params : ModelParams
#         Calibrated model parameters (held fixed).
#     Smax, Gmax : float
#         Physical upper bounds for S and G.
#     rng : np.random.Generator
#         Per-member random number generator (pass a seeded sub-generator
#         from the ensemble-level RNG for reproducibility).
#     proc_S_std, proc_G_std : float
#         Standard deviations of additive process noise for S and G.
#     P_std_frac, PET_std_frac : float
#         Multiplicative forcing-perturbation fractions.
#     ET_override : float or None
#         If provided, overrides the ET observation used inside the model
#         step (used only by special model variants).

#     Returns
#     -------
#     S_next, G_next, ET_t, Q_t : float
#         Post-step states and fluxes, all non-negative.
#     """
#     S_curr = float(S_curr)
#     G_curr = float(G_curr)
#     P_t = max(float(P_t), 0.0)
#     PET_t = max(float(PET_t), 0.0)

#     # --- Process noise (applied *before* clipping and model step) ---
#     if proc_S_std > 0.0:
#         S_curr += rng.normal(0.0, proc_S_std)
#     if proc_G_std > 0.0:
#         G_curr += rng.normal(0.0, proc_G_std)

#     # Clip perturbed states to physical bounds *before* the model step
#     # so that Q / ET are consistent with valid initial conditions.
#     S_curr = float(np.clip(S_curr, 0.0, Smax))
#     G_curr = float(np.clip(G_curr, 0.0, Gmax))

#     # --- Forcing perturbation ---
#     if P_std_frac > 0.0:
#         P_i = P_t * (1.0 + rng.normal(0.0, P_std_frac))
#     else:
#         P_i = P_t
#     if PET_std_frac > 0.0:
#         PET_i = PET_t * (1.0 + rng.normal(0.0, PET_std_frac))
#     else:
#         PET_i = PET_t

#     P_i = max(float(P_i), 0.0)
#     PET_i = max(float(PET_i), 0.0)

#     # --- Model step ---
#     S_next, G_next, ET_t, Q_t, *_ = two_store_model_step(
#         S_curr,
#         G_curr,
#         P_i,
#         PET_i,
#         params,
#         ET_override=ET_override,
#     )

#     S_next = float(np.clip(S_next, 0.0, Smax))
#     G_next = float(np.clip(G_next, 0.0, Gmax))
#     ET_t = max(float(ET_t), 0.0)
#     Q_t = max(float(Q_t), 0.0)

#     return S_next, G_next, ET_t, Q_t


# # ============================================================
# # FORECAST — full ensemble
# # ============================================================

# def enkf_forecast_step_states(
#     X: np.ndarray,
#     P_t: float,
#     PET_t: float,
#     params_cal: ModelParams,
#     Smax: float,
#     Gmax: float,
#     rng: np.random.Generator,
#     proc_S_std: float = 0.0,
#     proc_G_std: float = 0.0,
#     P_std_frac: float = 0.0,
#     PET_std_frac: float = 0.0,
#     ET_override: float | None = None,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """Propagate the full state ensemble one time step forward.

#     Each member is propagated independently through
#     :func:`propagate_one_member` with its own sub-stream from `rng`.
#     Using ``rng.spawn(nens)`` gives each member a statistically
#     independent stream without manual seed bookkeeping.

#     Parameters
#     ----------
#     X : ndarray, shape (2, nens)
#         Current posterior state ensemble.
#     P_t, PET_t : float
#         Precipitation and PET forcing at time t.
#     params_cal : ModelParams
#         Fixed calibrated parameters.
#     Smax, Gmax : float
#         Physical bounds.
#     rng : np.random.Generator
#         Ensemble-level RNG; spawns one child per member.
#     proc_S_std, proc_G_std, P_std_frac, PET_std_frac : float
#         Perturbation parameters forwarded to :func:`propagate_one_member`.
#     ET_override : float or None
#         Forwarded to the model step if set.

#     Returns
#     -------
#     X_f : ndarray, shape (2, nens)
#         Prior (forecast) state ensemble.
#     ET_ens : ndarray, shape (nens,)
#         Predicted ET for each member.
#     Q_ens : ndarray, shape (nens,)
#         Predicted Q for each member.
#     """
#     _, nens = _validate_state_ensemble(X)

#     X_f = np.zeros_like(X, dtype=float)
#     ET_ens = np.zeros(nens, dtype=float)
#     Q_ens = np.zeros(nens, dtype=float)

#     # Spawn independent sub-generators so each member's noise is
#     # statistically independent and the sequence is reproducible.
#     member_rngs = rng.spawn(nens)

#     for i in range(nens):
#         S_next, G_next, ET_i, Q_i = propagate_one_member(
#             S_curr=X[0, i],
#             G_curr=X[1, i],
#             P_t=P_t,
#             PET_t=PET_t,
#             params=params_cal,
#             Smax=Smax,
#             Gmax=Gmax,
#             rng=member_rngs[i],
#             proc_S_std=proc_S_std,
#             proc_G_std=proc_G_std,
#             P_std_frac=P_std_frac,
#             PET_std_frac=PET_std_frac,
#             ET_override=ET_override,
#         )
#         X_f[0, i] = S_next
#         X_f[1, i] = G_next
#         ET_ens[i] = ET_i
#         Q_ens[i] = Q_i

#     return X_f, ET_ens, Q_ens


# # ============================================================
# # ANALYSIS — deterministic scalar EnSRF update
# # ============================================================

# def enkf_update_deterministic_scalar(
#     X_f: np.ndarray,
#     y_obs: float,
#     HX: np.ndarray,
#     R_std: float,
#     Smax: float,
#     Gmax: float,
# ) -> np.ndarray:
#     """Deterministic scalar EnSRF analysis update (Whitaker & Hamill 2002).

#     Updates only states X = [S, G]; parameters are not touched.

#     The deterministic square-root update avoids the perturbed-observation
#     sampling noise present in the classic stochastic EnKF by analytically
#     computing the posterior anomaly reduction factor β:

#         β = 1 / (1 + √(R / (P_f^HH + R)))

#     where P_f^HH = Var(HX) is the observation-space prior variance.  This
#     means every ensemble member receives the *same* analysis increment for
#     the anomaly component, whereas their mean shifts by the usual Kalman
#     gain times the scalar innovation.

#     Parameters
#     ----------
#     X_f : ndarray, shape (2, nens)
#         Prior state ensemble (not modified in place).
#     y_obs : float
#         Scalar observation.  If non-finite the ensemble is returned
#         unchanged (missing-data handling).
#     HX : ndarray, shape (nens,)
#         Observation-space equivalents H(X_f^i) for each member.
#     R_std : float
#         Effective observation-error standard deviation (already accounts
#         for any relative scaling).
#     Smax, Gmax : float
#         Physical upper bounds used for post-analysis clipping.

#     Returns
#     -------
#     X_a : ndarray, shape (2, nens)
#         Posterior (analysis) state ensemble, clipped to valid bounds.

#     Notes
#     -----
#     The update degenerates gracefully when the prior variance in
#     observation space is negligible (ensemble collapsed):
#     if ``P_f^HH + R ≤ 1e-12`` the prior is returned unchanged.
#     """
#     X_f = np.asarray(X_f, dtype=float).copy()
#     HX = np.asarray(HX, dtype=float).reshape(-1)

#     _, nens = _validate_state_ensemble(X_f)

#     if HX.size != nens:
#         raise ValueError(
#             f"HX size ({HX.size}) must match ensemble size ({nens})."
#         )

#     # Missing observation — return prior unchanged.
#     if not np.isfinite(y_obs):
#         return _clip_state_ensemble(X_f, Smax, Gmax)

#     R_var = float(R_std) ** 2

#     # Ensemble means and anomalies.
#     x_mean = np.mean(X_f, axis=1)          # shape (2,)
#     hx_mean = np.mean(HX)                  # scalar

#     X_anom = X_f - x_mean[:, None]         # shape (2, nens)
#     HX_anom = HX - hx_mean                 # shape (nens,)

#     # Observation-space prior variance and total innovation variance.
#     var_hx = np.dot(HX_anom, HX_anom) / (nens - 1)   # P_f^HH
#     s = var_hx + R_var                                 # innovation variance

#     # Degenerate case: ensemble has collapsed in observation space.
#     if s <= 1e-12 or not np.isfinite(s):
#         return _clip_state_ensemble(X_f, Smax, Gmax)

#     # Cross-covariance Cov(X, HX) — shape (2,).
#     cov_x_hx = (X_anom @ HX_anom) / (nens - 1)

#     # Kalman gain — shape (2,).
#     K = cov_x_hx / s

#     # Mean analysis update.
#     innovation = float(y_obs) - hx_mean
#     x_mean_a = x_mean + K * innovation

#     # Deterministic anomaly update (square-root reduction factor β).
#     # β ∈ (0, 1] shrinks the anomaly to account for reduced uncertainty.
#     beta = 1.0 / (1.0 + np.sqrt(max(R_var / s, 0.0)))
#     X_anom_a = X_anom - beta * np.outer(K, HX_anom)

#     X_a = x_mean_a[:, None] + X_anom_a
#     return _clip_state_ensemble(X_a, Smax, Gmax)


# # ============================================================
# # FULL ANALYSIS STEP (forecast + sequential updates + inflation)
# # ============================================================

# def enkf_analysis_step(
#     X: np.ndarray,
#     P_t: float,
#     PET_t: float,
#     params_cal: ModelParams,
#     Smax: float,
#     Gmax: float,
#     rng: np.random.Generator,
#     cfg: EnKFConfig,
#     y_ET: float | None = None,
#     y_Q: float | None = None,
#     ET_override: float | None = None,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray, EnKFDiagnostics]:
#     """Run one complete EnKF cycle: forecast → [update ET] → [update Q] → inflate.

#     Observations are assimilated sequentially (ET first, then Q).
#     Sequential scalar updates maintain the deterministic square-root
#     property with no matrix inversions.

#     Inflation is applied *after* all scalar updates so it acts on the
#     final posterior spread, not an intermediate one.

#     Parameters
#     ----------
#     X : ndarray, shape (2, nens)
#         Posterior ensemble from the previous time step.
#     P_t, PET_t : float
#         Precipitation and PET forcing for this time step.
#     params_cal : ModelParams
#         Fixed calibrated model parameters.
#     Smax, Gmax : float
#         Physical storage bounds.
#     rng : np.random.Generator
#         Ensemble-level RNG (mutated in place — caller retains reference).
#     cfg : EnKFConfig
#         Filter configuration.
#     y_ET : float or None
#         ET observation.  ``None`` or ``np.nan`` → skipped.
#     y_Q : float or None
#         Streamflow observation.  ``None`` or ``np.nan`` → skipped.
#     ET_override : float or None
#         Passed through to the model step (see :func:`propagate_one_member`).

#     Returns
#     -------
#     X_a : ndarray, shape (2, nens)
#         Posterior state ensemble.
#     ET_ens : ndarray, shape (nens,)
#         Prior predicted ET for each member.
#     Q_ens : ndarray, shape (nens,)
#         Prior predicted Q for each member.
#     diag : EnKFDiagnostics
#         Diagnostic statistics for this step.
#     """
#     _validate_state_ensemble(X)

#     # ---- Forecast ------------------------------------------------
#     X_f, ET_ens, Q_ens = enkf_forecast_step_states(
#         X=X,
#         P_t=P_t,
#         PET_t=PET_t,
#         params_cal=params_cal,
#         Smax=Smax,
#         Gmax=Gmax,
#         rng=rng,
#         proc_S_std=cfg.proc_S_std,
#         proc_G_std=cfg.proc_G_std,
#         P_std_frac=cfg.P_std_frac,
#         PET_std_frac=cfg.PET_std_frac,
#         ET_override=ET_override,
#     )

#     # ---- Diagnostics (prior) -------------------------------------
#     spread_S = float(np.std(X_f[0, :], ddof=1))
#     spread_G = float(np.std(X_f[1, :], ddof=1))
#     spread_Q = float(np.std(Q_ens, ddof=1))

#     innov_ET: float | None = None
#     innov_Q: float | None = None

#     X_a = X_f.copy()

#     # ---- Sequential scalar updates --------------------------------

#     # Update with ET observation first (if available).
#     et_obs = float(y_ET) if y_ET is not None else float("nan")
#     if np.isfinite(et_obs):
#         R_std_et = _effective_R_std(cfg.R_ET_std, cfg.R_ET_frac, et_obs)
#         innov_ET = et_obs - float(np.mean(ET_ens))
#         X_a = enkf_update_deterministic_scalar(
#             X_f=X_a,
#             y_obs=et_obs,
#             HX=ET_ens,
#             R_std=R_std_et,
#             Smax=Smax,
#             Gmax=Gmax,
#         )

#     # Update with Q observation second (if available).
#     q_obs = float(y_Q) if y_Q is not None else float("nan")
#     if np.isfinite(q_obs):
#         R_std_q = _effective_R_std(cfg.R_Q_std, cfg.R_Q_frac, q_obs)
#         innov_Q = q_obs - float(np.mean(Q_ens))
#         X_a = enkf_update_deterministic_scalar(
#             X_f=X_a,
#             y_obs=q_obs,
#             HX=Q_ens,
#             R_std=R_std_q,
#             Smax=Smax,
#             Gmax=Gmax,
#         )

#     # ---- Multiplicative inflation (post-analysis) -----------------
#     X_a = _apply_multiplicative_inflation(X_a, cfg.inflation)
#     X_a = _clip_state_ensemble(X_a, Smax, Gmax)

#     diag = EnKFDiagnostics(
#         innov_ET=innov_ET,
#         innov_Q=innov_Q,
#         spread_S=spread_S,
#         spread_G=spread_G,
#         spread_Q=spread_Q,
#     )

#     return X_a, ET_ens, Q_ens, diag



