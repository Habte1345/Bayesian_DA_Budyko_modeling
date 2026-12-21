"""
horton_index.py

Monthly Horton Index (HI) framework of Abeshu & Li (2021, WRR,
doi:10.1029/2020WR029343) and per-basin calibration of lambda.

Definitions (Abeshu & Li, 2021)
    W - dS = E + Qb                         (Eq. 5)
    HI     = E  / (W - dS)                  (Eq. 3)
    EAI    = Ep / (W - dS)
    HI     = 1 / (2(2l - l^2)) * { (1 + EAI)
             - [1 + (2 - 8l + 4l^2) EAI + EAI^2]^0.5 }      (Eq. 13)
    lambda = E0 / E in [0, 1]

Numerics
    Eq. 13 is evaluated in the algebraically identical conjugate form
        HI = 2 EAI / { (1 + EAI) + sqrt[(1 + EAI)^2 - 4 c EAI] },  c = l (2 - l)
    which avoids cancellation for small lambda and gives the lambda = 0 limit
    HI = EAI / (1 + EAI) without division by zero. For lambda in [0, 1],
    c in [0, 1] and the discriminant >= (1 - EAI)^2 >= 0.

Calibration
    lambda per basin maximizing KGE between observed and Eq. 13 HI on the
    calibration period, by SCE-UA (spotpy.algorithms.sceua); a dense grid over
    [0, 1] is reported alongside as a check of the global optimum.

Baseflow
    One-parameter Lyne-Hollick recursive digital filter (Nathan & McMahon, 1990),
    applied to daily streamflow with alpha = 0.925, three passes
    (forward, backward, forward) and 30-day reflection at both ends of each
    gap-free segment (Ladson et al., 2013).
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
import spotpy


# ---------------------------------------------------------------------------
# Horton Index, Eq. 13
# ---------------------------------------------------------------------------
def horton_index(eai, lam):
    """HI from EAI and lambda (Eq. 13, stable form). Broadcasts over inputs."""
    eai = np.asarray(eai, dtype=float)
    lam = np.asarray(lam, dtype=float)
    c = lam * (2.0 - lam)
    disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
    return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


def horton_index_eq13(eai, lam):
    """Eq. 13 exactly as printed (for verification only; undefined at lambda = 0)."""
    eai = np.asarray(eai, dtype=float)
    lam = np.asarray(lam, dtype=float)
    root = np.sqrt(1.0 + (2.0 - 8.0 * lam + 4.0 * lam ** 2) * eai + eai ** 2)
    return ((1.0 + eai) - root) / (2.0 * (2.0 * lam - lam ** 2))


def hi_bounds(eai):
    """Theoretical bounds: lambda = 0 (lower) and lambda = 1 (upper, min(1, EAI))."""
    eai = np.asarray(eai, dtype=float)
    return eai / (1.0 + eai), np.minimum(1.0, eai)


# ---------------------------------------------------------------------------
# Lyne-Hollick baseflow filter
# ---------------------------------------------------------------------------
def _lh_pass(x: np.ndarray, alpha: float) -> np.ndarray:
    """One forward pass. Returns baseflow; quickflow constrained to [0, x]."""
    n = x.size
    b = np.empty(n)
    f_prev = 0.0
    b[0] = x[0]
    for k in range(1, n):
        f = alpha * f_prev + 0.5 * (1.0 + alpha) * (x[k] - x[k - 1])
        f = min(max(f, 0.0), x[k])
        b[k] = x[k] - f
        f_prev = f
    return b


def lyne_hollick(q: np.ndarray, alpha: float = 0.925, passes: int = 3,
                 reflect: int = 30) -> np.ndarray:
    """Baseflow for a gap-free daily series (forward/backward alternating passes)."""
    q = np.asarray(q, dtype=float)
    n = q.size
    r = min(reflect, n - 1)
    x = np.concatenate([q[r:0:-1], q, q[-2:-r - 2:-1]]) if r > 0 else q.copy()
    for p in range(passes):
        x = _lh_pass(x, alpha) if p % 2 == 0 else _lh_pass(x[::-1], alpha)[::-1]
    return x[r:r + n]


def baseflow_daily(q_daily: pd.DataFrame, alpha: float = 0.925, passes: int = 3,
                   reflect: int = 30, min_segment: int = 31) -> pd.DataFrame:
    """
    Apply the filter column by column, separately on each gap-free segment.
    Segments shorter than `min_segment` days are left NaN.
    """
    out = pd.DataFrame(np.nan, index=q_daily.index, columns=q_daily.columns)
    for col in q_daily.columns:
        v = q_daily[col].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if not ok.any():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
        res = np.full(v.size, np.nan)
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s >= min_segment:
                res[s:e] = lyne_hollick(v[s:e], alpha, passes, reflect)
        out[col] = res
    return out


def monthly_sum_complete(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly sums; a month is NaN unless every day is present."""
    g = daily.resample("MS")
    return g.sum(min_count=1).where(g.count().eq(g.size(), axis=0))


# ---------------------------------------------------------------------------
# Calibration of lambda
# ---------------------------------------------------------------------------
def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """KGE (Gupta et al., 2009): r, alpha = sd_s / sd_o, beta = mean_s / mean_o."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    so, ss = obs.std(), sim.std()
    if obs.size < 3 or so == 0 or ss == 0 or obs.mean() == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)


def observed_hi(E: pd.DataFrame, Ep: pd.DataFrame, Qb: pd.DataFrame,
                min_wetting: float = 1.0):
    """
    Observed monthly HI and EAI with W - dS = E + Qb (Eq. 5).
    Months with E + Qb < `min_wetting` mm or any missing input are NaN.
    """
    wet = E + Qb
    valid = E.notna() & Ep.notna() & Qb.notna() & (wet >= min_wetting) & (E >= 0) & (Ep >= 0)
    hi = (E / wet).where(valid)
    eai = (Ep / wet).where(valid)
    return hi, eai


class _HILambdaSetup:
    """spotpy setup: one parameter (lambda), objective = -KGE (SCE-UA minimizes)."""

    def __init__(self, hi_obs: np.ndarray, eai: np.ndarray):
        self.hi_obs = hi_obs
        self.eai = eai
        self.params = [spotpy.parameter.Uniform("lam", 0.0, 1.0)]

    def parameters(self):
        return spotpy.parameter.generate(self.params)

    def simulation(self, x):
        return horton_index(self.eai, x[0]).tolist()

    def evaluation(self):
        return self.hi_obs.tolist()

    def objectivefunction(self, simulation, evaluation, params=None):
        k = kge(np.asarray(evaluation), np.asarray(simulation))
        return -k if np.isfinite(k) else 1e6


def calibrate_lambda_basin(hi_obs: np.ndarray, eai: np.ndarray, min_months: int = 24,
                           repetitions: int = 2000, ngs: int = 5, kstop: int = 10,
                           peps: float = 1e-6, pcento: float = 1e-6,
                           seed: int = 42) -> dict:
    """
    lambda in [0, 1] maximizing KGE(HI_obs, HI_Eq13), by SCE-UA
    (Duan et al., 1992) as implemented in spotpy (Houska et al., 2015).
    A dense grid (step 0.001) is evaluated as an independent check of the optimum.
    """
    m = np.isfinite(hi_obs) & np.isfinite(eai)
    hi_obs, eai = np.asarray(hi_obs, float)[m], np.asarray(eai, float)[m]
    if hi_obs.size < min_months:
        return {"lambda": np.nan, "KGE": np.nan, "n": int(hi_obs.size)}

    sampler = spotpy.algorithms.sceua(_HILambdaSetup(hi_obs, eai), dbname="hi_lambda",
                                      dbformat="ram", save_sim=False, random_state=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        sampler.sample(repetitions, ngs=ngs, kstop=kstop, peps=peps, pcento=pcento)
        res = sampler.getdata()
        i, _ = spotpy.analyser.get_minlikeindex(res)
    lam = float(res["parlam"][i])
    k = float(kge(hi_obs, horton_index(eai, lam)))

    grid = np.linspace(0.0, 1.0, 1001)
    scores = np.array([kge(hi_obs, horton_index(eai, l)) for l in grid])
    j = int(np.nanargmax(scores))

    return {"lambda": lam, "KGE": k, "n": int(hi_obs.size), "n_evals": int(len(res)),
            "lambda_grid": float(grid[j]), "KGE_grid": float(scores[j]),
            "at_bound": bool(lam <= 1e-3 or lam >= 1 - 1e-3)}


def calibrate_lambda_all(hi_obs: pd.DataFrame, eai: pd.DataFrame,
                         cal: tuple[str, str], val: tuple[str, str] | None = None,
                         **kw) -> pd.DataFrame:
    """Per-basin lambda on the calibration period; KGE also reported on validation."""
    rows = []
    for b in hi_obs.columns:
        h_c, e_c = hi_obs.loc[cal[0]:cal[1], b].to_numpy(), eai.loc[cal[0]:cal[1], b].to_numpy()
        res = calibrate_lambda_basin(h_c, e_c, **kw)

        lo, up = hi_bounds(e_c)
        fin = np.isfinite(h_c) & np.isfinite(e_c)
        out = fin & ((h_c < lo - 1e-9) | (h_c > up + 1e-9))
        row = {"gauge_id": b, "lambda": res["lambda"], "KGE_cal": res["KGE"], "n_cal": res["n"],
               "lambda_grid": res.get("lambda_grid", np.nan), "KGE_grid": res.get("KGE_grid", np.nan),
               "n_evals": res.get("n_evals", np.nan), "at_bound": res.get("at_bound", np.nan),
               "frac_outside_bounds_cal": float(out.sum() / max(fin.sum(), 1))}

        if val is not None:
            h_v, e_v = hi_obs.loc[val[0]:val[1], b].to_numpy(), eai.loc[val[0]:val[1], b].to_numpy()
            mv = np.isfinite(h_v) & np.isfinite(e_v)
            row["KGE_val"] = (kge(h_v[mv], horton_index(e_v[mv], res["lambda"]))
                              if np.isfinite(res["lambda"]) and mv.sum() >= 12 else np.nan)
            row["n_val"] = int(mv.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("gauge_id")