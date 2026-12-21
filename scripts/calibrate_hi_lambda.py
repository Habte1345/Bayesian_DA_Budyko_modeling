
"""
calibrate_hi_lambda.py

Per-basin calibration of lambda in the monthly Horton Index (HI) equation of
Abeshu & Li (2021, WRR, doi:10.1029/2020WR029343) for the CAMELS basins, 2000-2014.

Equations (Abeshu & Li, 2021)
    W - dS = E + Qb                                               (Eq. 5)
    HI  = E  / (W - dS),   EAI = Ep / (W - dS)                     (Eq. 3)
    HI  = 1 / (2(2l - l^2)) * { (1 + EAI)
          - [1 + (2 - 8l + 4l^2) EAI + EAI^2]^0.5 }                (Eq. 13)
    Evaluated in the identical conjugate form
        HI = 2 EAI / { (1 + EAI) + sqrt[(1 + EAI)^2 - 4 l(2 - l) EAI] }
    which is stable for small lambda and gives HI = EAI/(1 + EAI) at lambda = 0.

Inputs (mm/month)
    E    data/processed/ET_SACSMA.feather   CAMELS SAC-SMA ET (Newman et al., 2015)
    Ep   EP_SOURCE = "SACSMA": CAMELS SAC-SMA PET (same model run as E), read from
                               data/input_data/CAMELS_SACSMA_daymet/**/*_model_output.txt
         EP_SOURCE = "NLDAS" : data/processed/PotEvap.feather (NLDAS_FORA0125_M v2.0)
    Qb   one-parameter recursive digital filter (Lyne & Hollick, 1979; Nathan &
         McMahon, 1990; alpha 0.925, 3 passes, 30-day reflection, Ladson et al., 2013)
         on daily streamflow, summed to complete months.
         QB_SOURCE = "USGS"  : observed daily CAMELS USGS streamflow (data/usgs_streamflow_extractor.py),
                               as in Abeshu & Li (2021): baseflow from observed streamflow,
                               E from the CAMELS SAC-SMA simulation (used here)
         QB_SOURCE = "SACSMA": CAMELS SAC-SMA simulated streamflow MOD_RUN (mean over
                               calibration runs)

Calibration
    lambda in [0.1, 1] maximizing KGE (Gupta et al., 2009) between observed and
    Eq. 13 HI, by SCE-UA (Duan et al., 1992; spotpy, Houska et al., 2015).
    Calibration 2001-2009 (same period as the PHM calibration), validation 2010-2014.
    A 0.001 grid over [0.1, 1] is also evaluated; the final lambda is the one (SCE-UA or
    grid) with higher KGE.

Use
    lambda is fitted here once and held fixed in the PHM (Budyko scenario and the DA
    observation run); it is not calibrated with the PHM parameters.
    Basin-level mode: each basin uses its own lambda.
    Global mode: training basins use their own lambda; test basins use the median
    lambda of the training basins (no data of a test basin is used).

Seasonal lambda (FIT_SEASONAL = True)
    In addition to the single lambda, four lambda values per basin (DJF, MAM, JJA, SON) are
    fitted jointly by SCE-UA (same settings, 2001-2009): each month uses the lambda of its
    season, and the objective is the KGE over all calibration months, as for the single
    lambda (the single lambda is the special case of four equal values). Both are evaluated
    on 2010-2014 with the same KGE, so the two can be compared directly.

Outputs
    SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.csv            (single and seasonal lambda, KGE)
    SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.json           {gauge_id: lambda}
    SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>_seasonal.json  {gauge_id: {DJF, MAM, JJA, SON}}

Run
    python -u scripts/calibrate_hi_lambda.py
"""

from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import spotpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "data"))
import usgs_streamflow_extractor as ux  # noqa: E402  (daily USGS reader, paths, areas)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
SAC_ROOT = os.path.join(PROJECT_ROOT, "data", "input_data", "CAMELS_SACSMA_daymet")
OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_HI_params")

EP_SOURCE = "SACSMA"          # "SACSMA" (consistent with E) or "NLDAS"
QB_SOURCE = "USGS"            # "USGS" (observed streamflow, Abeshu & Li, 2021) or "SACSMA" (MOD_RUN)
T0, T1 = "2000-01-01", "2014-12-31"

CAL = ("2001-01-01", "2009-12-31")
VAL = ("2010-01-01", "2014-12-31")
MIN_WETTING_MM = 1.0          # months with E + Qb below this are excluded
MIN_MONTHS_CAL = 24
MIN_MONTHS_VAL = 12

LH_ALPHA, LH_PASSES, LH_REFLECT, LH_MIN_SEGMENT = 0.925, 3, 30, 31
SCE = dict(repetitions=5000, ngs=5, kstop=100, peps=1e-7, pcento=1e-7)
SEED = 42
LAM_BOUNDS = (0.1, 1.0)
FIT_SEASONAL = True
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
SEASON_OF_MONTH = np.array([0] + [next(i for i, ms in enumerate(SEASONS.values()) if m in ms)
                                  for m in range(1, 13)])   # index by calendar month 1..12
GRID = np.round(np.arange(LAM_BOUNDS[0], LAM_BOUNDS[1] + 5e-4, 0.001), 3)


# ---------------------------------------------------------------------------
# Horton Index
# ---------------------------------------------------------------------------
def horton_index(eai, lam):
    """Eq. 13 (conjugate form). Broadcasts over eai and lam."""
    eai = np.asarray(eai, dtype=float)
    lam = np.asarray(lam, dtype=float)
    c = lam * (2.0 - lam)
    disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
    return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


def hi_bounds(eai):
    """lambda = 0 (lower) and lambda = 1 (upper, min(1, EAI)) curves."""
    eai = np.asarray(eai, dtype=float)
    return eai / (1.0 + eai), np.minimum(1.0, eai)


# ---------------------------------------------------------------------------
# Lyne-Hollick baseflow filter
# ---------------------------------------------------------------------------
def _lh_pass(x: np.ndarray, alpha: float) -> np.ndarray:
    n = x.size
    b = np.empty(n)
    b[0] = x[0]
    f_prev = 0.0
    a2 = 0.5 * (1.0 + alpha)
    for k in range(1, n):
        f = alpha * f_prev + a2 * (x[k] - x[k - 1])
        f = 0.0 if f < 0.0 else (x[k] if f > x[k] else f)
        b[k] = x[k] - f
        f_prev = f
    return b


def lyne_hollick(q: np.ndarray) -> np.ndarray:
    n = q.size
    r = min(LH_REFLECT, n - 1)
    x = np.concatenate([q[r:0:-1], q, q[-2:-r - 2:-1]]) if r > 0 else q.copy()
    for p in range(LH_PASSES):
        x = _lh_pass(x, LH_ALPHA) if p % 2 == 0 else _lh_pass(x[::-1], LH_ALPHA)[::-1]
    return x[r:r + n]


def baseflow_daily(q_daily: pd.DataFrame) -> pd.DataFrame:
    """Filter each basin on each gap-free segment; short segments stay NaN."""
    out = np.full(q_daily.shape, np.nan)
    vals = q_daily.to_numpy(dtype=float)
    for j in range(vals.shape[1]):
        v = vals[:, j]
        ok = np.isfinite(v).astype(int)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok, [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s >= LH_MIN_SEGMENT:
                out[s:e, j] = lyne_hollick(v[s:e])
    return pd.DataFrame(out, index=q_daily.index, columns=q_daily.columns)


def monthly_sum_complete(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly sums; NaN unless every day of the month is present."""
    g = daily.resample("MS")
    return g.sum(min_count=1).where(g.count().eq(g.size(), axis=0))


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """KGE (Gupta et al., 2009)."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    so, ss, mo = obs.std(), sim.std(), obs.mean()
    if obs.size < 3 or so == 0 or ss == 0 or mo == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (sim.mean() / mo - 1) ** 2)


def kge_grid(obs: np.ndarray, sims: np.ndarray) -> np.ndarray:
    """KGE of obs against each row of sims (vectorized grid check)."""
    mo, so = obs.mean(), obs.std()
    ms, ss = sims.mean(axis=1), sims.std(axis=1)
    cov = ((sims - ms[:, None]) * (obs - mo)).mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (ss * so)
        return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2)


# ---------------------------------------------------------------------------
# SCE-UA calibration
# ---------------------------------------------------------------------------
class HILambdaSetup:
    """spotpy setup: parameter lambda ~ U(0.1, 1); objective 1 - KGE (SCE-UA minimizes)."""

    def __init__(self, hi_obs: np.ndarray, eai: np.ndarray):
        self.hi_obs, self.eai = hi_obs, eai
        self.params = [spotpy.parameter.Uniform("lam", *LAM_BOUNDS)]

    def parameters(self):
        return spotpy.parameter.generate(self.params)

    def simulation(self, x):
        return horton_index(self.eai, x[0]).tolist()

    def evaluation(self):
        return self.hi_obs.tolist()

    def objectivefunction(self, simulation, evaluation, params=None):
        k = kge(np.asarray(evaluation), np.asarray(simulation))
        return 1.0 - k if np.isfinite(k) else 1e6


class HILambdaSeasonalSetup:
    """spotpy setup: four lambda (DJF, MAM, JJA, SON) ~ U(0.1, 1); each month uses the lambda
    of its season; objective 1 - KGE over all months."""

    def __init__(self, hi_obs: np.ndarray, eai: np.ndarray, season: np.ndarray):
        self.hi_obs, self.eai, self.season = hi_obs, eai, season
        self.params = [spotpy.parameter.Uniform(f"lam_{s}", *LAM_BOUNDS) for s in SEASONS]

    def parameters(self):
        return spotpy.parameter.generate(self.params)

    def simulation(self, x):
        return horton_index(self.eai, np.asarray(x, dtype=float)[self.season]).tolist()

    def evaluation(self):
        return self.hi_obs.tolist()

    def objectivefunction(self, simulation, evaluation, params=None):
        k = kge(np.asarray(evaluation), np.asarray(simulation))
        return 1.0 - k if np.isfinite(k) else 1e6


def calibrate_basin_seasonal(hi_obs: np.ndarray, eai: np.ndarray, months: np.ndarray) -> dict:
    """Four seasonal lambda fitted jointly over all calibration months."""
    m = np.isfinite(hi_obs) & np.isfinite(eai)
    hi_obs, eai, season = hi_obs[m], eai[m], SEASON_OF_MONTH[months[m]]
    out = {f"lambda_{s}": np.nan for s in SEASONS}
    if hi_obs.size < MIN_MONTHS_CAL or len(np.unique(season)) < len(SEASONS):
        return {**out, "KGE_cal_seasonal": np.nan}
    sampler = spotpy.algorithms.sceua(HILambdaSeasonalSetup(hi_obs, eai, season), dbname="hi_lambda_s",
                                      dbformat="ram", save_sim=False, random_state=SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        sampler.sample(SCE["repetitions"], ngs=SCE["ngs"], kstop=SCE["kstop"],
                       peps=SCE["peps"], pcento=SCE["pcento"])
        res = sampler.getdata()
        i, _ = spotpy.analyser.get_minlikeindex(res)
    lam = np.array([float(res[f"parlam_{s}"][i]) for s in SEASONS])
    out.update({f"lambda_{s}": float(v) for s, v in zip(SEASONS, lam)})
    out["KGE_cal_seasonal"] = float(kge(hi_obs, horton_index(eai, lam[season])))
    out["n_at_bound_seasonal"] = int(((lam <= LAM_BOUNDS[0] + 1e-3) | (lam >= LAM_BOUNDS[1] - 1e-3)).sum())
    return out


def calibrate_basin(hi_obs: np.ndarray, eai: np.ndarray) -> dict:
    m = np.isfinite(hi_obs) & np.isfinite(eai)
    hi_obs, eai = hi_obs[m], eai[m]
    if hi_obs.size < MIN_MONTHS_CAL:
        return {"lambda": np.nan, "KGE_cal": np.nan, "n_cal": int(hi_obs.size)}

    sampler = spotpy.algorithms.sceua(HILambdaSetup(hi_obs, eai), dbname="hi_lambda",
                                      dbformat="ram", save_sim=False, random_state=SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        sampler.sample(SCE["repetitions"], ngs=SCE["ngs"], kstop=SCE["kstop"],
                       peps=SCE["peps"], pcento=SCE["pcento"])
        res = sampler.getdata()
        i, _ = spotpy.analyser.get_minlikeindex(res)
    lam = float(res["parlam"][i])

    g = kge_grid(hi_obs, horton_index(eai[None, :], GRID[:, None]))
    j = int(np.nanargmax(g))

    k_sce = float(kge(hi_obs, horton_index(eai, lam)))
    use_grid = np.isfinite(g[j]) and (not np.isfinite(k_sce) or g[j] > k_sce + 1e-9)
    lam_final = float(GRID[j]) if use_grid else lam

    return {"lambda": lam_final, "KGE_cal": float(g[j]) if use_grid else k_sce,
            "lambda_source": "grid" if use_grid else "sceua",
            "lambda_sce": lam, "KGE_sce": k_sce,
            "lambda_grid": float(GRID[j]), "KGE_grid": float(g[j]),
            "n_cal": int(hi_obs.size), "n_evals": int(sampler.status.rep),
            "at_bound": bool(lam_final <= LAM_BOUNDS[0] + 1e-3 or lam_final >= LAM_BOUNDS[1] - 1e-3)}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_monthly(name: str) -> pd.DataFrame:
    df = pd.read_feather(os.path.join(DATA_DIR, name))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df.columns = df.columns.astype(str).str.zfill(8)
    return df.astype(float)


def load_sacsma_daily(col: str) -> pd.DataFrame:
    """Daily SAC-SMA output column (mm/day), mean over calibration runs per basin."""
    days = pd.date_range(T0, T1, freq="D")
    runs = {}
    for f in sorted(glob.glob(os.path.join(SAC_ROOT, "**", "*_model_output.txt"), recursive=True)):
        b = os.path.basename(f)
        if "__MACOSX" in f or b.startswith("._") or not b[:8].isdigit() or os.path.getsize(f) == 0:
            continue
        d = pd.read_csv(f, sep=r"\s+", usecols=["YR", "MNTH", "DY", col])
        s = pd.Series(d[col].to_numpy(float),
                      index=pd.to_datetime(dict(year=d["YR"], month=d["MNTH"], day=d["DY"])))
        runs.setdefault(b[:8], []).append(s.where(s >= 0).reindex(days))
    if not runs:
        raise FileNotFoundError(f"No SAC-SMA model_output files under {SAC_ROOT}")
    out = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in runs.items()}, index=days)
    out.columns = out.columns.astype(str).str.zfill(8)
    return out


def load_sacsma_pet() -> pd.DataFrame:
    """Monthly SAC-SMA PET (mm/month), mean over calibration runs per basin."""
    out = monthly_sum_complete(load_sacsma_daily("PET"))
    out.index.name = "Date"
    print(f"SAC-SMA PET: {out.shape[1]} basins", flush=True)
    return out


def check_units(name: str, df: pd.DataFrame, lo: float, hi: float) -> None:
    annual = float((df.mean() * 12).median())
    print(f"{name:<3} annual median {annual:8.1f} mm/yr", flush=True)
    if not lo <= annual <= hi:
        raise ValueError(f"{name}: {annual:.1f} mm/yr outside [{lo}, {hi}]; mm/month expected.")


def monthly_baseflow(source: str = QB_SOURCE) -> pd.DataFrame:
    """Monthly baseflow (mm/month) from the digital filter on daily streamflow."""
    if source == "SACSMA":
        q_day = load_sacsma_daily("MOD_RUN")
        label = "SAC-SMA MOD_RUN"
    elif source == "USGS":
        attrs = ux.load_attributes()
        q_cfs = ux.read_daily_cfs(ux.CAMELS_Q_DIR)
        gid = q_cfs.columns.intersection(attrs.index)
        area = attrs.loc[gid, "area_gages2"].astype(float)
        q_day = q_cfs[gid] * ux.CFS_TO_M3S * 86400.0 / (area * 1e6) * 1000.0
        label = "USGS"
    else:
        raise ValueError(f"Unknown QB_SOURCE: {source!r}")

    t = time.time()
    qb_day = baseflow_daily(q_day)
    Q_m, Qb_m = monthly_sum_complete(q_day), monthly_sum_complete(qb_day)
    bfi = Qb_m.sum() / Q_m.sum()
    print(f"Baseflow ({label}): {q_day.shape[1]} basins, {time.time() - t:.0f} s | "
          f"BFI median {bfi.median():.3f}", flush=True)
    Qb_m.index.name = "Date"
    return Qb_m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Ep source: {EP_SOURCE} | Qb source: {QB_SOURCE}", flush=True)
    E_m = load_monthly("ET_SACSMA.feather")
    Ep_m = load_sacsma_pet() if EP_SOURCE == "SACSMA" else load_monthly("PotEvap.feather")
    check_units("E", E_m, 100.0, 2000.0)
    check_units("Ep", Ep_m, 300.0, 4000.0)
    Qb_m = monthly_baseflow()

    basins = sorted(set(E_m.columns) & set(Ep_m.columns) & set(Qb_m.columns))
    months = E_m.index.intersection(Ep_m.index).intersection(Qb_m.index)
    E_m, Ep_m, Qb_m = (x.loc[months, basins] for x in (E_m, Ep_m, Qb_m))
    print(f"Aligned: {len(basins)} basins x {len(months)} months "
          f"({months[0]:%Y-%m} to {months[-1]:%Y-%m})", flush=True)

    wet = E_m + Qb_m
    valid = E_m.notna() & Ep_m.notna() & Qb_m.notna() & (wet >= MIN_WETTING_MM) & (E_m >= 0) & (Ep_m >= 0)
    HI = (E_m / wet).where(valid)
    EAI = (Ep_m / wet).where(valid)

    h, e = HI.to_numpy(), EAI.to_numpy()
    lo, up = hi_bounds(e)
    fin = np.isfinite(h)
    print(f"Valid basin-months {int(fin.sum())} | HI median {np.nanmedian(h):.3f} | "
          f"EAI median {np.nanmedian(e):.3f} | outside bounds {((h < lo) | (h > up))[fin].mean():.3f}",
          flush=True)

    rows, t = [], time.time()
    for n, b in enumerate(basins, 1):
        hc = HI.loc[CAL[0]:CAL[1], b].to_numpy()
        ec = EAI.loc[CAL[0]:CAL[1], b].to_numpy()
        row = {"gauge_id": b, **calibrate_basin(hc, ec)}

        lo_c, up_c = hi_bounds(ec)
        fc = np.isfinite(hc) & np.isfinite(ec)
        row["frac_outside_bounds_cal"] = float(((hc < lo_c) | (hc > up_c))[fc].mean()) if fc.any() else np.nan

        hv = HI.loc[VAL[0]:VAL[1], b].to_numpy()
        ev = EAI.loc[VAL[0]:VAL[1], b].to_numpy()
        mv = np.isfinite(hv) & np.isfinite(ev)
        row["n_val"] = int(mv.sum())
        row["KGE_val"] = (kge(hv[mv], horton_index(ev[mv], row["lambda"]))
                          if np.isfinite(row["lambda"]) and mv.sum() >= MIN_MONTHS_VAL else np.nan)

        if FIT_SEASONAL:
            mc = HI.loc[CAL[0]:CAL[1]].index.month.to_numpy()
            row.update(calibrate_basin_seasonal(hc, ec, mc))
            lam_s = np.array([row[f"lambda_{s}"] for s in SEASONS])
            mvv = HI.loc[VAL[0]:VAL[1]].index.month.to_numpy()[mv]
            row["KGE_val_seasonal"] = (kge(hv[mv], horton_index(ev[mv], lam_s[SEASON_OF_MONTH[mvv]]))
                                       if np.all(np.isfinite(lam_s)) and mv.sum() >= MIN_MONTHS_VAL
                                       else np.nan)
        rows.append(row)

        if n % 50 == 0 or n == len(basins):
            print(f"  calibrated {n}/{len(basins)}  ({time.time() - t:.0f} s)", flush=True)

    res = pd.DataFrame(rows).set_index("gauge_id")
    ok = res["lambda"].notna()
    print(res.loc[ok, ["lambda", "KGE_cal", "KGE_val"]].describe().round(3).to_string())
    print(f"Calibrated {int(ok.sum())}/{len(res)} | "
          f"lambda from grid (better than SCE-UA) {int(res['lambda_source'].eq('grid').sum())} | "
          f"at bound {int(res['at_bound'].eq(True).sum())} | "
          f"median frac outside bounds {res['frac_outside_bounds_cal'].median():.3f}")
    print(f"KGE >= 0.5: cal {(res['KGE_cal'] >= 0.5).mean():.3f} | val {(res['KGE_val'] >= 0.5).mean():.3f}")
    if FIT_SEASONAL:
        okS = res[[f"lambda_{s}" for s in SEASONS]].notna().all(axis=1)
        print("\nSingle vs seasonal lambda (median KGE of HI; 2001-2009 calibration, 2010-2014 validation)")
        print(f"  single   : cal {res['KGE_cal'].median():.3f} | val {res['KGE_val'].median():.3f}")
        print(f"  seasonal : cal {res['KGE_cal_seasonal'].median():.3f} | val {res['KGE_val_seasonal'].median():.3f}")
        d = (res["KGE_val_seasonal"] - res["KGE_val"]).dropna()
        print(f"  seasonal better in 2010-2014: {100 * (d > 0).mean():.1f}% of basins | "
              f"median difference {d.median():+.3f}")
        print("  median seasonal lambda: " + ", ".join(
            f"{s} {res.loc[okS, f'lambda_{s}'].median():.3f}" for s in SEASONS)
              + f" | basins with a season at a bound {int((res.loc[okS, 'n_at_bound_seasonal'] > 0).sum())}")

    csv_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.csv")
    json_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.json")
    res.to_csv(csv_path)
    with open(json_path, "w") as f:
        json.dump({k: float(v) for k, v in res.loc[ok, "lambda"].items()}, f, indent=2)
    print(f"Saved {csv_path}\nSaved {json_path}")
    if FIT_SEASONAL:
        json_s = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}_seasonal.json")
        with open(json_s, "w") as f:
            json.dump({b: {s: float(res.loc[b, f"lambda_{s}"]) for s in SEASONS}
                       for b in res.index[okS]}, f, indent=2)
        print(f"Saved {json_s}")


if __name__ == "__main__":
    main()











# """
# calibrate_hi_lambda.py

# Per-basin calibration of lambda in the monthly Horton Index (HI) equation of
# Abeshu & Li (2021, WRR, doi:10.1029/2020WR029343) for the CAMELS basins, 2000-2014.

# Equations (Abeshu & Li, 2021)
#     W - dS = E + Qb                                               (Eq. 5)
#     HI  = E  / (W - dS),   EAI = Ep / (W - dS)                     (Eq. 3)
#     HI  = 1 / (2(2l - l^2)) * { (1 + EAI)
#           - [1 + (2 - 8l + 4l^2) EAI + EAI^2]^0.5 }                (Eq. 13)
#     Evaluated in the identical conjugate form
#         HI = 2 EAI / { (1 + EAI) + sqrt[(1 + EAI)^2 - 4 l(2 - l) EAI] }
#     which is stable for small lambda and gives HI = EAI/(1 + EAI) at lambda = 0.

# Inputs (mm/month)
#     E    data/processed/ET_SACSMA.feather   CAMELS SAC-SMA ET (Newman et al., 2015)
#     Ep   EP_SOURCE = "SACSMA": CAMELS SAC-SMA PET (same model run as E), read from
#                                data/input_data/CAMELS_SACSMA_daymet/**/*_model_output.txt
#          EP_SOURCE = "NLDAS" : data/processed/PotEvap.feather (NLDAS_FORA0125_M v2.0)
#     Qb   one-parameter recursive digital filter (Lyne & Hollick, 1979; Nathan &
#          McMahon, 1990; alpha 0.925, 3 passes, 30-day reflection, Ladson et al., 2013)
#          on daily streamflow, summed to complete months.
#          QB_SOURCE = "USGS"  : observed daily CAMELS USGS streamflow (data/usgs_streamflow_extractor.py),
#                                as in Abeshu & Li (2021): baseflow from observed streamflow,
#                                E from the CAMELS SAC-SMA simulation (used here)
#          QB_SOURCE = "SACSMA": CAMELS SAC-SMA simulated streamflow MOD_RUN (mean over
#                                calibration runs)

# Calibration
#     lambda in [0.1, 1] maximizing KGE (Gupta et al., 2009) between observed and
#     Eq. 13 HI, by SCE-UA (Duan et al., 1992; spotpy, Houska et al., 2015).
#     Calibration 2001-2009 (same period as the PHM calibration), validation 2010-2014.
#     A 0.001 grid over [0.1, 1] is also evaluated; the final lambda is the one (SCE-UA or
#     grid) with higher KGE.

# Use
#     lambda is fitted here once and held fixed in the PHM (Budyko scenario and the DA
#     observation run); it is not calibrated with the PHM parameters.
#     Basin-level mode: each basin uses its own lambda.
#     Global mode: training basins use their own lambda; test basins use the median
#     lambda of the training basins (no data of a test basin is used).

# Outputs
#     SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.csv
#     SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.json      {gauge_id: lambda}

# Run
#     python -u scripts/calibrate_hi_lambda.py
# """

# from __future__ import annotations

# import contextlib
# import glob
# import io
# import json
# import os
# import sys
# import time

# import numpy as np
# import pandas as pd
# import spotpy

# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "data"))
# import usgs_streamflow_extractor as ux  # noqa: E402  (daily USGS reader, paths, areas)

# # ---------------------------------------------------------------------------
# # Configuration
# # ---------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# SAC_ROOT = os.path.join(PROJECT_ROOT, "data", "input_data", "CAMELS_SACSMA_daymet")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_HI_params")

# EP_SOURCE = "SACSMA"          # "SACSMA" (consistent with E) or "NLDAS"
# QB_SOURCE = "USGS"            # "USGS" (observed streamflow, Abeshu & Li, 2021) or "SACSMA" (MOD_RUN)
# T0, T1 = "2000-01-01", "2014-12-31"

# CAL = ("2001-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# MIN_WETTING_MM = 1.0          # months with E + Qb below this are excluded
# MIN_MONTHS_CAL = 24
# MIN_MONTHS_VAL = 12

# LH_ALPHA, LH_PASSES, LH_REFLECT, LH_MIN_SEGMENT = 0.925, 3, 30, 31
# SCE = dict(repetitions=5000, ngs=5, kstop=100, peps=1e-7, pcento=1e-7)
# SEED = 42
# LAM_BOUNDS = (0.1, 1.0)
# GRID = np.round(np.arange(LAM_BOUNDS[0], LAM_BOUNDS[1] + 5e-4, 0.001), 3)


# # ---------------------------------------------------------------------------
# # Horton Index
# # ---------------------------------------------------------------------------
# def horton_index(eai, lam):
#     """Eq. 13 (conjugate form). Broadcasts over eai and lam."""
#     eai = np.asarray(eai, dtype=float)
#     lam = np.asarray(lam, dtype=float)
#     c = lam * (2.0 - lam)
#     disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
#     return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


# def hi_bounds(eai):
#     """lambda = 0 (lower) and lambda = 1 (upper, min(1, EAI)) curves."""
#     eai = np.asarray(eai, dtype=float)
#     return eai / (1.0 + eai), np.minimum(1.0, eai)


# # ---------------------------------------------------------------------------
# # Lyne-Hollick baseflow filter
# # ---------------------------------------------------------------------------
# def _lh_pass(x: np.ndarray, alpha: float) -> np.ndarray:
#     n = x.size
#     b = np.empty(n)
#     b[0] = x[0]
#     f_prev = 0.0
#     a2 = 0.5 * (1.0 + alpha)
#     for k in range(1, n):
#         f = alpha * f_prev + a2 * (x[k] - x[k - 1])
#         f = 0.0 if f < 0.0 else (x[k] if f > x[k] else f)
#         b[k] = x[k] - f
#         f_prev = f
#     return b


# def lyne_hollick(q: np.ndarray) -> np.ndarray:
#     n = q.size
#     r = min(LH_REFLECT, n - 1)
#     x = np.concatenate([q[r:0:-1], q, q[-2:-r - 2:-1]]) if r > 0 else q.copy()
#     for p in range(LH_PASSES):
#         x = _lh_pass(x, LH_ALPHA) if p % 2 == 0 else _lh_pass(x[::-1], LH_ALPHA)[::-1]
#     return x[r:r + n]


# def baseflow_daily(q_daily: pd.DataFrame) -> pd.DataFrame:
#     """Filter each basin on each gap-free segment; short segments stay NaN."""
#     out = np.full(q_daily.shape, np.nan)
#     vals = q_daily.to_numpy(dtype=float)
#     for j in range(vals.shape[1]):
#         v = vals[:, j]
#         ok = np.isfinite(v).astype(int)
#         edges = np.flatnonzero(np.diff(np.concatenate([[0], ok, [0]])))
#         for s, e in zip(edges[::2], edges[1::2]):
#             if e - s >= LH_MIN_SEGMENT:
#                 out[s:e, j] = lyne_hollick(v[s:e])
#     return pd.DataFrame(out, index=q_daily.index, columns=q_daily.columns)


# def monthly_sum_complete(daily: pd.DataFrame) -> pd.DataFrame:
#     """Monthly sums; NaN unless every day of the month is present."""
#     g = daily.resample("MS")
#     return g.sum(min_count=1).where(g.count().eq(g.size(), axis=0))


# # ---------------------------------------------------------------------------
# # Objective
# # ---------------------------------------------------------------------------
# def kge(obs: np.ndarray, sim: np.ndarray) -> float:
#     """KGE (Gupta et al., 2009)."""
#     obs = np.asarray(obs, dtype=float)
#     sim = np.asarray(sim, dtype=float)
#     so, ss, mo = obs.std(), sim.std(), obs.mean()
#     if obs.size < 3 or so == 0 or ss == 0 or mo == 0:
#         return np.nan
#     r = np.corrcoef(obs, sim)[0, 1]
#     return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (sim.mean() / mo - 1) ** 2)


# def kge_grid(obs: np.ndarray, sims: np.ndarray) -> np.ndarray:
#     """KGE of obs against each row of sims (vectorized grid check)."""
#     mo, so = obs.mean(), obs.std()
#     ms, ss = sims.mean(axis=1), sims.std(axis=1)
#     cov = ((sims - ms[:, None]) * (obs - mo)).mean(axis=1)
#     with np.errstate(invalid="ignore", divide="ignore"):
#         r = cov / (ss * so)
#         return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2)


# # ---------------------------------------------------------------------------
# # SCE-UA calibration
# # ---------------------------------------------------------------------------
# class HILambdaSetup:
#     """spotpy setup: parameter lambda ~ U(0.1, 1); objective 1 - KGE (SCE-UA minimizes)."""

#     def __init__(self, hi_obs: np.ndarray, eai: np.ndarray):
#         self.hi_obs, self.eai = hi_obs, eai
#         self.params = [spotpy.parameter.Uniform("lam", *LAM_BOUNDS)]

#     def parameters(self):
#         return spotpy.parameter.generate(self.params)

#     def simulation(self, x):
#         return horton_index(self.eai, x[0]).tolist()

#     def evaluation(self):
#         return self.hi_obs.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge(np.asarray(evaluation), np.asarray(simulation))
#         return 1.0 - k if np.isfinite(k) else 1e6


# def calibrate_basin(hi_obs: np.ndarray, eai: np.ndarray) -> dict:
#     m = np.isfinite(hi_obs) & np.isfinite(eai)
#     hi_obs, eai = hi_obs[m], eai[m]
#     if hi_obs.size < MIN_MONTHS_CAL:
#         return {"lambda": np.nan, "KGE_cal": np.nan, "n_cal": int(hi_obs.size)}

#     sampler = spotpy.algorithms.sceua(HILambdaSetup(hi_obs, eai), dbname="hi_lambda",
#                                       dbformat="ram", save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(SCE["repetitions"], ngs=SCE["ngs"], kstop=SCE["kstop"],
#                        peps=SCE["peps"], pcento=SCE["pcento"])
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)
#     lam = float(res["parlam"][i])

#     g = kge_grid(hi_obs, horton_index(eai[None, :], GRID[:, None]))
#     j = int(np.nanargmax(g))

#     k_sce = float(kge(hi_obs, horton_index(eai, lam)))
#     use_grid = np.isfinite(g[j]) and (not np.isfinite(k_sce) or g[j] > k_sce + 1e-9)
#     lam_final = float(GRID[j]) if use_grid else lam

#     return {"lambda": lam_final, "KGE_cal": float(g[j]) if use_grid else k_sce,
#             "lambda_source": "grid" if use_grid else "sceua",
#             "lambda_sce": lam, "KGE_sce": k_sce,
#             "lambda_grid": float(GRID[j]), "KGE_grid": float(g[j]),
#             "n_cal": int(hi_obs.size), "n_evals": int(sampler.status.rep),
#             "at_bound": bool(lam_final <= LAM_BOUNDS[0] + 1e-3 or lam_final >= LAM_BOUNDS[1] - 1e-3)}


# # ---------------------------------------------------------------------------
# # Data
# # ---------------------------------------------------------------------------
# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index()
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_sacsma_daily(col: str) -> pd.DataFrame:
#     """Daily SAC-SMA output column (mm/day), mean over calibration runs per basin."""
#     days = pd.date_range(T0, T1, freq="D")
#     runs = {}
#     for f in sorted(glob.glob(os.path.join(SAC_ROOT, "**", "*_model_output.txt"), recursive=True)):
#         b = os.path.basename(f)
#         if "__MACOSX" in f or b.startswith("._") or not b[:8].isdigit() or os.path.getsize(f) == 0:
#             continue
#         d = pd.read_csv(f, sep=r"\s+", usecols=["YR", "MNTH", "DY", col])
#         s = pd.Series(d[col].to_numpy(float),
#                       index=pd.to_datetime(dict(year=d["YR"], month=d["MNTH"], day=d["DY"])))
#         runs.setdefault(b[:8], []).append(s.where(s >= 0).reindex(days))
#     if not runs:
#         raise FileNotFoundError(f"No SAC-SMA model_output files under {SAC_ROOT}")
#     out = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in runs.items()}, index=days)
#     out.columns = out.columns.astype(str).str.zfill(8)
#     return out


# def load_sacsma_pet() -> pd.DataFrame:
#     """Monthly SAC-SMA PET (mm/month), mean over calibration runs per basin."""
#     out = monthly_sum_complete(load_sacsma_daily("PET"))
#     out.index.name = "Date"
#     print(f"SAC-SMA PET: {out.shape[1]} basins", flush=True)
#     return out


# def check_units(name: str, df: pd.DataFrame, lo: float, hi: float) -> None:
#     annual = float((df.mean() * 12).median())
#     print(f"{name:<3} annual median {annual:8.1f} mm/yr", flush=True)
#     if not lo <= annual <= hi:
#         raise ValueError(f"{name}: {annual:.1f} mm/yr outside [{lo}, {hi}]; mm/month expected.")


# def monthly_baseflow(source: str = QB_SOURCE) -> pd.DataFrame:
#     """Monthly baseflow (mm/month) from the digital filter on daily streamflow."""
#     if source == "SACSMA":
#         q_day = load_sacsma_daily("MOD_RUN")
#         label = "SAC-SMA MOD_RUN"
#     elif source == "USGS":
#         attrs = ux.load_attributes()
#         q_cfs = ux.read_daily_cfs(ux.CAMELS_Q_DIR)
#         gid = q_cfs.columns.intersection(attrs.index)
#         area = attrs.loc[gid, "area_gages2"].astype(float)
#         q_day = q_cfs[gid] * ux.CFS_TO_M3S * 86400.0 / (area * 1e6) * 1000.0
#         label = "USGS"
#     else:
#         raise ValueError(f"Unknown QB_SOURCE: {source!r}")

#     t = time.time()
#     qb_day = baseflow_daily(q_day)
#     Q_m, Qb_m = monthly_sum_complete(q_day), monthly_sum_complete(qb_day)
#     bfi = Qb_m.sum() / Q_m.sum()
#     print(f"Baseflow ({label}): {q_day.shape[1]} basins, {time.time() - t:.0f} s | "
#           f"BFI median {bfi.median():.3f}", flush=True)
#     Qb_m.index.name = "Date"
#     return Qb_m


# # ---------------------------------------------------------------------------
# # Main
# # ---------------------------------------------------------------------------
# def main() -> None:
#     os.makedirs(OUT_DIR, exist_ok=True)

#     print(f"Ep source: {EP_SOURCE} | Qb source: {QB_SOURCE}", flush=True)
#     E_m = load_monthly("ET_SACSMA.feather")
#     Ep_m = load_sacsma_pet() if EP_SOURCE == "SACSMA" else load_monthly("PotEvap.feather")
#     check_units("E", E_m, 100.0, 2000.0)
#     check_units("Ep", Ep_m, 300.0, 4000.0)
#     Qb_m = monthly_baseflow()

#     basins = sorted(set(E_m.columns) & set(Ep_m.columns) & set(Qb_m.columns))
#     months = E_m.index.intersection(Ep_m.index).intersection(Qb_m.index)
#     E_m, Ep_m, Qb_m = (x.loc[months, basins] for x in (E_m, Ep_m, Qb_m))
#     print(f"Aligned: {len(basins)} basins x {len(months)} months "
#           f"({months[0]:%Y-%m} to {months[-1]:%Y-%m})", flush=True)

#     wet = E_m + Qb_m
#     valid = E_m.notna() & Ep_m.notna() & Qb_m.notna() & (wet >= MIN_WETTING_MM) & (E_m >= 0) & (Ep_m >= 0)
#     HI = (E_m / wet).where(valid)
#     EAI = (Ep_m / wet).where(valid)

#     h, e = HI.to_numpy(), EAI.to_numpy()
#     lo, up = hi_bounds(e)
#     fin = np.isfinite(h)
#     print(f"Valid basin-months {int(fin.sum())} | HI median {np.nanmedian(h):.3f} | "
#           f"EAI median {np.nanmedian(e):.3f} | outside bounds {((h < lo) | (h > up))[fin].mean():.3f}",
#           flush=True)

#     rows, t = [], time.time()
#     for n, b in enumerate(basins, 1):
#         hc = HI.loc[CAL[0]:CAL[1], b].to_numpy()
#         ec = EAI.loc[CAL[0]:CAL[1], b].to_numpy()
#         row = {"gauge_id": b, **calibrate_basin(hc, ec)}

#         lo_c, up_c = hi_bounds(ec)
#         fc = np.isfinite(hc) & np.isfinite(ec)
#         row["frac_outside_bounds_cal"] = float(((hc < lo_c) | (hc > up_c))[fc].mean()) if fc.any() else np.nan

#         hv = HI.loc[VAL[0]:VAL[1], b].to_numpy()
#         ev = EAI.loc[VAL[0]:VAL[1], b].to_numpy()
#         mv = np.isfinite(hv) & np.isfinite(ev)
#         row["n_val"] = int(mv.sum())
#         row["KGE_val"] = (kge(hv[mv], horton_index(ev[mv], row["lambda"]))
#                           if np.isfinite(row["lambda"]) and mv.sum() >= MIN_MONTHS_VAL else np.nan)
#         rows.append(row)

#         if n % 50 == 0 or n == len(basins):
#             print(f"  calibrated {n}/{len(basins)}  ({time.time() - t:.0f} s)", flush=True)

#     res = pd.DataFrame(rows).set_index("gauge_id")
#     ok = res["lambda"].notna()
#     print(res.loc[ok, ["lambda", "KGE_cal", "KGE_val"]].describe().round(3).to_string())
#     print(f"Calibrated {int(ok.sum())}/{len(res)} | "
#           f"lambda from grid (better than SCE-UA) {int(res['lambda_source'].eq('grid').sum())} | "
#           f"at bound {int(res['at_bound'].eq(True).sum())} | "
#           f"median frac outside bounds {res['frac_outside_bounds_cal'].median():.3f}")
#     print(f"KGE >= 0.5: cal {(res['KGE_cal'] >= 0.5).mean():.3f} | val {(res['KGE_val'] >= 0.5).mean():.3f}")

#     csv_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.csv")
#     json_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.json")
#     res.to_csv(csv_path)
#     with open(json_path, "w") as f:
#         json.dump({k: float(v) for k, v in res.loc[ok, "lambda"].items()}, f, indent=2)
#     print(f"Saved {csv_path}\nSaved {json_path}")


# if __name__ == "__main__":
#     main()









# """
# calibrate_hi_lambda.py

# Per-basin calibration of lambda in the monthly Horton Index (HI) equation of
# Abeshu & Li (2021, WRR, doi:10.1029/2020WR029343) for the CAMELS basins, 2000-2014.

# Equations (Abeshu & Li, 2021)
#     W - dS = E + Qb                                               (Eq. 5)
#     HI  = E  / (W - dS),   EAI = Ep / (W - dS)                     (Eq. 3)
#     HI  = 1 / (2(2l - l^2)) * { (1 + EAI)
#           - [1 + (2 - 8l + 4l^2) EAI + EAI^2]^0.5 }                (Eq. 13)
#     Evaluated in the identical conjugate form
#         HI = 2 EAI / { (1 + EAI) + sqrt[(1 + EAI)^2 - 4 l(2 - l) EAI] }
#     which is stable for small lambda and gives HI = EAI/(1 + EAI) at lambda = 0.

# Inputs (mm/month)
#     E    data/processed/ET_SACSMA.feather   CAMELS SAC-SMA ET (Newman et al., 2015)
#     Ep   EP_SOURCE = "SACSMA": CAMELS SAC-SMA PET (same model run as E), read from
#                                data/input_data/CAMELS_SACSMA_daymet/**/*_model_output.txt
#          EP_SOURCE = "NLDAS" : data/processed/PotEvap.feather (NLDAS_FORA0125_M v2.0)
#     Qb   Lyne-Hollick filter (Nathan & McMahon, 1990; alpha 0.925, 3 passes,
#          30-day reflection, Ladson et al., 2013) on daily CAMELS USGS streamflow,
#          read with data/usgs_streamflow_extractor.py, summed to complete months

# Calibration
#     lambda in [0, 1] maximizing KGE (Gupta et al., 2009) between observed and
#     Eq. 13 HI, by SCE-UA (Duan et al., 1992; spotpy, Houska et al., 2015).
#     Calibration 2000-2009, validation 2010-2014. A 0.001 grid over [0, 1] is
#     also evaluated; the final lambda is the one (SCE-UA or grid) with higher KGE.

# Outputs
#     SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.csv
#     SCE_HI_params/HI_lambda_calibrated_<EP_SOURCE>.json      {gauge_id: lambda}

# Run
#     python -u scripts/calibrate_hi_lambda.py
# """

# from __future__ import annotations

# import contextlib
# import glob
# import io
# import json
# import os
# import sys
# import time

# import numpy as np
# import pandas as pd
# import spotpy

# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "data"))
# import usgs_streamflow_extractor as ux  # noqa: E402  (daily USGS reader, paths, areas)

# # ---------------------------------------------------------------------------
# # Configuration
# # ---------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# SAC_ROOT = os.path.join(PROJECT_ROOT, "data", "input_data", "CAMELS_SACSMA_daymet")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_HI_params")

# EP_SOURCE = "SACSMA"          # "SACSMA" (consistent with E) or "NLDAS"
# T0, T1 = "2000-01-01", "2014-12-31"

# CAL = ("2000-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# MIN_WETTING_MM = 1.0          # months with E + Qb below this are excluded
# MIN_MONTHS_CAL = 24
# MIN_MONTHS_VAL = 12

# LH_ALPHA, LH_PASSES, LH_REFLECT, LH_MIN_SEGMENT = 0.925, 3, 30, 31
# SCE = dict(repetitions=5000, ngs=5, kstop=100, peps=1e-7, pcento=1e-7)
# SEED = 42
# GRID = np.linspace(0.0, 1.0, 1001)


# # ---------------------------------------------------------------------------
# # Horton Index
# # ---------------------------------------------------------------------------
# def horton_index(eai, lam):
#     """Eq. 13 (conjugate form). Broadcasts over eai and lam."""
#     eai = np.asarray(eai, dtype=float)
#     lam = np.asarray(lam, dtype=float)
#     c = lam * (2.0 - lam)
#     disc = np.maximum((1.0 + eai) ** 2 - 4.0 * c * eai, 0.0)
#     return 2.0 * eai / ((1.0 + eai) + np.sqrt(disc))


# def hi_bounds(eai):
#     """lambda = 0 (lower) and lambda = 1 (upper, min(1, EAI)) curves."""
#     eai = np.asarray(eai, dtype=float)
#     return eai / (1.0 + eai), np.minimum(1.0, eai)


# # ---------------------------------------------------------------------------
# # Lyne-Hollick baseflow filter
# # ---------------------------------------------------------------------------
# def _lh_pass(x: np.ndarray, alpha: float) -> np.ndarray:
#     n = x.size
#     b = np.empty(n)
#     b[0] = x[0]
#     f_prev = 0.0
#     a2 = 0.5 * (1.0 + alpha)
#     for k in range(1, n):
#         f = alpha * f_prev + a2 * (x[k] - x[k - 1])
#         f = 0.0 if f < 0.0 else (x[k] if f > x[k] else f)
#         b[k] = x[k] - f
#         f_prev = f
#     return b


# def lyne_hollick(q: np.ndarray) -> np.ndarray:
#     n = q.size
#     r = min(LH_REFLECT, n - 1)
#     x = np.concatenate([q[r:0:-1], q, q[-2:-r - 2:-1]]) if r > 0 else q.copy()
#     for p in range(LH_PASSES):
#         x = _lh_pass(x, LH_ALPHA) if p % 2 == 0 else _lh_pass(x[::-1], LH_ALPHA)[::-1]
#     return x[r:r + n]


# def baseflow_daily(q_daily: pd.DataFrame) -> pd.DataFrame:
#     """Filter each basin on each gap-free segment; short segments stay NaN."""
#     out = np.full(q_daily.shape, np.nan)
#     vals = q_daily.to_numpy(dtype=float)
#     for j in range(vals.shape[1]):
#         v = vals[:, j]
#         ok = np.isfinite(v).astype(int)
#         edges = np.flatnonzero(np.diff(np.concatenate([[0], ok, [0]])))
#         for s, e in zip(edges[::2], edges[1::2]):
#             if e - s >= LH_MIN_SEGMENT:
#                 out[s:e, j] = lyne_hollick(v[s:e])
#     return pd.DataFrame(out, index=q_daily.index, columns=q_daily.columns)


# def monthly_sum_complete(daily: pd.DataFrame) -> pd.DataFrame:
#     """Monthly sums; NaN unless every day of the month is present."""
#     g = daily.resample("MS")
#     return g.sum(min_count=1).where(g.count().eq(g.size(), axis=0))


# # ---------------------------------------------------------------------------
# # Objective
# # ---------------------------------------------------------------------------
# def kge(obs: np.ndarray, sim: np.ndarray) -> float:
#     """KGE (Gupta et al., 2009)."""
#     obs = np.asarray(obs, dtype=float)
#     sim = np.asarray(sim, dtype=float)
#     so, ss, mo = obs.std(), sim.std(), obs.mean()
#     if obs.size < 3 or so == 0 or ss == 0 or mo == 0:
#         return np.nan
#     r = np.corrcoef(obs, sim)[0, 1]
#     return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (sim.mean() / mo - 1) ** 2)


# def kge_grid(obs: np.ndarray, sims: np.ndarray) -> np.ndarray:
#     """KGE of obs against each row of sims (vectorized grid check)."""
#     mo, so = obs.mean(), obs.std()
#     ms, ss = sims.mean(axis=1), sims.std(axis=1)
#     cov = ((sims - ms[:, None]) * (obs - mo)).mean(axis=1)
#     with np.errstate(invalid="ignore", divide="ignore"):
#         r = cov / (ss * so)
#         return 1.0 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2)


# # ---------------------------------------------------------------------------
# # SCE-UA calibration
# # ---------------------------------------------------------------------------
# class HILambdaSetup:
#     """spotpy setup: parameter lambda ~ U(0, 1); objective -KGE (SCE-UA minimizes)."""

#     def __init__(self, hi_obs: np.ndarray, eai: np.ndarray):
#         self.hi_obs, self.eai = hi_obs, eai
#         self.params = [spotpy.parameter.Uniform("lam", 0.0, 1.0)]

#     def parameters(self):
#         return spotpy.parameter.generate(self.params)

#     def simulation(self, x):
#         return horton_index(self.eai, x[0]).tolist()

#     def evaluation(self):
#         return self.hi_obs.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge(np.asarray(evaluation), np.asarray(simulation))
#         return -k if np.isfinite(k) else 1e6


# def calibrate_basin(hi_obs: np.ndarray, eai: np.ndarray) -> dict:
#     m = np.isfinite(hi_obs) & np.isfinite(eai)
#     hi_obs, eai = hi_obs[m], eai[m]
#     if hi_obs.size < MIN_MONTHS_CAL:
#         return {"lambda": np.nan, "KGE_cal": np.nan, "n_cal": int(hi_obs.size)}

#     sampler = spotpy.algorithms.sceua(HILambdaSetup(hi_obs, eai), dbname="hi_lambda",
#                                       dbformat="ram", save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(SCE["repetitions"], ngs=SCE["ngs"], kstop=SCE["kstop"],
#                        peps=SCE["peps"], pcento=SCE["pcento"])
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)
#     lam = float(res["parlam"][i])

#     g = kge_grid(hi_obs, horton_index(eai[None, :], GRID[:, None]))
#     j = int(np.nanargmax(g))

#     k_sce = float(kge(hi_obs, horton_index(eai, lam)))
#     use_grid = np.isfinite(g[j]) and (not np.isfinite(k_sce) or g[j] > k_sce + 1e-9)
#     lam_final = float(GRID[j]) if use_grid else lam

#     return {"lambda": lam_final, "KGE_cal": float(g[j]) if use_grid else k_sce,
#             "lambda_source": "grid" if use_grid else "sceua",
#             "lambda_sce": lam, "KGE_sce": k_sce,
#             "lambda_grid": float(GRID[j]), "KGE_grid": float(g[j]),
#             "n_cal": int(hi_obs.size), "n_evals": int(len(res)),
#             "at_bound": bool(lam_final <= 1e-3 or lam_final >= 1.0 - 1e-3)}


# # ---------------------------------------------------------------------------
# # Data
# # ---------------------------------------------------------------------------
# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index()
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_sacsma_pet() -> pd.DataFrame:
#     """Monthly SAC-SMA PET (mm/month), mean over calibration runs per basin."""
#     days = pd.date_range(T0, T1, freq="D")
#     runs = {}
#     for f in sorted(glob.glob(os.path.join(SAC_ROOT, "**", "*_model_output.txt"), recursive=True)):
#         b = os.path.basename(f)
#         if "__MACOSX" in f or b.startswith("._") or not b[:8].isdigit() or os.path.getsize(f) == 0:
#             continue
#         d = pd.read_csv(f, sep=r"\s+", usecols=["YR", "MNTH", "DY", "PET"])
#         s = pd.Series(d["PET"].to_numpy(float),
#                       index=pd.to_datetime(dict(year=d["YR"], month=d["MNTH"], day=d["DY"])))
#         runs.setdefault(b[:8], []).append(s.where(s >= 0).reindex(days))
#     if not runs:
#         raise FileNotFoundError(f"No SAC-SMA model_output files under {SAC_ROOT}")
#     pet_day = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in runs.items()}, index=days)
#     out = monthly_sum_complete(pet_day)
#     out.index.name = "Date"
#     print(f"SAC-SMA PET: {out.shape[1]} basins", flush=True)
#     return out


# def check_units(name: str, df: pd.DataFrame, lo: float, hi: float) -> None:
#     annual = float((df.mean() * 12).median())
#     print(f"{name:<3} annual median {annual:8.1f} mm/yr", flush=True)
#     if not lo <= annual <= hi:
#         raise ValueError(f"{name}: {annual:.1f} mm/yr outside [{lo}, {hi}]; mm/month expected.")


# def monthly_baseflow() -> pd.DataFrame:
#     attrs = ux.load_attributes()
#     q_cfs = ux.read_daily_cfs(ux.CAMELS_Q_DIR)
#     gid = q_cfs.columns.intersection(attrs.index)
#     area = attrs.loc[gid, "area_gages2"].astype(float)
#     q_day = q_cfs[gid] * ux.CFS_TO_M3S * 86400.0 / (area * 1e6) * 1000.0

#     t = time.time()
#     qb_day = baseflow_daily(q_day)
#     Q_m, Qb_m = monthly_sum_complete(q_day), monthly_sum_complete(qb_day)
#     bfi = Qb_m.sum() / Q_m.sum()
#     print(f"Baseflow: {len(gid)} basins, {time.time() - t:.0f} s | BFI median {bfi.median():.3f} | "
#           f"r with CAMELS baseflow_index {bfi.corr(attrs.loc[gid, 'baseflow_index']):.3f}",
#           flush=True)
#     return Qb_m


# # ---------------------------------------------------------------------------
# # Main
# # ---------------------------------------------------------------------------
# def main() -> None:
#     os.makedirs(OUT_DIR, exist_ok=True)

#     print(f"Ep source: {EP_SOURCE}", flush=True)
#     E_m = load_monthly("ET_SACSMA.feather")
#     Ep_m = load_sacsma_pet() if EP_SOURCE == "SACSMA" else load_monthly("PotEvap.feather")
#     check_units("E", E_m, 100.0, 2000.0)
#     check_units("Ep", Ep_m, 300.0, 4000.0)
#     Qb_m = monthly_baseflow()

#     basins = sorted(set(E_m.columns) & set(Ep_m.columns) & set(Qb_m.columns))
#     months = E_m.index.intersection(Ep_m.index).intersection(Qb_m.index)
#     E_m, Ep_m, Qb_m = (x.loc[months, basins] for x in (E_m, Ep_m, Qb_m))
#     print(f"Aligned: {len(basins)} basins x {len(months)} months "
#           f"({months[0]:%Y-%m} to {months[-1]:%Y-%m})", flush=True)

#     wet = E_m + Qb_m
#     valid = E_m.notna() & Ep_m.notna() & Qb_m.notna() & (wet >= MIN_WETTING_MM) & (E_m >= 0) & (Ep_m >= 0)
#     HI = (E_m / wet).where(valid)
#     EAI = (Ep_m / wet).where(valid)

#     h, e = HI.to_numpy(), EAI.to_numpy()
#     lo, up = hi_bounds(e)
#     fin = np.isfinite(h)
#     print(f"Valid basin-months {int(fin.sum())} | HI median {np.nanmedian(h):.3f} | "
#           f"EAI median {np.nanmedian(e):.3f} | outside bounds {((h < lo) | (h > up))[fin].mean():.3f}",
#           flush=True)

#     rows, t = [], time.time()
#     for n, b in enumerate(basins, 1):
#         hc = HI.loc[CAL[0]:CAL[1], b].to_numpy()
#         ec = EAI.loc[CAL[0]:CAL[1], b].to_numpy()
#         row = {"gauge_id": b, **calibrate_basin(hc, ec)}

#         lo_c, up_c = hi_bounds(ec)
#         fc = np.isfinite(hc) & np.isfinite(ec)
#         row["frac_outside_bounds_cal"] = float(((hc < lo_c) | (hc > up_c))[fc].mean()) if fc.any() else np.nan

#         hv = HI.loc[VAL[0]:VAL[1], b].to_numpy()
#         ev = EAI.loc[VAL[0]:VAL[1], b].to_numpy()
#         mv = np.isfinite(hv) & np.isfinite(ev)
#         row["n_val"] = int(mv.sum())
#         row["KGE_val"] = (kge(hv[mv], horton_index(ev[mv], row["lambda"]))
#                           if np.isfinite(row["lambda"]) and mv.sum() >= MIN_MONTHS_VAL else np.nan)
#         rows.append(row)

#         if n % 50 == 0 or n == len(basins):
#             print(f"  calibrated {n}/{len(basins)}  ({time.time() - t:.0f} s)", flush=True)

#     res = pd.DataFrame(rows).set_index("gauge_id")
#     ok = res["lambda"].notna()
#     print(res.loc[ok, ["lambda", "KGE_cal", "KGE_val"]].describe().round(3).to_string())
#     print(f"Calibrated {int(ok.sum())}/{len(res)} | "
#           f"lambda from grid (better than SCE-UA) {int(res['lambda_source'].eq('grid').sum())} | "
#           f"at bound {int(res['at_bound'].eq(True).sum())} | "
#           f"median frac outside bounds {res['frac_outside_bounds_cal'].median():.3f}")
#     print(f"KGE >= 0.5: cal {(res['KGE_cal'] >= 0.5).mean():.3f} | val {(res['KGE_val'] >= 0.5).mean():.3f}")

#     csv_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.csv")
#     json_path = os.path.join(OUT_DIR, f"HI_lambda_calibrated_{EP_SOURCE}.json")
#     res.to_csv(csv_path)
#     with open(json_path, "w") as f:
#         json.dump({k: float(v) for k, v in res.loc[ok, "lambda"].items()}, f, indent=2)
#     print(f"Saved {csv_path}\nSaved {json_path}")


# if __name__ == "__main__":
#     main()