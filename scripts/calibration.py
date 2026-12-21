# calibration.py
"""
Basin-level calibration of the PHM two-store model (src/model.py) from CAMELS SAC-SMA
outputs (channel 1); one parameter set per basin, used unchanged by all scenarios.

Channel 1 (this script): parameters from SAC-SMA outputs
    The PHM runs month by month with ET given by SAC-SMA ET (ET = min(ET_SACSMA, S2)).
    1. SCE-UA calibrates Smax, Kperc, Kb, Cqq against SAC-SMA streamflow (MOD_RUN).
    2. Ke from the same run: ET_SACSMA = Ke * PET * min(1, S2 / Smax), with S2 and Smax of
       the calibrated run; Ke by least squares over the calibration months, within
       0 < Ke <= 1 (manuscript). With one parameter the squared error is a parabola in Ke,
       so the bounded least-squares value is the unbounded one limited to [0, 1].
Channel 2 (run_simulation.py): the same PHM with ET from each formulation (BASE, BUDYKO,
    BUDYKO_DA) and all parameters fixed from channel 1; lambda (BUDYKO) is fixed from
    scripts/calibrate_hi_lambda.py. USGS streamflow is used only to evaluate the scenarios.

Inputs (mm/month, 2000-2014)
    data/processed/P_SACSMA.feather    CAMELS SAC-SMA RAIM (rain + snowmelt)
    data/processed/PET_SACSMA.feather  CAMELS SAC-SMA PET
    data/processed/ET_SACSMA.feather   CAMELS SAC-SMA ET (channel 1 only)
    data/processed/Q_SACSMA.feather    CAMELS SAC-SMA MOD_RUN (calibration target)
    data/processed/Q_USGS.feather      CAMELS USGS streamflow (evaluation only)

Set-up
    Warm-up      first 12 months cycled 5 times (initial S = 0.5 Smax, G = 0)
    Calibration  2001-2009;  validation 2010-2014 (2000 excluded)
    Objective    KGE-2012 (Kling et al., 2012) on monthly Q against MOD_RUN; missing months skipped
    Optimizer    spotpy.algorithms.sceua (Duan et al., 1992), objective 1 - KGE (minimized),
                 ngs = 5, kstop = 100, pcento = peps = 1e-7, up to REPS evaluations,
                 fixed random seed
    Reported     KGE_cal, KGE_val of channel-1 Q against MOD_RUN; frac_ET_capped = fraction
                 of calibration months with ET_SACSMA > S2 (ET taken as S2)

Run
    python -u scripts/calibration.py
Outputs
    SCE_cal_params/final_calibrated_params_PHM.json
    SCE_cal_params/final_calibrated_params_with_KGE_PHM.csv
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import spotpy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.model import ModelParams, run_model  # noqa: E402

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_cal_params")

T0, T1 = "2000-01-01", "2014-12-31"
CAL = ("2001-01-01", "2009-12-31")
VAL = ("2010-01-01", "2014-12-31")
WARMUP_CYCLES = 5
MIN_VALID_MONTHS = 24

BOUNDS = {                      # mm and mm/month units
    "Smax":  (10.0, 1000.0),
    "Kperc": (0.01, 0.99),
    "Kb":    (0.001, 0.99),
    "Cqq":   (0.0, 1.0),
}
CAL_PARAMS = ["Smax", "Kperc", "Kb", "Cqq"]        # SCE-UA (channel 1, SAC-SMA ET)
KE_BOUNDS = (0.0, 1.0)                              # manuscript: 0 < Ke <= 1 (ET <= PET)
# parameters used by each ET formulation in channel 2 (all from channel 1)
PARAMS = {"BASE":   ["Smax", "Kperc", "Kb", "Cqq", "Ke"],
          "BUDYKO": ["Smax", "Kperc", "Kb", "Cqq"]}
LAMBDA_FILE = os.path.join(PROJECT_ROOT, "SCE_HI_params", "HI_lambda_calibrated_SACSMA.json")
PARAM_FILE = os.path.join(OUT_DIR, "final_calibrated_params_PHM.json")

REPS, NGS, KSTOP, PCENTO, PEPS = 5000, 5, 100, 1e-7, 1e-7
SEED = 42


# --------------------------------------------------------------------------------------
# Shared helpers (also used by calibration_global.py and the simulation engines)
# --------------------------------------------------------------------------------------
def kge_2012(evaluation, simulation) -> float:
    """KGE-2012 (Kling et al., 2012): r, gamma = CV ratio, beta = mean ratio."""
    e = np.asarray(evaluation, dtype=float)
    s = np.asarray(simulation, dtype=float)
    m = np.isfinite(e) & np.isfinite(s)
    e, s = e[m], s[m]
    if e.size < MIN_VALID_MONTHS:
        return np.nan
    me, ms, se, ss = e.mean(), s.mean(), e.std(), s.std()
    if me <= 0 or ms <= 0 or se == 0 or ss == 0:
        return np.nan
    r = np.corrcoef(e, s)[0, 1]
    gamma = (ss / ms) / (se / me)
    beta = ms / me
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


def make_params(x: dict, lam: float = np.nan) -> ModelParams:
    """PHM parameters from a parameter dict; lambda (BUDYKO) is passed separately."""
    return ModelParams(Smax=x["Smax"], Kperc=x["Kperc"], Kb=x["Kb"], Cqq=x["Cqq"],
                       lam=lam, Ke=x.get("Ke", np.nan))


SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def load_lambda(path: str = LAMBDA_FILE) -> dict:
    """lambda per basin from scripts/calibrate_hi_lambda.py.
    Single lambda file {gauge_id: lambda} -> float per basin.
    Seasonal file {gauge_id: {DJF, MAM, JJA, SON}} -> 12 values (January..December) per basin."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run scripts/calibrate_hi_lambda.py first.")
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            by_month = [np.nan] * 12
            for s, ms in SEASON_MONTHS.items():
                for mth in ms:
                    by_month[mth - 1] = float(v[s])
            out[str(k).zfill(8)] = tuple(by_month)
        else:
            out[str(k).zfill(8)] = float(v)
    return out


def lam_ok(lam) -> bool:
    """True if lambda (one or 12 values) is all finite."""
    return bool(np.all(np.isfinite(np.atleast_1d(np.asarray(lam, dtype=float)))))


def lam_label(lam):
    """lambda for the metrics tables: the value, or 'DJF/MAM/JJA/SON' values for seasonal lambda."""
    if np.ndim(lam) == 0:
        return float(lam)
    return "/".join(f"{lam[ms[0] - 1]:.3f}" for ms in SEASON_MONTHS.values())


def lam_median(values: list):
    """Median over basins: of the single lambda, or month by month for seasonal lambda."""
    arr = np.array([np.atleast_1d(np.asarray(v, dtype=float)) for v in values])
    med = np.median(arr, axis=0)
    return float(med[0]) if med.size == 1 else tuple(float(x) for x in med)


def simulate(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str,
             ET_in: np.ndarray | None = None) -> dict:
    """Warm-up by cycling the first 12 months, then run 2000-2014; returns all states and fluxes.
    scenario "SACSMA" (channel 1) needs ET_in (SAC-SMA ET)."""
    S, G = 0.5 * p.Smax, 0.0
    w_in = ET_in[:12] if ET_in is not None else None
    for _ in range(WARMUP_CYCLES):
        w = run_model(P[:12], Ep[:12], p, S, G, scenario, w_in)
        S, G = w["S"][-1], w["G"][-1]
    return run_model(P, Ep, p, S, G, scenario, ET_in)


def simulate_q(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str,
               ET_in: np.ndarray | None = None) -> np.ndarray:
    return simulate(P, Ep, p, scenario, ET_in)["Q"]


def ke_terms(ETs: np.ndarray, Ep: np.ndarray, S2: np.ndarray, Smax: float,
             mask: np.ndarray) -> tuple[float, float]:
    """Least-squares sums for ET_SACSMA = Ke * x, x = PET * min(1, S2 / Smax):
    returns (sum ET_SACSMA * x, sum x^2) over the masked finite months."""
    x = Ep * np.minimum(1.0, np.maximum(S2, 0.0) / Smax)
    m = mask & np.isfinite(ETs) & np.isfinite(x)
    return float(np.sum(ETs[m] * x[m])), float(np.sum(x[m] ** 2))


def ke_from_terms(sxy: float, sxx: float) -> float:
    """Bounded least-squares Ke: the unbounded value sxy / sxx limited to KE_BOUNDS."""
    if not sxx > 0:
        return np.nan
    return float(np.clip(sxy / sxx, *KE_BOUNDS))


def load_monthly(name: str) -> pd.DataFrame:
    df = pd.read_feather(os.path.join(DATA_DIR, name))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index().loc[T0:T1]
    df.columns = df.columns.astype(str).str.zfill(8)
    return df.astype(float)


def load_inputs() -> dict:
    """Aligned arrays (months x basins) and period masks."""
    P = load_monthly("P_SACSMA.feather")          # SAC-SMA RAIM (rain + snowmelt)
    Ep = load_monthly("PET_SACSMA.feather")
    Es = load_monthly("ET_SACSMA.feather")        # channel 1 only
    Qs = load_monthly("Q_SACSMA.feather")         # calibration target (SAC-SMA MOD_RUN)
    Q = load_monthly("Q_USGS.feather")            # evaluation only
    frames = (P, Ep, Es, Qs, Q)
    basins = sorted(set.intersection(*(set(f.columns) for f in frames)))
    idx = P.index
    if len(idx) != 180 or not all(idx.equals(f.index) for f in frames):
        raise ValueError("P, PET, ET_SACSMA, Q_SACSMA and Q_USGS must share the same 180 months "
                         "(2000-01 to 2014-12).")
    print(f"Inputs: {len(basins)} basins x {len(idx)} months", flush=True)
    return {"P": P[basins].to_numpy(), "Ep": Ep[basins].to_numpy(), "ETs": Es[basins].to_numpy(),
            "Qcal": Qs[basins].to_numpy(), "Q": Q[basins].to_numpy(),
            "basins": basins, "col": {b: i for i, b in enumerate(basins)},
            "idx": idx,
            "cal": np.asarray((idx >= CAL[0]) & (idx <= CAL[1])),
            "val": np.asarray((idx >= VAL[0]) & (idx <= VAL[1]))}


_D: dict = {}


def init_worker(d: dict) -> None:
    _D.update(d)


def channel1_run(b: str, x: dict) -> dict:
    """Channel-1 run of basin b (SAC-SMA ET given) with parameters x (worker data)."""
    j = _D["col"][b]
    return simulate(_D["P"][:, j], _D["Ep"][:, j], make_params(x), "SACSMA", _D["ETs"][:, j])


def channel1_metrics(b: str, x: dict) -> dict:
    """KGE (against MOD_RUN), Ke sums and ET-cap fraction of the channel-1 run of basin b."""
    j = _D["col"][b]
    out = channel1_run(b, x)
    c, v = _D["cal"], _D["val"]
    Q, ETs, Ep = _D["Qcal"][:, j], _D["ETs"][:, j], _D["Ep"][:, j]
    sxy, sxx = ke_terms(ETs, Ep, out["S2"], x["Smax"], c)
    m = c & np.isfinite(ETs)
    return {"KGE_cal": kge_2012(Q[c], out["Q"][c]), "KGE_val": kge_2012(Q[v], out["Q"][v]),
            "sxy": sxy, "sxx": sxx,
            "frac_ET_capped": float(np.mean(ETs[m] > out["S2"][m] + 1e-9)) if m.any() else np.nan}


# --------------------------------------------------------------------------------------
# SpotPY model class (channel 1)
# --------------------------------------------------------------------------------------
class TwoStoreModel_SCE:
    def __init__(self, P, Ep, ETs, Q_obs):
        self.P, self.Ep, self.ETs = P, Ep, ETs
        self.cal = _D["cal"]
        self.Q_cal = Q_obs[self.cal]

    def parameters(self):
        return spotpy.parameter.generate(
            [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in CAL_PARAMS])

    def simulation(self, x):
        p = make_params(dict(zip(CAL_PARAMS, map(float, x))))
        return simulate_q(self.P, self.Ep, p, "SACSMA", self.ETs)[self.cal].tolist()

    def evaluation(self):
        return self.Q_cal.tolist()

    def objectivefunction(self, simulation, evaluation, params=None):
        k = kge_2012(evaluation, simulation)
        return 1.0 - k if np.isfinite(k) else 1e6     # SCE-UA minimizes 1 - KGE


# --------------------------------------------------------------------------------------
# Basin calibration worker
# --------------------------------------------------------------------------------------
def worker_calibrate_basin(b: str) -> tuple[str, dict | None]:
    j = _D["col"][b]
    P, Ep, ETs, Q = _D["P"][:, j], _D["Ep"][:, j], _D["ETs"][:, j], _D["Qcal"][:, j]
    if np.isfinite(Q[_D["cal"]]).sum() < MIN_VALID_MONTHS:
        return b, None

    sampler = spotpy.algorithms.sceua(TwoStoreModel_SCE(P, Ep, ETs, Q),
                                      dbname="sce_basin", dbformat="ram",
                                      save_sim=False, random_state=SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        sampler.sample(REPS, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
        res = sampler.getdata()
        i, _ = spotpy.analyser.get_minlikeindex(res)

    x = {n: float(res["par" + n][i]) for n in CAL_PARAMS}
    m = channel1_metrics(b, x)
    ke_ls = m["sxy"] / m["sxx"] if m["sxx"] > 0 else np.nan
    return b, {**x, "Ke": ke_from_terms(m["sxy"], m["sxx"]), "Ke_unbounded": float(ke_ls), "KGE_cal": float(m["KGE_cal"]), "KGE_val": float(m["KGE_val"]),
               "frac_ET_capped": m["frac_ET_capped"], "n_evals": int(sampler.status.rep)}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Basin-level PHM calibration (channel 1: SAC-SMA ET given) | workers {a.workers}", flush=True)

    d = load_inputs()
    init_worker(d)
    results, t = {}, time.time()
    with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
        for n, (b, out) in enumerate(pool.imap_unordered(worker_calibrate_basin, d["basins"]), 1):
            if out is not None:
                results[b] = out
            if n % 25 == 0 or n == len(d["basins"]):
                print(f"  {n}/{len(d['basins'])} basins ({time.time() - t:.0f} s)", flush=True)

    df = pd.DataFrame.from_dict(results, orient="index").sort_index()
    df.index.name = "Basin"
    print(f"\nCalibrated {len(df)}/{len(d['basins'])} basins (channel 1, Q against SAC-SMA MOD_RUN)")
    print(f"  median KGE cal (2001-2009) {df['KGE_cal'].median():.3f} | "
          f"val (2010-2014) {df['KGE_val'].median():.3f}")
    print(f"  median Ke {df['Ke'].median():.3f} | basins with Ke = 1 (least-squares value above 1): "
          f"{(df['Ke_unbounded'] > 1).sum()}")
    print(f"  months with ET_SACSMA > S2 (ET = S2): median fraction {df['frac_ET_capped'].median():.3f} | "
          f"basins above 0.05: {(df['frac_ET_capped'] > 0.05).sum()}", flush=True)

    csv_path = os.path.join(OUT_DIR, "final_calibrated_params_with_KGE_PHM.csv")
    with open(PARAM_FILE, "w") as f:
        json.dump(results, f, indent=2)
    df.round(4).to_csv(csv_path)
    print(f"\nSaved {PARAM_FILE}\nSaved {csv_path}")


if __name__ == "__main__":
    main()






# # calibration.py
# """
# Basin-level calibration of the PHM two-store model (src/model.py) from CAMELS SAC-SMA
# outputs (channel 1); one parameter set per basin, used unchanged by all scenarios.

# Channel 1 (this script): parameters from SAC-SMA outputs
#     The PHM runs month by month with ET given by SAC-SMA ET (ET = min(ET_SACSMA, S2)).
#     1. SCE-UA calibrates Smax, Kperc, Kb, Cqq against SAC-SMA streamflow (MOD_RUN).
#     2. Ke from the same run: ET_SACSMA = Ke * PET * min(1, S2 / Smax), with S2 and Smax of
#        the calibrated run; Ke by least squares over the calibration months, within
#        0 < Ke <= 1 (manuscript). With one parameter the squared error is a parabola in Ke,
#        so the bounded least-squares value is the unbounded one limited to [0, 1].
# Channel 2 (run_simulation.py): the same PHM with ET from each formulation (BASE, BUDYKO,
#     BUDYKO_DA) and all parameters fixed from channel 1; lambda (BUDYKO) is fixed from
#     scripts/calibrate_hi_lambda.py. USGS streamflow is used only to evaluate the scenarios.

# Inputs (mm/month, 2000-2014)
#     data/processed/P_SACSMA.feather    CAMELS SAC-SMA RAIM (rain + snowmelt)
#     data/processed/PET_SACSMA.feather  CAMELS SAC-SMA PET
#     data/processed/ET_SACSMA.feather   CAMELS SAC-SMA ET (channel 1 only)
#     data/processed/Q_SACSMA.feather    CAMELS SAC-SMA MOD_RUN (calibration target)
#     data/processed/Q_USGS.feather      CAMELS USGS streamflow (evaluation only)

# Set-up
#     Warm-up      first 12 months cycled 5 times (initial S = 0.5 Smax, G = 0)
#     Calibration  2001-2009;  validation 2010-2014 (2000 excluded)
#     Objective    KGE-2012 (Kling et al., 2012) on monthly Q against MOD_RUN; missing months skipped
#     Optimizer    spotpy.algorithms.sceua (Duan et al., 1992), objective 1 - KGE (minimized),
#                  ngs = 5, kstop = 100, pcento = peps = 1e-7, up to REPS evaluations,
#                  fixed random seed
#     Reported     KGE_cal, KGE_val of channel-1 Q against MOD_RUN; frac_ET_capped = fraction
#                  of calibration months with ET_SACSMA > S2 (ET taken as S2)

# Run
#     python -u scripts/calibration.py
# Outputs
#     SCE_cal_params/final_calibrated_params_PHM.json
#     SCE_cal_params/final_calibrated_params_with_KGE_PHM.csv
# """

# from __future__ import annotations

# import argparse
# import contextlib
# import io
# import json
# import os
# import sys
# import time
# from multiprocessing import get_context

# import numpy as np
# import pandas as pd
# import spotpy

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# from src.model import ModelParams, run_model  # noqa: E402

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_cal_params")

# T0, T1 = "2000-01-01", "2014-12-31"
# CAL = ("2001-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# WARMUP_CYCLES = 5
# MIN_VALID_MONTHS = 24

# BOUNDS = {                      # mm and mm/month units
#     "Smax":  (10.0, 1000.0),
#     "Kperc": (0.01, 0.99),
#     "Kb":    (0.001, 0.99),
#     "Cqq":   (0.0, 1.0),
# }
# CAL_PARAMS = ["Smax", "Kperc", "Kb", "Cqq"]        # SCE-UA (channel 1, SAC-SMA ET)
# KE_BOUNDS = (0.0, 1.0)                              # manuscript: 0 < Ke <= 1 (ET <= PET)
# # parameters used by each ET formulation in channel 2 (all from channel 1)
# PARAMS = {"BASE":   ["Smax", "Kperc", "Kb", "Cqq", "Ke"],
#           "BUDYKO": ["Smax", "Kperc", "Kb", "Cqq"]}
# LAMBDA_FILE = os.path.join(PROJECT_ROOT, "SCE_HI_params", "HI_lambda_calibrated_SACSMA.json")
# PARAM_FILE = os.path.join(OUT_DIR, "final_calibrated_params_PHM.json")

# REPS, NGS, KSTOP, PCENTO, PEPS = 5000, 5, 100, 1e-7, 1e-7
# SEED = 42


# # --------------------------------------------------------------------------------------
# # Shared helpers (also used by calibration_global.py and the simulation engines)
# # --------------------------------------------------------------------------------------
# def kge_2012(evaluation, simulation) -> float:
#     """KGE-2012 (Kling et al., 2012): r, gamma = CV ratio, beta = mean ratio."""
#     e = np.asarray(evaluation, dtype=float)
#     s = np.asarray(simulation, dtype=float)
#     m = np.isfinite(e) & np.isfinite(s)
#     e, s = e[m], s[m]
#     if e.size < MIN_VALID_MONTHS:
#         return np.nan
#     me, ms, se, ss = e.mean(), s.mean(), e.std(), s.std()
#     if me <= 0 or ms <= 0 or se == 0 or ss == 0:
#         return np.nan
#     r = np.corrcoef(e, s)[0, 1]
#     gamma = (ss / ms) / (se / me)
#     beta = ms / me
#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# def make_params(x: dict, lam: float = np.nan) -> ModelParams:
#     """PHM parameters from a parameter dict; lambda (BUDYKO) is passed separately."""
#     return ModelParams(Smax=x["Smax"], Kperc=x["Kperc"], Kb=x["Kb"], Cqq=x["Cqq"],
#                        lam=lam, Ke=x.get("Ke", np.nan))


# def load_lambda(path: str = LAMBDA_FILE) -> dict:
#     """lambda per basin from scripts/calibrate_hi_lambda.py ({gauge_id: lambda})."""
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"{path} not found; run scripts/calibrate_hi_lambda.py first.")
#     with open(path) as f:
#         return {str(k).zfill(8): float(v) for k, v in json.load(f).items()}


# def simulate(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str,
#              ET_in: np.ndarray | None = None) -> dict:
#     """Warm-up by cycling the first 12 months, then run 2000-2014; returns all states and fluxes.
#     scenario "SACSMA" (channel 1) needs ET_in (SAC-SMA ET)."""
#     S, G = 0.5 * p.Smax, 0.0
#     w_in = ET_in[:12] if ET_in is not None else None
#     for _ in range(WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario, w_in)
#         S, G = w["S"][-1], w["G"][-1]
#     return run_model(P, Ep, p, S, G, scenario, ET_in)


# def simulate_q(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str,
#                ET_in: np.ndarray | None = None) -> np.ndarray:
#     return simulate(P, Ep, p, scenario, ET_in)["Q"]


# def ke_terms(ETs: np.ndarray, Ep: np.ndarray, S2: np.ndarray, Smax: float,
#              mask: np.ndarray) -> tuple[float, float]:
#     """Least-squares sums for ET_SACSMA = Ke * x, x = PET * min(1, S2 / Smax):
#     returns (sum ET_SACSMA * x, sum x^2) over the masked finite months."""
#     x = Ep * np.minimum(1.0, np.maximum(S2, 0.0) / Smax)
#     m = mask & np.isfinite(ETs) & np.isfinite(x)
#     return float(np.sum(ETs[m] * x[m])), float(np.sum(x[m] ** 2))


# def ke_from_terms(sxy: float, sxx: float) -> float:
#     """Bounded least-squares Ke: the unbounded value sxy / sxx limited to KE_BOUNDS."""
#     if not sxx > 0:
#         return np.nan
#     return float(np.clip(sxy / sxx, *KE_BOUNDS))


# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index().loc[T0:T1]
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_inputs() -> dict:
#     """Aligned arrays (months x basins) and period masks."""
#     P = load_monthly("P_SACSMA.feather")          # SAC-SMA RAIM (rain + snowmelt)
#     Ep = load_monthly("PET_SACSMA.feather")
#     Es = load_monthly("ET_SACSMA.feather")        # channel 1 only
#     Qs = load_monthly("Q_SACSMA.feather")         # calibration target (SAC-SMA MOD_RUN)
#     Q = load_monthly("Q_USGS.feather")            # evaluation only
#     frames = (P, Ep, Es, Qs, Q)
#     basins = sorted(set.intersection(*(set(f.columns) for f in frames)))
#     idx = P.index
#     if len(idx) != 180 or not all(idx.equals(f.index) for f in frames):
#         raise ValueError("P, PET, ET_SACSMA, Q_SACSMA and Q_USGS must share the same 180 months "
#                          "(2000-01 to 2014-12).")
#     print(f"Inputs: {len(basins)} basins x {len(idx)} months", flush=True)
#     return {"P": P[basins].to_numpy(), "Ep": Ep[basins].to_numpy(), "ETs": Es[basins].to_numpy(),
#             "Qcal": Qs[basins].to_numpy(), "Q": Q[basins].to_numpy(),
#             "basins": basins, "col": {b: i for i, b in enumerate(basins)},
#             "idx": idx,
#             "cal": np.asarray((idx >= CAL[0]) & (idx <= CAL[1])),
#             "val": np.asarray((idx >= VAL[0]) & (idx <= VAL[1]))}


# _D: dict = {}


# def init_worker(d: dict) -> None:
#     _D.update(d)


# def channel1_run(b: str, x: dict) -> dict:
#     """Channel-1 run of basin b (SAC-SMA ET given) with parameters x (worker data)."""
#     j = _D["col"][b]
#     return simulate(_D["P"][:, j], _D["Ep"][:, j], make_params(x), "SACSMA", _D["ETs"][:, j])


# def channel1_metrics(b: str, x: dict) -> dict:
#     """KGE (against MOD_RUN), Ke sums and ET-cap fraction of the channel-1 run of basin b."""
#     j = _D["col"][b]
#     out = channel1_run(b, x)
#     c, v = _D["cal"], _D["val"]
#     Q, ETs, Ep = _D["Qcal"][:, j], _D["ETs"][:, j], _D["Ep"][:, j]
#     sxy, sxx = ke_terms(ETs, Ep, out["S2"], x["Smax"], c)
#     m = c & np.isfinite(ETs)
#     return {"KGE_cal": kge_2012(Q[c], out["Q"][c]), "KGE_val": kge_2012(Q[v], out["Q"][v]),
#             "sxy": sxy, "sxx": sxx,
#             "frac_ET_capped": float(np.mean(ETs[m] > out["S2"][m] + 1e-9)) if m.any() else np.nan}


# # --------------------------------------------------------------------------------------
# # SpotPY model class (channel 1)
# # --------------------------------------------------------------------------------------
# class TwoStoreModel_SCE:
#     def __init__(self, P, Ep, ETs, Q_obs):
#         self.P, self.Ep, self.ETs = P, Ep, ETs
#         self.cal = _D["cal"]
#         self.Q_cal = Q_obs[self.cal]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in CAL_PARAMS])

#     def simulation(self, x):
#         p = make_params(dict(zip(CAL_PARAMS, map(float, x))))
#         return simulate_q(self.P, self.Ep, p, "SACSMA", self.ETs)[self.cal].tolist()

#     def evaluation(self):
#         return self.Q_cal.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge_2012(evaluation, simulation)
#         return 1.0 - k if np.isfinite(k) else 1e6     # SCE-UA minimizes 1 - KGE


# # --------------------------------------------------------------------------------------
# # Basin calibration worker
# # --------------------------------------------------------------------------------------
# def worker_calibrate_basin(b: str) -> tuple[str, dict | None]:
#     j = _D["col"][b]
#     P, Ep, ETs, Q = _D["P"][:, j], _D["Ep"][:, j], _D["ETs"][:, j], _D["Qcal"][:, j]
#     if np.isfinite(Q[_D["cal"]]).sum() < MIN_VALID_MONTHS:
#         return b, None

#     sampler = spotpy.algorithms.sceua(TwoStoreModel_SCE(P, Ep, ETs, Q),
#                                       dbname="sce_basin", dbformat="ram",
#                                       save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(REPS, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)

#     x = {n: float(res["par" + n][i]) for n in CAL_PARAMS}
#     m = channel1_metrics(b, x)
#     ke_ls = m["sxy"] / m["sxx"] if m["sxx"] > 0 else np.nan
#     return b, {**x, "Ke": ke_from_terms(m["sxy"], m["sxx"]), "Ke_unbounded": float(ke_ls), "KGE_cal": float(m["KGE_cal"]), "KGE_val": float(m["KGE_val"]),
#                "frac_ET_capped": m["frac_ET_capped"], "n_evals": int(sampler.status.rep)}


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--workers", type=int,
#                     default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
#     a = ap.parse_args()
#     os.makedirs(OUT_DIR, exist_ok=True)
#     print(f"Basin-level PHM calibration (channel 1: SAC-SMA ET given) | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     results, t = {}, time.time()
#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         for n, (b, out) in enumerate(pool.imap_unordered(worker_calibrate_basin, d["basins"]), 1):
#             if out is not None:
#                 results[b] = out
#             if n % 25 == 0 or n == len(d["basins"]):
#                 print(f"  {n}/{len(d['basins'])} basins ({time.time() - t:.0f} s)", flush=True)

#     df = pd.DataFrame.from_dict(results, orient="index").sort_index()
#     df.index.name = "Basin"
#     print(f"\nCalibrated {len(df)}/{len(d['basins'])} basins (channel 1, Q against SAC-SMA MOD_RUN)")
#     print(f"  median KGE cal (2001-2009) {df['KGE_cal'].median():.3f} | "
#           f"val (2010-2014) {df['KGE_val'].median():.3f}")
#     print(f"  median Ke {df['Ke'].median():.3f} | basins with Ke = 1 (least-squares value above 1): "
#           f"{(df['Ke_unbounded'] > 1).sum()}")
#     print(f"  months with ET_SACSMA > S2 (ET = S2): median fraction {df['frac_ET_capped'].median():.3f} | "
#           f"basins above 0.05: {(df['frac_ET_capped'] > 0.05).sum()}", flush=True)

#     csv_path = os.path.join(OUT_DIR, "final_calibrated_params_with_KGE_PHM.csv")
#     with open(PARAM_FILE, "w") as f:
#         json.dump(results, f, indent=2)
#     df.round(4).to_csv(csv_path)
#     print(f"\nSaved {PARAM_FILE}\nSaved {csv_path}")


# if __name__ == "__main__":
#     main()











# # calibration.py
# """
# Basin-level SCE-UA calibration of the PHM two-store model (src/model.py) against
# monthly USGS streamflow, outside DA; one parameter set per basin.

# The PHM is calibrated separately with each ET formulation (--et), so that every
# scenario runs with parameters fitted to its own ET:
#     --et BASE    E = Ke * Ep * min(1, S / (0.3 Smax))^2 (PET scaling with soil-moisture stress)
#                  parameters Smax, Kperc, Kb, Cqq, Ke          -> used by BASE
#     --et BUDYKO  Horton Index ET (Abeshu & Li, 2021, Eq. 13) solved inside the PHM
#                  parameters Smax, Kperc, Kb, Cqq, lam         -> used by BUDYKO and BUDYKO_DA
#                  (lambda is calibrated together with the PHM parameters, so the Horton
#                  Index it is fitted to is the one the model computes; no external data)

# Inputs (mm/month, 2000-2014)
#     data/processed/P_SACSMA.feather    CAMELS SAC-SMA RAIM (rain + snowmelt)
#     data/processed/PET_SACSMA.feather  CAMELS SAC-SMA PET
#     data/processed/Q_USGS.feather      CAMELS USGS streamflow

# Set-up
#     Warm-up      first 12 months cycled 5 times (initial S = 0.5 Smax, G = 0)
#     Calibration  2001-2009;  validation 2010-2014 (2000 excluded)
#     Objective    KGE-2012 (Kling et al., 2012) on monthly Q; missing months skipped
#     Optimizer    spotpy.algorithms.sceua (Duan et al., 1992), ngs = 10,
#                  up to REPS evaluations, fixed random seed

# Run
#     python -u scripts/calibration.py --et BASE
#     python -u scripts/calibration.py --et BUDYKO
# Outputs
#     SCE_cal_params/final_calibrated_params_<ET>.json
#     SCE_cal_params/final_calibrated_params_with_KGE_<ET>.csv
# """

# from __future__ import annotations

# import argparse
# import contextlib
# import io
# import json
# import os
# import sys
# import time
# from multiprocessing import get_context

# import numpy as np
# import pandas as pd
# import spotpy

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# from src.model import ModelParams, run_model  # noqa: E402

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_cal_params")

# T0, T1 = "2000-01-01", "2014-12-31"
# CAL = ("2001-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# WARMUP_CYCLES = 5
# MIN_VALID_MONTHS = 24

# BOUNDS = {                      # mm and mm/month units
#     "Smax":  (10.0, 1000.0),
#     "Kperc": (0.01, 0.99),
#     "Kb":    (0.001, 0.99),
#     "Cqq":   (0.0, 1.0),
#     "Ke":    (0.01, 1.0),       # manuscript: 0 < ke <= 1 (ET <= PET)
#     "lam":   (0.0, 1.0),        # Horton Index lambda (Abeshu & Li, 2021): 0 <= lambda <= 1
# }
# PARAMS = {"BASE":   ["Smax", "Kperc", "Kb", "Cqq", "Ke"],
#           "BUDYKO": ["Smax", "Kperc", "Kb", "Cqq", "lam"]}

# REPS, NGS, KSTOP, PCENTO, PEPS = 5000, 10, 30, 1e-4, 1e-4
# SEED = 42


# # --------------------------------------------------------------------------------------
# # Shared helpers (also used by calibration_global.py)
# # --------------------------------------------------------------------------------------
# def kge_2012(evaluation, simulation) -> float:
#     """KGE-2012 (Kling et al., 2012): r, gamma = CV ratio, beta = mean ratio."""
#     e = np.asarray(evaluation, dtype=float)
#     s = np.asarray(simulation, dtype=float)
#     m = np.isfinite(e) & np.isfinite(s)
#     e, s = e[m], s[m]
#     if e.size < MIN_VALID_MONTHS:
#         return np.nan
#     me, ms, se, ss = e.mean(), s.mean(), e.std(), s.std()
#     if me <= 0 or ms <= 0 or se == 0 or ss == 0:
#         return np.nan
#     r = np.corrcoef(e, s)[0, 1]
#     gamma = (ss / ms) / (se / me)
#     beta = ms / me
#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# def make_params(x: dict, lam: float = np.nan) -> ModelParams:
#     """PHM parameters from a parameter dict; lambda is taken from x["lam"] (BUDYKO)."""
#     return ModelParams(Smax=x["Smax"], Kperc=x["Kperc"], Kb=x["Kb"], Cqq=x["Cqq"],
#                        lam=x.get("lam", lam), Ke=x.get("Ke", np.nan))


# def simulate(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> dict:
#     """Warm-up by cycling the first 12 months, then run 2000-2014; returns all states and fluxes."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return run_model(P, Ep, p, S, G, scenario)


# def simulate_q(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> np.ndarray:
#     return simulate(P, Ep, p, scenario)["Q"]


# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index().loc[T0:T1]
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_inputs() -> dict:
#     """Aligned arrays (months x basins) and period masks."""
#     P = load_monthly("P_SACSMA.feather")
#     Ep = load_monthly("PET_SACSMA.feather")
#     Q = load_monthly("Q_USGS.feather")
#     basins = sorted(set(P.columns) & set(Ep.columns) & set(Q.columns))
#     idx = P.index
#     if len(idx) != 180 or not idx.equals(Ep.index) or not idx.equals(Q.index):
#         raise ValueError("P, PET and Q must share the same 180 months (2000-01 to 2014-12).")
#     print(f"Inputs: {len(basins)} basins x {len(idx)} months", flush=True)
#     return {"P": P[basins].to_numpy(), "Ep": Ep[basins].to_numpy(), "Q": Q[basins].to_numpy(),
#             "basins": basins, "col": {b: i for i, b in enumerate(basins)},
#             "idx": idx,
#             "cal": np.asarray((idx >= CAL[0]) & (idx <= CAL[1])),
#             "val": np.asarray((idx >= VAL[0]) & (idx <= VAL[1]))}


# _D: dict = {}


# def init_worker(d: dict) -> None:
#     _D.update(d)


# def basin_metrics(b: str, x: dict, lam: float, scenario: str) -> tuple[float, float]:
#     """KGE-2012 in calibration and validation periods for basin b (uses worker data)."""
#     j = _D["col"][b]
#     q = simulate_q(_D["P"][:, j], _D["Ep"][:, j], make_params(x, lam), scenario)
#     Q = _D["Q"][:, j]
#     return kge_2012(Q[_D["cal"]], q[_D["cal"]]), kge_2012(Q[_D["val"]], q[_D["val"]])


# # --------------------------------------------------------------------------------------
# # SpotPY model class
# # --------------------------------------------------------------------------------------
# class TwoStoreModel_SCE:
#     def __init__(self, P, Ep, Q_obs, lam, scenario):
#         self.P, self.Ep, self.lam, self.scenario = P, Ep, lam, scenario
#         self.cal = _D["cal"]
#         self.Q_cal = Q_obs[self.cal]
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         p = make_params(dict(zip(self.names, map(float, x))), self.lam)
#         return simulate_q(self.P, self.Ep, p, self.scenario)[self.cal].tolist()

#     def evaluation(self):
#         return self.Q_cal.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge_2012(evaluation, simulation)
#         return -k if np.isfinite(k) else 9999.0       # SCE-UA minimizes


# # --------------------------------------------------------------------------------------
# # Basin calibration worker
# # --------------------------------------------------------------------------------------
# def worker_calibrate_basin(args) -> tuple[str, dict | None]:
#     b, scenario = args
#     j = _D["col"][b]
#     P, Ep, Q = _D["P"][:, j], _D["Ep"][:, j], _D["Q"][:, j]
#     lam = np.nan                                   # BUDYKO: lambda is a calibrated parameter
#     if np.isfinite(Q[_D["cal"]]).sum() < MIN_VALID_MONTHS:
#         return b, None

#     sampler = spotpy.algorithms.sceua(TwoStoreModel_SCE(P, Ep, Q, lam, scenario),
#                                       dbname="sce_basin", dbformat="ram",
#                                       save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(REPS, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)

#     x = {n: float(res["par" + n][i]) for n in PARAMS[scenario]}
#     kc, kv = basin_metrics(b, x, lam, scenario)
#     out = {**x, "KGE_cal": float(kc), "KGE_val": float(kv), "n_evals": int(len(res))}
#     return b, out


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--et", choices=["BASE", "BUDYKO"], required=True)
#     ap.add_argument("--workers", type=int,
#                     default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
#     a = ap.parse_args()
#     os.makedirs(OUT_DIR, exist_ok=True)
#     print(f"Basin-level PHM calibration | ET {a.et} | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     tasks = [(b, a.et) for b in d["basins"]]

#     results, t = {}, time.time()
#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         for n, (b, out) in enumerate(pool.imap_unordered(worker_calibrate_basin, tasks), 1):
#             if out is not None:
#                 results[b] = out
#             if n % 25 == 0 or n == len(tasks):
#                 print(f"  {n}/{len(tasks)} basins ({time.time() - t:.0f} s)", flush=True)

#     df = pd.DataFrame.from_dict(results, orient="index").sort_index()
#     df.index.name = "Basin"
#     print(f"\nCalibrated {len(df)}/{len(tasks)} basins")
#     print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#     print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")

#     json_path = os.path.join(OUT_DIR, f"final_calibrated_params_{a.et}.json")
#     csv_path = os.path.join(OUT_DIR, f"final_calibrated_params_with_KGE_{a.et}.csv")
#     with open(json_path, "w") as f:
#         json.dump(results, f, indent=2)
#     df.round(4).to_csv(csv_path)
#     print(f"\nSaved {json_path}\nSaved {csv_path}")


# if __name__ == "__main__":
#     main()








# # calibration.py
# """
# Basin-level SCE-UA calibration of the PHM two-store model (src/model.py) against
# monthly USGS streamflow, outside DA; one parameter set per basin.

# The PHM is calibrated separately with each ET formulation (--et), so that every
# scenario runs with parameters fitted to its own ET:
#     --et BASE    E = Ke * Ep * min(1, S / (0.3 Smax))^2 (PET scaling with soil-moisture stress)
#                  parameters Smax, Kperc, Kb, Cqq, Ke          -> used by BASE
#     --et BUDYKO  Horton Index ET (Abeshu & Li, 2021, Eq. 13), lambda fixed per basin
#                  parameters Smax, Kperc, Kb, Cqq              -> used by BUDYKO and BUDYKO_DA

# Inputs (mm/month, 2000-2014)
#     data/processed/P_SACSMA.feather    CAMELS SAC-SMA RAIM (rain + snowmelt)
#     data/processed/PET_SACSMA.feather  CAMELS SAC-SMA PET
#     data/processed/Q_USGS.feather      CAMELS USGS streamflow

# Set-up
#     Warm-up      first 12 months cycled 5 times (initial S = 0.5 Smax, G = 0)
#     Calibration  2001-2009;  validation 2010-2014 (2000 excluded)
#     Objective    KGE-2012 (Kling et al., 2012) on monthly Q; missing months skipped
#     Optimizer    spotpy.algorithms.sceua (Duan et al., 1992), ngs = 10,
#                  up to REPS evaluations, fixed random seed

# Run
#     python -u scripts/calibration.py --et BASE
#     python -u scripts/calibration.py --et BUDYKO
# Outputs
#     SCE_cal_params/final_calibrated_params_<ET>.json
#     SCE_cal_params/final_calibrated_params_with_KGE_<ET>.csv
# """

# from __future__ import annotations

# import argparse
# import contextlib
# import io
# import json
# import os
# import sys
# import time
# from multiprocessing import get_context

# import numpy as np
# import pandas as pd
# import spotpy

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# from src.model import ModelParams, run_model  # noqa: E402

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# LAMBDA_FILE = os.path.join(PROJECT_ROOT, "SCE_HI_params", "HI_lambda_calibrated_SACSMA.json")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_cal_params")

# T0, T1 = "2000-01-01", "2014-12-31"
# CAL = ("2001-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# WARMUP_CYCLES = 5
# MIN_VALID_MONTHS = 24

# BOUNDS = {                      # mm and mm/month units
#     "Smax":  (10.0, 1000.0),
#     "Kperc": (0.01, 0.99),
#     "Kb":    (0.001, 0.99),
#     "Cqq":   (0.0, 1.0),
#     "Ke":    (0.01, 1.0),       # manuscript: 0 < ke <= 1 (ET <= PET)
# }
# PARAMS = {"BASE":   ["Smax", "Kperc", "Kb", "Cqq", "Ke"],
#           "BUDYKO": ["Smax", "Kperc", "Kb", "Cqq"]}

# REPS, NGS, KSTOP, PCENTO, PEPS = 5000, 10, 30, 1e-4, 1e-4
# SEED = 42


# # --------------------------------------------------------------------------------------
# # Shared helpers (also used by calibration_global.py)
# # --------------------------------------------------------------------------------------
# def kge_2012(evaluation, simulation) -> float:
#     """KGE-2012 (Kling et al., 2012): r, gamma = CV ratio, beta = mean ratio."""
#     e = np.asarray(evaluation, dtype=float)
#     s = np.asarray(simulation, dtype=float)
#     m = np.isfinite(e) & np.isfinite(s)
#     e, s = e[m], s[m]
#     if e.size < MIN_VALID_MONTHS:
#         return np.nan
#     me, ms, se, ss = e.mean(), s.mean(), e.std(), s.std()
#     if me <= 0 or ms <= 0 or se == 0 or ss == 0:
#         return np.nan
#     r = np.corrcoef(e, s)[0, 1]
#     gamma = (ss / ms) / (se / me)
#     beta = ms / me
#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# def make_params(x: dict, lam: float) -> ModelParams:
#     return ModelParams(Smax=x["Smax"], Kperc=x["Kperc"], Kb=x["Kb"], Cqq=x["Cqq"],
#                        lam=lam, Ke=x.get("Ke", np.nan))


# def simulate(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> dict:
#     """Warm-up by cycling the first 12 months, then run 2000-2014; returns all states and fluxes."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return run_model(P, Ep, p, S, G, scenario)


# def simulate_q(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> np.ndarray:
#     return simulate(P, Ep, p, scenario)["Q"]


# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index().loc[T0:T1]
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_inputs() -> dict:
#     """Aligned arrays (months x basins), period masks and per-basin lambda."""
#     P = load_monthly("P_SACSMA.feather")
#     Ep = load_monthly("PET_SACSMA.feather")
#     Q = load_monthly("Q_USGS.feather")
#     basins = sorted(set(P.columns) & set(Ep.columns) & set(Q.columns))
#     idx = P.index
#     if len(idx) != 180 or not idx.equals(Ep.index) or not idx.equals(Q.index):
#         raise ValueError("P, PET and Q must share the same 180 months (2000-01 to 2014-12).")
#     with open(LAMBDA_FILE) as f:
#         lam = {k.zfill(8): float(v) for k, v in json.load(f).items()}
#     print(f"Inputs: {len(basins)} basins x {len(idx)} months", flush=True)
#     return {"P": P[basins].to_numpy(), "Ep": Ep[basins].to_numpy(), "Q": Q[basins].to_numpy(),
#             "basins": basins, "col": {b: i for i, b in enumerate(basins)}, "lam": lam,
#             "idx": idx,
#             "cal": np.asarray((idx >= CAL[0]) & (idx <= CAL[1])),
#             "val": np.asarray((idx >= VAL[0]) & (idx <= VAL[1]))}


# _D: dict = {}


# def init_worker(d: dict) -> None:
#     _D.update(d)


# def basin_metrics(b: str, x: dict, lam: float, scenario: str) -> tuple[float, float]:
#     """KGE-2012 in calibration and validation periods for basin b (uses worker data)."""
#     j = _D["col"][b]
#     q = simulate_q(_D["P"][:, j], _D["Ep"][:, j], make_params(x, lam), scenario)
#     Q = _D["Q"][:, j]
#     return kge_2012(Q[_D["cal"]], q[_D["cal"]]), kge_2012(Q[_D["val"]], q[_D["val"]])


# # --------------------------------------------------------------------------------------
# # SpotPY model class
# # --------------------------------------------------------------------------------------
# class TwoStoreModel_SCE:
#     def __init__(self, P, Ep, Q_obs, lam, scenario):
#         self.P, self.Ep, self.lam, self.scenario = P, Ep, lam, scenario
#         self.cal = _D["cal"]
#         self.Q_cal = Q_obs[self.cal]
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         p = make_params(dict(zip(self.names, map(float, x))), self.lam)
#         return simulate_q(self.P, self.Ep, p, self.scenario)[self.cal].tolist()

#     def evaluation(self):
#         return self.Q_cal.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge_2012(evaluation, simulation)
#         return -k if np.isfinite(k) else 9999.0       # SCE-UA minimizes


# # --------------------------------------------------------------------------------------
# # Basin calibration worker
# # --------------------------------------------------------------------------------------
# def worker_calibrate_basin(args) -> tuple[str, dict | None]:
#     b, scenario = args
#     j = _D["col"][b]
#     P, Ep, Q = _D["P"][:, j], _D["Ep"][:, j], _D["Q"][:, j]
#     lam = _D["lam"].get(b, np.nan)

#     if scenario == "BUDYKO" and not np.isfinite(lam):
#         return b, None
#     if np.isfinite(Q[_D["cal"]]).sum() < MIN_VALID_MONTHS:
#         return b, None

#     sampler = spotpy.algorithms.sceua(TwoStoreModel_SCE(P, Ep, Q, lam, scenario),
#                                       dbname="sce_basin", dbformat="ram",
#                                       save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(REPS, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)

#     x = {n: float(res["par" + n][i]) for n in PARAMS[scenario]}
#     kc, kv = basin_metrics(b, x, lam, scenario)
#     out = {**x, "KGE_cal": float(kc), "KGE_val": float(kv), "n_evals": int(len(res))}
#     if scenario == "BUDYKO":
#         out["lambda"] = float(lam)
#     return b, out


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--et", choices=["BASE", "BUDYKO"], required=True)
#     ap.add_argument("--workers", type=int,
#                     default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
#     a = ap.parse_args()
#     os.makedirs(OUT_DIR, exist_ok=True)
#     print(f"Basin-level PHM calibration | ET {a.et} | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     tasks = [(b, a.et) for b in d["basins"]]

#     results, t = {}, time.time()
#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         for n, (b, out) in enumerate(pool.imap_unordered(worker_calibrate_basin, tasks), 1):
#             if out is not None:
#                 results[b] = out
#             if n % 25 == 0 or n == len(tasks):
#                 print(f"  {n}/{len(tasks)} basins ({time.time() - t:.0f} s)", flush=True)

#     df = pd.DataFrame.from_dict(results, orient="index").sort_index()
#     df.index.name = "Basin"
#     print(f"\nCalibrated {len(df)}/{len(tasks)} basins")
#     print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#     print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")

#     json_path = os.path.join(OUT_DIR, f"final_calibrated_params_{a.et}.json")
#     csv_path = os.path.join(OUT_DIR, f"final_calibrated_params_with_KGE_{a.et}.csv")
#     with open(json_path, "w") as f:
#         json.dump(results, f, indent=2)
#     df.round(4).to_csv(csv_path)
#     print(f"\nSaved {json_path}\nSaved {csv_path}")


# if __name__ == "__main__":
#     main()













# # calibration.py
# """
# Basin-level SCE-UA calibration of the PHM two-store model (src/model.py) against
# monthly USGS streamflow, outside DA; one parameter set per basin.

# The PHM is calibrated once with its own storage-dependent ET
# (E = Ke * Ep * min(1, S / (LP * Smax)), HBV form; Bergstrom, 1995).
# Parameters: Smax, Kperc, Kb, Cqq, Ke, LP.
# The same parameters are used by all scenarios (BASE, BUDYKO, BUDYKO_DA);
# BUDYKO replaces only the ET equation (Horton Index with calibrated lambda).

# Inputs (mm/month, 2000-2014)
#     data/processed/P_SACSMA.feather    CAMELS SAC-SMA RAIM (rain + snowmelt)
#     data/processed/PET_SACSMA.feather  CAMELS SAC-SMA PET
#     data/processed/Q_USGS.feather      CAMELS USGS streamflow

# Set-up
#     Warm-up      first 12 months cycled 5 times (initial S = 0.5 Smax, G = 0)
#     Calibration  2001-2009;  validation 2010-2014 (2000 excluded)
#     Objective    KGE-2012 (Kling et al., 2012) on monthly Q; missing months skipped
#     Optimizer    spotpy.algorithms.sceua (Duan et al., 1992), ngs = 10,
#                  up to REPS evaluations, fixed random seed

# Run
#     python -u scripts/calibration.py
# Outputs
#     SCE_cal_params/final_calibrated_params.json
#     SCE_cal_params/final_calibrated_params_with_KGE.csv
# """

# from __future__ import annotations

# import argparse
# import contextlib
# import io
# import json
# import os
# import sys
# import time
# from multiprocessing import get_context

# import numpy as np
# import pandas as pd
# import spotpy

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# from src.model import ModelParams, run_model  # noqa: E402

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# LAMBDA_FILE = os.path.join(PROJECT_ROOT, "SCE_HI_params", "HI_lambda_calibrated_SACSMA.json")
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_cal_params")

# T0, T1 = "2000-01-01", "2014-12-31"
# CAL = ("2001-01-01", "2009-12-31")
# VAL = ("2010-01-01", "2014-12-31")
# WARMUP_CYCLES = 5
# MIN_VALID_MONTHS = 24

# BOUNDS = {                      # mm and mm/month units
#     "Smax":  (10.0, 1000.0),
#     "Kperc": (0.01, 0.99),
#     "Kb":    (0.001, 0.99),
#     "Cqq":   (0.0, 1.0),
#     "Ke":    (0.3, 1.5),
#     "LP":    (0.1, 1.0),
# }
# PARAMS = {"BASE":   ["Smax", "Kperc", "Kb", "Cqq", "Ke", "LP"],
#           "BUDYKO": ["Smax", "Kperc", "Kb", "Cqq"]}

# REPS, NGS, KSTOP, PCENTO, PEPS = 5000, 10, 30, 1e-4, 1e-4
# SEED = 42
# CAL_SCENARIO = "BASE"           # PHM calibrated with its own storage-dependent ET


# # --------------------------------------------------------------------------------------
# # Shared helpers (also used by calibration_global.py)
# # --------------------------------------------------------------------------------------
# def kge_2012(evaluation, simulation) -> float:
#     """KGE-2012 (Kling et al., 2012): r, gamma = CV ratio, beta = mean ratio."""
#     e = np.asarray(evaluation, dtype=float)
#     s = np.asarray(simulation, dtype=float)
#     m = np.isfinite(e) & np.isfinite(s)
#     e, s = e[m], s[m]
#     if e.size < MIN_VALID_MONTHS:
#         return np.nan
#     me, ms, se, ss = e.mean(), s.mean(), e.std(), s.std()
#     if me <= 0 or ms <= 0 or se == 0 or ss == 0:
#         return np.nan
#     r = np.corrcoef(e, s)[0, 1]
#     gamma = (ss / ms) / (se / me)
#     beta = ms / me
#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# def make_params(x: dict, lam: float) -> ModelParams:
#     return ModelParams(Smax=x["Smax"], Kperc=x["Kperc"], Kb=x["Kb"], Cqq=x["Cqq"],
#                        lam=lam, Ke=x.get("Ke", 1.0), LP=x.get("LP", 0.7))


# def simulate(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> dict:
#     """Warm-up by cycling the first 12 months, then run 2000-2014; returns all states and fluxes."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return run_model(P, Ep, p, S, G, scenario)


# def simulate_q(P: np.ndarray, Ep: np.ndarray, p: ModelParams, scenario: str) -> np.ndarray:
#     return simulate(P, Ep, p, scenario)["Q"]


# def load_monthly(name: str) -> pd.DataFrame:
#     df = pd.read_feather(os.path.join(DATA_DIR, name))
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date").sort_index().loc[T0:T1]
#     df.columns = df.columns.astype(str).str.zfill(8)
#     return df.astype(float)


# def load_inputs() -> dict:
#     """Aligned arrays (months x basins), period masks and per-basin lambda."""
#     P = load_monthly("P_SACSMA.feather")
#     Ep = load_monthly("PET_SACSMA.feather")
#     Q = load_monthly("Q_USGS.feather")
#     basins = sorted(set(P.columns) & set(Ep.columns) & set(Q.columns))
#     idx = P.index
#     if len(idx) != 180 or not idx.equals(Ep.index) or not idx.equals(Q.index):
#         raise ValueError("P, PET and Q must share the same 180 months (2000-01 to 2014-12).")
#     with open(LAMBDA_FILE) as f:
#         lam = {k.zfill(8): float(v) for k, v in json.load(f).items()}
#     print(f"Inputs: {len(basins)} basins x {len(idx)} months", flush=True)
#     return {"P": P[basins].to_numpy(), "Ep": Ep[basins].to_numpy(), "Q": Q[basins].to_numpy(),
#             "basins": basins, "col": {b: i for i, b in enumerate(basins)}, "lam": lam,
#             "idx": idx,
#             "cal": np.asarray((idx >= CAL[0]) & (idx <= CAL[1])),
#             "val": np.asarray((idx >= VAL[0]) & (idx <= VAL[1]))}


# _D: dict = {}


# def init_worker(d: dict) -> None:
#     _D.update(d)


# def basin_metrics(b: str, x: dict, lam: float, scenario: str) -> tuple[float, float]:
#     """KGE-2012 in calibration and validation periods for basin b (uses worker data)."""
#     j = _D["col"][b]
#     q = simulate_q(_D["P"][:, j], _D["Ep"][:, j], make_params(x, lam), scenario)
#     Q = _D["Q"][:, j]
#     return kge_2012(Q[_D["cal"]], q[_D["cal"]]), kge_2012(Q[_D["val"]], q[_D["val"]])


# # --------------------------------------------------------------------------------------
# # SpotPY model class
# # --------------------------------------------------------------------------------------
# class TwoStoreModel_SCE:
#     def __init__(self, P, Ep, Q_obs, lam, scenario):
#         self.P, self.Ep, self.lam, self.scenario = P, Ep, lam, scenario
#         self.cal = _D["cal"]
#         self.Q_cal = Q_obs[self.cal]
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         p = make_params(dict(zip(self.names, map(float, x))), self.lam)
#         return simulate_q(self.P, self.Ep, p, self.scenario)[self.cal].tolist()

#     def evaluation(self):
#         return self.Q_cal.tolist()

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = kge_2012(evaluation, simulation)
#         return -k if np.isfinite(k) else 9999.0       # SCE-UA minimizes


# # --------------------------------------------------------------------------------------
# # Basin calibration worker
# # --------------------------------------------------------------------------------------
# def worker_calibrate_basin(args) -> tuple[str, dict | None]:
#     b, scenario = args
#     j = _D["col"][b]
#     P, Ep, Q = _D["P"][:, j], _D["Ep"][:, j], _D["Q"][:, j]
#     lam = _D["lam"].get(b, np.nan)

#     if scenario == "BUDYKO" and not np.isfinite(lam):
#         return b, None
#     if np.isfinite(Q[_D["cal"]]).sum() < MIN_VALID_MONTHS:
#         return b, None

#     sampler = spotpy.algorithms.sceua(TwoStoreModel_SCE(P, Ep, Q, lam, scenario),
#                                       dbname="sce_basin", dbformat="ram",
#                                       save_sim=False, random_state=SEED)
#     with contextlib.redirect_stdout(io.StringIO()):
#         sampler.sample(REPS, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#         res = sampler.getdata()
#         i, _ = spotpy.analyser.get_minlikeindex(res)

#     x = {n: float(res["par" + n][i]) for n in PARAMS[scenario]}
#     kc, kv = basin_metrics(b, x, lam, scenario)
#     out = {**x, "KGE_cal": float(kc), "KGE_val": float(kv), "n_evals": int(len(res))}
#     if scenario == "BUDYKO":
#         out["lambda"] = float(lam)
#     return b, out


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--workers", type=int,
#                     default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
#     a = ap.parse_args()
#     os.makedirs(OUT_DIR, exist_ok=True)
#     print(f"Basin-level PHM calibration | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     tasks = [(b, CAL_SCENARIO) for b in d["basins"]]

#     results, t = {}, time.time()
#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         for n, (b, out) in enumerate(pool.imap_unordered(worker_calibrate_basin, tasks), 1):
#             if out is not None:
#                 results[b] = out
#             if n % 25 == 0 or n == len(tasks):
#                 print(f"  {n}/{len(tasks)} basins ({time.time() - t:.0f} s)", flush=True)

#     df = pd.DataFrame.from_dict(results, orient="index").sort_index()
#     df.index.name = "Basin"
#     print(f"\nCalibrated {len(df)}/{len(tasks)} basins")
#     print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#     print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")

#     json_path = os.path.join(OUT_DIR, "final_calibrated_params.json")
#     csv_path = os.path.join(OUT_DIR, "final_calibrated_params_with_KGE.csv")
#     with open(json_path, "w") as f:
#         json.dump(results, f, indent=2)
#     df.round(4).to_csv(csv_path)
#     print(f"\nSaved {json_path}\nSaved {csv_path}")


# if __name__ == "__main__":
#     main()














# # calibration.py
# import os
# import sys

# # Ensure project root path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# import json
# import warnings
# import numpy as np
# import pandas as pd
# import spotpy


# from typing import Dict, Any, Tuple, Optional
# from multiprocessing import cpu_count, get_context

# from src.model import ModelParams, two_store_model_step
# from src.metrics import calculate_nse  # calculate_kge not used anymore (we use kge_2012)

# warnings.filterwarnings(
#     "ignore",
#     category=RuntimeWarning,
#     message="invalid value encountered in true_divide"
# )

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# # Repetitions for SCE-UA (adaptive strategy)
# REPS_FAST = 5
# REPS_SLOW = 10

# # Parameter bounds
# Smax_min, Smax_max = 0.02, 500
# fS0_min, fS0_max = 0.01, 0.99
# fG0_min, fG0_max = 0.00, 0.99
# Gmaxfac_min, Gmaxfac_max = 1.0, 100.0


# # --------------------------------------------------------------------------------------
# # Utility: Ensure JSON-safe serialization
# # --------------------------------------------------------------------------------------
# def clean_dict_for_json(data: Dict[str, Any]) -> Dict[str, Any]:
#     cleaned = {}
#     for k, v in data.items():
#         if isinstance(v, dict):
#             cleaned[k] = clean_dict_for_json(v)
#         elif isinstance(v, (np.float32, np.float64)):
#             cleaned[k] = float(v)
#         elif isinstance(v, (np.int32, np.int64)):
#             cleaned[k] = int(v)
#         else:
#             cleaned[k] = v
#     return cleaned


# # --------------------------------------------------------------------------------------
# # KGE (2012) — robust implementation
# # --------------------------------------------------------------------------------------
# def kge_2012(evaluation, simulation, eps=1e-12):
#     evaluation = np.asarray(evaluation, dtype=np.float64)
#     simulation = np.asarray(simulation, dtype=np.float64)

#     obs_mean = np.mean(evaluation)
#     sim_mean = np.mean(simulation)

#     obs_std = np.std(evaluation)
#     sim_std = np.std(simulation)

#     # correlation
#     r_num = np.sum((simulation - sim_mean) * (evaluation - obs_mean))
#     r_den = np.sqrt(
#         np.sum((simulation - sim_mean) ** 2) *
#         np.sum((evaluation - obs_mean) ** 2)
#     )
#     r = r_num / (r_den + eps)

#     # bias ratio
#     beta = (sim_mean + eps) / (obs_mean + eps)

#     # variability ratio (CV ratio)
#     gamma = (sim_std / (sim_mean + eps)) / ((obs_std / (obs_mean + eps)) + eps)

#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# # --------------------------------------------------------------------------------------
# # Forward model
# # --------------------------------------------------------------------------------------
# def run_forward_model(
#     P_data: np.ndarray,
#     PET_data: np.ndarray,
#     Q_obs: np.ndarray,
#     initial_state: tuple,
#     params: ModelParams,
#     gmax_factor: float,
# ) -> tuple:
#     """
#     Run monthly forward simulation.
#     Returns simulated + observed series with spin-up removed and valid-mask applied.
#     """
#     nmonths = len(P_data)
#     S_curr, G_curr = initial_state
#     Q_sim = np.zeros(nmonths)

#     S_cap = max(params.Smax, 1e-9)
#     G_cap = max(gmax_factor * params.Smax, 1e-9)

#     for t in range(nmonths):
#         P_t = np.nan_to_num(max(P_data[t], 0.0))
#         PET_t = np.nan_to_num(max(PET_data[t], 0.0))

#         try:
#             S_next, G_next, _, Q_t, *_ = two_store_model_step(
#                 S_curr, G_curr, P_t, PET_t, params
#             )
#         except Exception:
#             S_next, G_next, Q_t = S_curr, G_curr, 0.0

#         S_curr = np.clip(S_next, 0.0, S_cap)
#         G_curr = np.clip(G_next, 0.0, G_cap)
#         Q_sim[t] = max(Q_t, 0.0)

#     spinup = max(20, min(60, nmonths // 8))

#     Q_sim_clean = Q_sim[spinup:]
#     Q_obs_clean = Q_obs[spinup:]

#     # ✅ consistent mask: based ONLY on observed Q (already improved)
#     mask = np.isfinite(Q_obs_clean)

#     if mask.sum() < 12:
#         return np.zeros(1), np.zeros(1)

#     return Q_sim_clean[mask], Q_obs_clean[mask]


# # --------------------------------------------------------------------------------------
# # SpotPY Model Class
# # --------------------------------------------------------------------------------------
# class TwoStoreModel_SCE:
#     def __init__(self, P_data, PET_data, Q_obs, target_basin):
#         self.P_data = P_data
#         self.PET_data = PET_data
#         self.Q_obs = Q_obs
#         self.target_basin = target_basin

#     def parameters(self):
#         return spotpy.parameter.generate([
#             spotpy.parameter.Uniform(0.01, 1.0, name="Kperc"),
#             spotpy.parameter.Uniform(0.01, 1.0, name="Kb"),
#             spotpy.parameter.Uniform(0.01, 1.0, name="Ke"),
#             spotpy.parameter.Uniform(0.01, 1.0, name="Cqq"), # 10
#             spotpy.parameter.Uniform(Smax_min, Smax_max, name="Smax"),
#             spotpy.parameter.Uniform(fS0_min, fS0_max, name="fS0"),
#             spotpy.parameter.Uniform(fG0_min, fG0_max, name="fG0"),
#             spotpy.parameter.Uniform(Gmaxfac_min, Gmaxfac_max, name="Gmax_factor"),
#         ])

#     @staticmethod
#     def _mk_params(d: Dict[str, float]) -> ModelParams:
#         return ModelParams(
#             Smax=d["Smax"],
#             Kperc=d["Kperc"],
#             Kb=d["Kb"],
#             Ke=d["Ke"],
#             Cqq=d["Cqq"],
#         )

#     def simulation(self, params: Dict[str, float]):
#         S0 = params["fS0"] * params["Smax"]
#         G0 = params["fG0"] * params["Smax"]
#         mp = self._mk_params(params)

#         Q_sim, _ = run_forward_model(
#             self.P_data, self.PET_data, self.Q_obs,
#             (S0, G0), mp, params["Gmax_factor"]
#         )

#         # Keep behavior as you had it: if something goes wrong, return mean
#         return Q_sim.tolist() if len(Q_sim) > 0 else [np.nanmean(self.Q_obs)]

#     def evaluation(self):
#         Q = np.array(self.Q_obs, dtype=float)

#         nmonths = len(Q)
#         spinup = max(20, min(60, nmonths // 8))

#         Q_clean = Q[spinup:]
#         mask = np.isfinite(Q_clean)

#         if mask.sum() < 12:
#             return [np.nanmean(Q)]

#         return Q_clean[mask].tolist()

#     # -----------------------------------------------------
#     # Objective: maximize KGE-2012 on raw Q (no mixing)
#     # -----------------------------------------------------
#     def objectivefunction(self, evaluation, simulation):
#         evaluation = np.asarray(evaluation, dtype=np.float64)
#         simulation = np.asarray(simulation, dtype=np.float64)

#         # ✅ consistency checks (evaluation AND simulation)
#         if len(evaluation) < 12 or len(simulation) != len(evaluation):
#             return 9999.0
#         if not (np.all(np.isfinite(evaluation)) and np.all(np.isfinite(simulation))):
#             return 9999.0

#         eps = 1e-6
#         qobs = np.clip(evaluation, eps, None)
#         qsim = np.clip(simulation, eps, None)

#         kge = kge_2012(qobs, qsim)

#         if not np.isfinite(kge) or kge < -1.0:
#             return 9999.0

#         return -kge  # SpotPY minimizes, so maximize KGE


# # --------------------------------------------------------------------------------------
# # Basin Calibration Worker
# # --------------------------------------------------------------------------------------
# def worker_calibrate_basin(
#     target_basin: str,
#     P_data: np.ndarray,
#     PET_data: np.ndarray,
#     Q_usgs: np.ndarray,
#     reps_fast: int,
#     reps_slow: int,
# ) -> Tuple[str, Optional[Dict[str, Any]]]:

#     print(f"\n---> Calibrating Basin: {target_basin} (PID: {os.getpid()})...")

#     # NOTE: This check is very strict; keeping your logic but it's a common skip reason.
#     # If Q has any NaN, it will skip. If you want, change to "if np.all(~np.isfinite(Q_usgs))".
#     if not np.all(np.isfinite(Q_usgs)) or np.all(np.isnan(P_data)):
#         print(f" > Basin {target_basin}: invalid data. Skipping.")
#         return target_basin, None

#     model = TwoStoreModel_SCE(P_data, PET_data, Q_usgs, target_basin)
#     db_path = os.path.join(PROJECT_ROOT, "SCE_cal_params", f"sceua_{target_basin}")

#     def _run(reps):
#         sampler = spotpy.algorithms.sceua(
#             model, dbname=db_path, dbformat="csv", save_sim=False
#         )
#         sampler.sample(repetitions=reps, ngs=70, kstop=30, peps=1e-4, pcento=1e-4)
#         res = sampler.getdata()

#         if res is None or len(res) == 0:
#             return None, None

#         idx, _ = spotpy.analyser.get_minlikeindex(res)
#         return res, idx

#     try:
#         res, idx = _run(reps_fast)
#         if res is None:
#             return target_basin, None

#         # like = float(res["like1"][idx][0])
#         like = float(res["like1"][idx])
#         if like > -0.60:
#             res, idx = _run(reps_slow)
#             if res is None:
#                 return target_basin, None
#         best = {
#             k: float(res[k][idx])
#             for k in res.dtype.names
#             if k.startswith(("par", "like"))
#         }

#         par = {
#             "Kperc": best["parKperc"],
#             "Kb": best["parKb"],
#             "Ke": best["parKe"],
#             "Cqq": best["parCqq"],
#             "Smax": best["parSmax"],
#             "fS0": best["parfS0"],
#             "fG0": best["parfG0"],
#             "Gmax_factor": best["parGmax_factor"],
#         }

#         S0 = par["fS0"] * par["Smax"]
#         G0 = par["fG0"] * par["Smax"]

#         mp = ModelParams(
#             Smax=par["Smax"],
#             Kperc=par["Kperc"],
#             Kb=par["Kb"],
#             Ke=par["Ke"],
#             Cqq=par["Cqq"],
#         )

#         qsim, qobs = run_forward_model(
#             P_data, PET_data, Q_usgs, (S0, G0), mp, par["Gmax_factor"]
#         )

#         eps = 1e-6
#         qobs_c = np.clip(qobs, eps, None)
#         qsim_c = np.clip(qsim, eps, None)

#         # ✅ consistent metrics: KGE-2012 + NSE (reported only)
#         KGE = kge_2012(qobs_c, qsim_c)
#         NSE = calculate_nse(qobs_c, qsim_c)

#         output = {
#             **par,
#             "S_init": S0,
#             "G_init": G0,
#             "KGE": float(KGE),
#             "NSE": float(NSE),
#         }

#         return target_basin, clean_dict_for_json(output)

#     except Exception as e:
#         print(f"❌ Calibration failed for {target_basin}: {e}")
#         return target_basin, None

#     finally:
#         csv_path = db_path + ".csv"
#         if os.path.exists(csv_path):
#             try:
#                 os.remove(csv_path)
#             except Exception:
#                 pass


# # --------------------------------------------------------------------------------------
# # Main Execution
# # --------------------------------------------------------------------------------------
# if __name__ == "__main__":
#     print("🔄 Loading and aligning input data...")

#     DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

#     Rainf_df = pd.read_feather(os.path.join(DATA_DIR, "Rainf.feather")).set_index("Date")
#     PotEvap_df = pd.read_feather(os.path.join(DATA_DIR, "PotEvap.feather")).set_index("Date")
#     Q_usgs_df = pd.read_feather(os.path.join(DATA_DIR, "Q_USGS.feather")).set_index("Date")

#     common = list(set(Rainf_df.columns) & set(PotEvap_df.columns) & set(Q_usgs_df.columns))

#     Rainf_df = Rainf_df[common]
#     PotEvap_df = PotEvap_df[common]
#     Q_usgs_df = Q_usgs_df[common]

#     aligned = Rainf_df.index.intersection(PotEvap_df.index).intersection(Q_usgs_df.index)
#     Rainf_df = Rainf_df.loc[aligned]
#     PotEvap_df = PotEvap_df.loc[aligned]
#     Q_usgs_df = Q_usgs_df.loc[aligned]

#     TARGET_BASINS = common
#     NUM_CORES = max(1, cpu_count() - 1)
#     tasks = []

#     for basin in TARGET_BASINS:
#         try:
#             tasks.append((
#                 basin,
#                 Rainf_df[basin].values.astype(float),
#                 PotEvap_df[basin].values.astype(float),
#                 Q_usgs_df[basin].values.astype(float),
#                 REPS_FAST,
#                 REPS_SLOW,
#             ))
#         except KeyError:
#             print(f"⚠️ Skipping basin {basin} due to missing aligned data.")
#             continue

#     results = {}
#     os.makedirs(os.path.join(PROJECT_ROOT, "SCE_cal_params"), exist_ok=True)

#     with get_context("spawn").Pool(NUM_CORES) as pool:
#         for basin, out in pool.starmap(worker_calibrate_basin, tasks):
#             if out:
#                 results[basin] = out

#     output_json = os.path.join(PROJECT_ROOT, "SCE_cal_params", "final_calibrated_params.json")
#     with open(output_json, "w") as f:
#         json.dump(clean_dict_for_json(results), f, indent=2)

#     # -----------------------------------------------------
#     # Save summary table
#     # -----------------------------------------------------
#     result_rows = [
#         {"Basin": k, **v} for k, v in results.items() if v.get("KGE") is not None
#     ]

#     if result_rows:
#         df = pd.DataFrame(result_rows).round(3).sort_values("KGE", ascending=False)
#         csv_summary = os.path.join(PROJECT_ROOT, "SCE_cal_params", "final_calibrated_params_with_KGE.csv")

#         df.to_csv(csv_summary, index=False)

#         print("\n" + "=" * 80)
#         print("✅ FINAL CALIBRATED PARAMETERS WITH KGE\n")
#         print(df.to_markdown(index=False))
#         print(f"\n💾 JSON Saved: {output_json}")
#         print(f"📄 Summary Saved: {csv_summary}")

#         total = len(TARGET_BASINS)
#         good = int((df["KGE"] > 0.5).sum())
#         print(f"\n🏆 SUCCESS: {good}/{total} basins with KGE > 0.5")
#     else:
#         print("No successful calibrations to summarize.")





