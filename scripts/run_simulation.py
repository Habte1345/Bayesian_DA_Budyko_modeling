
"""
run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
"Simulation_with_BASIN_CALIB_PARAMS"), called by run_budyko_da_model.py.

Parameters per basin from channel 1 (calibration.py: PHM with SAC-SMA ET given,
calibrated against SAC-SMA MOD_RUN; Ke from the same run): one set used unchanged by all
scenarios (channel 2). lambda per basin from scripts/calibrate_hi_lambda.py
(paths.lambda_file), held fixed.

Scenarios (channel 2: the same PHM, ET from each formulation, parameters fixed)
    BASE       ET = Ke * PET * min(1, S / Smax)
    BUDYKO     Horton Index ET (Abeshu & Li, 2021, Eq. 13) with the fixed lambda and the
               PHM's own Qb
    BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py; manuscript
               Eqs. 4-12): the Base PHM ensemble is the forecast (ET_ke); the observation
               ET_B is the monthly ET of the BUDYKO run

Evaluation      KGE against USGS streamflow (Q_USGS)
Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE).

Outputs (<result_dir>/<SCENARIO folder>/)
    results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs (quickflow Qq), Qb,
                                          Perc, S, G, dS, mass_residual
    metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
                                          KGE_all and NSE_all (2001-2014), max |mass residual|
  BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
  open-loop (Base ensemble without updates) Q and ET, ET_obs (ET_B) and its error sd,
  end-of-month S and G, the G-S2 water transfer of the update (increment), innovations;
  metrics for the DA forecast and the
  open loop, NRR of the ET ensemble.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from multiprocessing import cpu_count, get_context

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
for p in (PROJECT_ROOT, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
from src.enkf import EnKFConfig, nrr, run_enkf, tune_basin  # noqa: E402
from src.model import run_model  # noqa: E402


# =========================================================
# Scenario helpers (unchanged interface)
# =========================================================
def scenario_folder_name(scenario: str) -> str:
    s = str(scenario).strip().upper()
    return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


def normalize_scenario_key(s: str) -> str:
    s = str(s).strip().upper()
    mapping = {
        "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
        "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
        "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
        "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
    }
    if s not in mapping:
        raise ValueError(f"Unknown scenario: {s!r}")
    return mapping[s]


def scenarios_from_cfg(cfg: dict) -> list[str]:
    s = normalize_scenario_key(cfg["scenario"])
    return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


def resolve_path(template: str, scenario: str | None = None) -> str:
    path = template.format(scenario=scenario) if scenario else template
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
    with open(path) as f:
        return json.load(f)


# =========================================================
# One basin, one scenario (shared with the global engine)
# =========================================================
def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    m = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[m], sim[m]
    if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
        return np.nan
    return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


def simulate_basin(args) -> dict | None:
    """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
    b, scenario, x, lam, result_dir, extra = args
    D = cal._D
    j = D["col"][b]
    P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

    out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
    tag = scenario.lower()
    df = pd.DataFrame({
        "time": D["idx"], "P": P, "PET": Ep,
        f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
        "Qs": out["Qs"], "Qb": out["Qb"], "Perc": out["Perc"],
        "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
    })
    df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

    q = out["Q"]
    eval_mask = D["cal"] | D["val"]
    return {"gauge_id": b, "scenario": scenario, **extra,
            "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
            "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
            "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
            "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
            "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
            "lambda": cal.lam_label(lam) if scenario == "BUDYKO" else np.nan, **x}


def budyko_et(P, Ep, x, lam):
    """Monthly ET of the deterministic BUDYKO run (DA observation ET_B)."""
    return cal.simulate(P, Ep, cal.make_params(x, lam), "BUDYKO")["E"]


def warmup_states(P, Ep, p, scenario):
    """Initial states identical to calibration.simulate (first 12 months cycled)."""
    S, G = 0.5 * p.Smax, 0.0
    for _ in range(cal.WARMUP_CYCLES):
        w = run_model(P[:12], Ep[:12], p, S, G, scenario)
        S, G = w["S"][-1], w["G"][-1]
    return S, G


def simulate_basin_da(args) -> dict | None:
    """args = (basin, x (with Ke), xb (same set without Ke), lam, result_dir, extra, da_cfg dict)."""
    b, x, xb, lam, result_dir, extra, da = args
    D = cal._D
    j = D["col"][b]
    P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]
    p = cal.make_params(x)                           # Base PHM (forecast model)
    cfg = EnKFConfig(**da)

    y = budyko_et(P, Ep, xb, lam)                    # observation: ET of the BUDYKO run
    S0, G0 = warmup_states(P, Ep, p, "BASE")
    a = run_enkf(P, Ep, p, y, S0, G0, cfg, assimilate=True)
    o = run_enkf(P, Ep, p, y, S0, G0, cfg, assimilate=False)

    pd.DataFrame({
        "time": D["idx"], "P": P, "PET": Ep, "ET_obs": y, "ET_obs_sd": a["ET_obs_sd"], "Q_obs": Qobs,
        "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"], "ET_da_prior": a["ET_prior"], "Qb_da": a["Qb_f"],
        "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
        "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
        "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
        "increment": a["increment"], "bound_adjust": a["bound_adjust"],
        "innovation": a["innovation"], "assimilated": a["assimilated"],
        "mass_residual_forecast": a["mass_residual"],
    }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

    c, v = D["cal"], D["val"]
    ev = c | v
    return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": cal.lam_label(lam),
            "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
            "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
            "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
            "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
            "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
            "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
            "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
            "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
            "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
            "n_assimilated": int(a["assimilated"][ev].sum()),
            "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
            "mean_increment": float(np.nanmean(a["increment"][ev])),
            "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# =========================================================
# DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# =========================================================
def _tune_task(args):
    b, x, xb, lam, base, combos = args
    D = cal._D
    j = D["col"][b]
    P, Ep = D["P"][:, j], D["Ep"][:, j]
    p = cal.make_params(x)                           # Base PHM (forecast model)
    y = budyko_et(P, Ep, xb, lam)                    # observation: ET of the BUDYKO run
    S0, G0 = warmup_states(P, Ep, p, "BASE")
    return tune_basin(P, Ep, p, y, S0, G0, base, combos, D["cal"])


def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
    """
    basin_inputs: [(basin, x (with Ke), xb (without Ke), lambda), ...] for the training basins.
    Grid over da.tune_gammas x da.tune_rhos at nens = da.nens, then a sweep over
    da.tune_nens at the setting with median NRR closest to 1 (calibration period).
    """
    da = dict(cfg.get("da", {}))
    base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
    gammas = da.get("tune_gammas", [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75])
    rhos = da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25])
    nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
    os.makedirs(result_dir, exist_ok=True)
    print(f"DA tuning on {len(basin_inputs)} training basins (calibration period) | "
          f"forecast: Base PHM ensemble, observation: ET of the separate Budyko run", flush=True)

    def collect(combos, label):
        tasks = [(b, x, xb, lam, base, combos) for b, x, xb, lam in basin_inputs]
        rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
        df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
        g = df.groupby(["gamma", "rho", "nens"])["NRR"]
        return pd.DataFrame({"NRR_median": g.median(), "n_basins": g.count()}).reset_index()

    grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
    best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
    print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
    print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
    print(f"Closest to 1: gamma = {best.gamma}, rho = {best.rho}, NRR = {best.NRR_median:.3f}", flush=True)

    sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
    print("\nEnsemble size at the selected setting:")
    print(sweep[["nens", "NRR_median"]].round(3).to_string(index=False))
    # smallest ensemble whose median NRR is within 0.005 of the best (closest to 1)
    dev = (sweep["NRR_median"] - 1.0).abs()
    nens_best = int(sweep.loc[dev <= dev.min() + 0.005, "nens"].min())

    path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
    pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
    tuned = {"gamma": float(best.gamma), "rho": float(best.rho), "nens": nens_best,
             "NRR_median": float(sweep.loc[sweep["nens"] == nens_best, "NRR_median"].iloc[0]),
             "init_std_frac": base.init_std_frac}
    with open(os.path.join(result_dir, "da_tuned.json"), "w") as f:
        json.dump(tuned, f, indent=2)
    print(f"\nSelected: gamma = {tuned['gamma']}, rho = {tuned['rho']}, nens = {nens_best} "
          f"(median NRR {tuned['NRR_median']:.3f})")
    print(f"Saved {path}\nSaved {os.path.join(result_dir, 'da_tuned.json')} (used by the simulation step)",
          flush=True)


def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
    par = cfg.get("parallel", {})
    workers = int(par.get("max_workers", -1))
    if workers <= 0:                      # Slurm allocation if present, else all cores but one
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, cpu_count() - 1)))
    cal.init_worker(d)
    rows, t = [], time.time()
    if bool(par.get("enabled", True)) and workers > 1:
        with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
            for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
                if r is not None:
                    rows.append(r)
                if n % 50 == 0 or n == len(tasks):
                    print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
    else:
        for n, task in enumerate(tasks, 1):
            r = (fn or _safe)(task)
            if r is not None:
                rows.append(r)
    return rows


def _safe(task):
    try:
        return simulate_basin(task)
    except Exception as exc:  # keep the run going, report the basin
        logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
        return None


def _safe_da(task):
    try:
        return simulate_basin_da(task)
    except Exception as exc:
        logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
        return None


PERIOD_NAMES = {"KGE_cal": "KGE_2001_2009", "KGE_val": "KGE_2010_2014",
                "KGE_cal_openloop": "KGE_2001_2009_openloop", "KGE_val_openloop": "KGE_2010_2014_openloop"}


def label_by_period(df: pd.DataFrame) -> pd.DataFrame:
    """Rename cal/val columns to periods (for basins that were never calibrated)."""
    return df.rename(columns=PERIOD_NAMES)


def summarize(df: pd.DataFrame, label: str) -> None:
    if "KGE_2001_2009" in df:
        c1, c2, l1, l2 = "KGE_2001_2009", "KGE_2010_2014", "2001-2009", "2010-2014"
    else:
        c1, c2, l1, l2 = "KGE_cal", "KGE_val", "cal", "val"
    print(f"  {label}: n = {len(df)} | median KGE {l1} {df[c1].median():.3f}, "
          f"{l2} {df[c2].median():.3f} | KGE {l2} >= 0.5: {(df[c2] >= 0.5).mean():.3f} | "
          f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
    if "NRR_ET" in df:
        print(f"  {label}: open loop median KGE {l1} {df[c1 + '_openloop'].median():.3f}, "
              f"{l2} {df[c2 + '_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
              f"median |G-S2 transfer| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)


def apply_tuned_da(cfg: dict, base_result_dir: str) -> None:
    """If da.use_tuned is true and DA_TUNING/da_tuned.json exists, use its gamma, rho, nens."""
    da = cfg.setdefault("da", {})
    path = os.path.join(base_result_dir, "DA_TUNING", "da_tuned.json")
    if da.get("use_tuned", True) and os.path.exists(path):
        with open(path) as f:
            t = json.load(f)
        da.update({k: t[k] for k in ("gamma", "rho", "nens") if k in t})
        print(f"DA settings from {path}: gamma = {da['gamma']}, rho = {da['rho']}, nens = {da['nens']}",
              flush=True)
    elif da.get("enabled", True):
        print(f"DA settings from config.yaml: gamma = {da.get('gamma')}, rho = {da.get('rho')}, "
              f"nens = {da.get('nens')}", flush=True)


def training_basins(cfg: dict) -> list[str]:
    s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
    return sorted(b.zfill(8) for b in s["train_basins"])


def da_settings(cfg: dict) -> dict | None:
    """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
    da = dict(cfg.get("da", {}))
    if not da.pop("enabled", True):
        print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
        return None
    fields = EnKFConfig.__dataclass_fields__
    return {k: v for k, v in da.items() if k in fields}


# =========================================================
# Main entry point (called by run_budyko_da_model.py)
# =========================================================
def run_simulations_from_config(cfg: dict) -> None:
    paths = cfg["paths"]
    base_result_dir = resolve_path(paths["result_dir"])
    d = cal.load_inputs()

    subset = cfg.get("basins", {}).get("subset")
    basins = [b for b in (subset or d["basins"]) if b in d["col"]]

    # one parameter set per basin from channel 1, used by all scenarios; lambda fixed per basin
    pb = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"])).items()}
    pu = pb
    print("PHM parameters: channel 1 (SAC-SMA ET given), one set for all scenarios", flush=True)
    lam_b = cal.load_lambda(resolve_path(paths["lambda_file"]))
    print("lambda: " + ("seasonal (DJF, MAM, JJA, SON)" if any(np.ndim(v) for v in lam_b.values())
                        else "one value per basin") + f" from {paths['lambda_file']}", flush=True)

    def xs(p: dict, b: str, et: str) -> dict:
        return {k: float(p[b][k]) for k in cal.PARAMS[et]}

    def ok_base(b: str) -> bool:
        return b in d["col"] and b in pb

    def ok_bud(b: str) -> bool:
        return b in d["col"] and b in pu and b in lam_b and cal.lam_ok(lam_b[b])

    if cfg.get("da", {}).get("tune", False):
        inputs = [(b, xs(pb, b, "BASE"), xs(pu, b, "BUDYKO"), lam_b[b])
                  for b in training_basins(cfg) if ok_base(b) and ok_bud(b)]
        run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
        return
    apply_tuned_da(cfg, base_result_dir)

    for sc in scenarios_from_cfg(cfg):
        print(f"\nScenario {sc}", flush=True)
        da = da_settings(cfg) if sc == "BUDYKO_DA" else None
        if sc == "BUDYKO_DA" and da is None:
            continue
        result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
        os.makedirs(result_dir, exist_ok=True)

        if da is not None:
            tasks = [(b, xs(pb, b, "BASE"), xs(pu, b, "BUDYKO"), lam_b[b], result_dir, {}, da)
                     for b in basins if ok_base(b) and ok_bud(b)]
        elif sc == "BUDYKO":
            tasks = [(b, sc, xs(pu, b, "BUDYKO"), lam_b[b], result_dir, {}) for b in basins if ok_bud(b)]
        else:
            tasks = [(b, sc, xs(pb, b, "BASE"), np.nan, result_dir, {}) for b in basins if ok_base(b)]

        rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
        df = pd.DataFrame(rows).sort_values("gauge_id")
        df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
        summarize(df, sc)
        print(f"  results in {result_dir}", flush=True)











# """
# run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
# "Simulation_with_BASIN_CALIB_PARAMS"), called by run_budyko_da_model.py.

# Parameters per basin from channel 1 (calibration.py: PHM with SAC-SMA ET given,
# calibrated against SAC-SMA MOD_RUN; Ke from the same run): one set used unchanged by all
# scenarios (channel 2). lambda per basin from scripts/calibrate_hi_lambda.py
# (paths.lambda_file), held fixed.

# Scenarios (channel 2: the same PHM, ET from each formulation, parameters fixed)
#     BASE       ET = Ke * PET * min(1, S / Smax)
#     BUDYKO     Horton Index ET (Abeshu & Li, 2021, Eq. 13) with the fixed lambda and the
#                PHM's own Qb
#     BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py; manuscript
#                Eqs. 4-12): the Base PHM ensemble is the forecast (ET_ke); the observation
#                ET_B is the monthly ET of the BUDYKO run

# Evaluation      KGE against USGS streamflow (Q_USGS)
# Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE).

# Outputs (<result_dir>/<SCENARIO folder>/)
#     results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs (quickflow Qq), Qb,
#                                           Perc, S, G, dS, mass_residual
#     metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
#                                           KGE_all and NSE_all (2001-2014), max |mass residual|
#   BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
#   open-loop (Base ensemble without updates) Q and ET, ET_obs (ET_B) and its error sd,
#   end-of-month S and G, the G-S2 water transfer of the update (increment), innovations;
#   metrics for the DA forecast and the
#   open loop, NRR of the ET ensemble.
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import sys
# import time
# from multiprocessing import cpu_count, get_context

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
# from src.enkf import EnKFConfig, nrr, run_enkf, tune_basin  # noqa: E402
# from src.model import run_model  # noqa: E402


# # =========================================================
# # Scenario helpers (unchanged interface)
# # =========================================================
# def scenario_folder_name(scenario: str) -> str:
#     s = str(scenario).strip().upper()
#     return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s!r}")
#     return mapping[s]


# def scenarios_from_cfg(cfg: dict) -> list[str]:
#     s = normalize_scenario_key(cfg["scenario"])
#     return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


# def resolve_path(template: str, scenario: str | None = None) -> str:
#     path = template.format(scenario=scenario) if scenario else template
#     return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# def load_json(path: str) -> dict:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
#     with open(path) as f:
#         return json.load(f)


# # =========================================================
# # One basin, one scenario (shared with the global engine)
# # =========================================================
# def nse(obs: np.ndarray, sim: np.ndarray) -> float:
#     m = np.isfinite(obs) & np.isfinite(sim)
#     o, s = obs[m], sim[m]
#     if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
#         return np.nan
#     return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


# def simulate_basin(args) -> dict | None:
#     """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
#     b, scenario, x, lam, result_dir, extra = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

#     out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
#     tag = scenario.lower()
#     df = pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep,
#         f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
#         "Qs": out["Qs"], "Qb": out["Qb"], "Perc": out["Perc"],
#         "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
#     })
#     df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

#     q = out["Q"]
#     eval_mask = D["cal"] | D["val"]
#     return {"gauge_id": b, "scenario": scenario, **extra,
#             "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
#             "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
#             "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
#             "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
#             "lambda": lam if scenario == "BUDYKO" else np.nan, **x}


# def budyko_et(P, Ep, x, lam):
#     """Monthly ET of the deterministic BUDYKO run (DA observation ET_B)."""
#     return cal.simulate(P, Ep, cal.make_params(x, lam), "BUDYKO")["E"]


# def warmup_states(P, Ep, p, scenario):
#     """Initial states identical to calibration.simulate (first 12 months cycled)."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(cal.WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return S, G


# def simulate_basin_da(args) -> dict | None:
#     """args = (basin, x (with Ke), xb (same set without Ke), lam, result_dir, extra, da_cfg dict)."""
#     b, x, xb, lam, result_dir, extra, da = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]
#     p = cal.make_params(x)                           # Base PHM (forecast model)
#     cfg = EnKFConfig(**da)

#     y = budyko_et(P, Ep, xb, lam)                    # observation: ET of the BUDYKO run
#     S0, G0 = warmup_states(P, Ep, p, "BASE")
#     a = run_enkf(P, Ep, p, y, S0, G0, cfg, assimilate=True)
#     o = run_enkf(P, Ep, p, y, S0, G0, cfg, assimilate=False)

#     pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep, "ET_obs": y, "ET_obs_sd": a["ET_obs_sd"], "Q_obs": Qobs,
#         "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"], "ET_da_prior": a["ET_prior"], "Qb_da": a["Qb_f"],
#         "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
#         "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
#         "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
#         "increment": a["increment"], "bound_adjust": a["bound_adjust"],
#         "innovation": a["innovation"], "assimilated": a["assimilated"],
#         "mass_residual_forecast": a["mass_residual"],
#     }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

#     c, v = D["cal"], D["val"]
#     ev = c | v
#     return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": lam,
#             "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
#             "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
#             "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
#             "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
#             "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
#             "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
#             "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
#             "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
#             "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
#             "n_assimilated": int(a["assimilated"][ev].sum()),
#             "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
#             "mean_increment": float(np.nanmean(a["increment"][ev])),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# # =========================================================
# # DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# # =========================================================
# def _tune_task(args):
#     b, x, xb, lam, base, combos = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep = D["P"][:, j], D["Ep"][:, j]
#     p = cal.make_params(x)                           # Base PHM (forecast model)
#     y = budyko_et(P, Ep, xb, lam)                    # observation: ET of the BUDYKO run
#     S0, G0 = warmup_states(P, Ep, p, "BASE")
#     return tune_basin(P, Ep, p, y, S0, G0, base, combos, D["cal"])


# def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
#     """
#     basin_inputs: [(basin, x (with Ke), xb (without Ke), lambda), ...] for the training basins.
#     Grid over da.tune_gammas x da.tune_rhos at nens = da.nens, then a sweep over
#     da.tune_nens at the setting with median NRR closest to 1 (calibration period).
#     """
#     da = dict(cfg.get("da", {}))
#     base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
#     gammas = da.get("tune_gammas", [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75])
#     rhos = da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25])
#     nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
#     os.makedirs(result_dir, exist_ok=True)
#     print(f"DA tuning on {len(basin_inputs)} training basins (calibration period) | "
#           f"forecast: Base PHM ensemble, observation: ET of the separate Budyko run", flush=True)

#     def collect(combos, label):
#         tasks = [(b, x, xb, lam, base, combos) for b, x, xb, lam in basin_inputs]
#         rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
#         df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
#         g = df.groupby(["gamma", "rho", "nens"])["NRR"]
#         return pd.DataFrame({"NRR_median": g.median(), "n_basins": g.count()}).reset_index()

#     grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
#     best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
#     print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
#     print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
#     print(f"Closest to 1: gamma = {best.gamma}, rho = {best.rho}, NRR = {best.NRR_median:.3f}", flush=True)

#     sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
#     print("\nEnsemble size at the selected setting:")
#     print(sweep[["nens", "NRR_median"]].round(3).to_string(index=False))
#     # smallest ensemble whose median NRR is within 0.005 of the best (closest to 1)
#     dev = (sweep["NRR_median"] - 1.0).abs()
#     nens_best = int(sweep.loc[dev <= dev.min() + 0.005, "nens"].min())

#     path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
#     pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
#     tuned = {"gamma": float(best.gamma), "rho": float(best.rho), "nens": nens_best,
#              "NRR_median": float(sweep.loc[sweep["nens"] == nens_best, "NRR_median"].iloc[0]),
#              "init_std_frac": base.init_std_frac}
#     with open(os.path.join(result_dir, "da_tuned.json"), "w") as f:
#         json.dump(tuned, f, indent=2)
#     print(f"\nSelected: gamma = {tuned['gamma']}, rho = {tuned['rho']}, nens = {nens_best} "
#           f"(median NRR {tuned['NRR_median']:.3f})")
#     print(f"Saved {path}\nSaved {os.path.join(result_dir, 'da_tuned.json')} (used by the simulation step)",
#           flush=True)


# def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
#     par = cfg.get("parallel", {})
#     workers = int(par.get("max_workers", -1))
#     if workers <= 0:                      # Slurm allocation if present, else all cores but one
#         workers = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, cpu_count() - 1)))
#     cal.init_worker(d)
#     rows, t = [], time.time()
#     if bool(par.get("enabled", True)) and workers > 1:
#         with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
#             for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
#                 if r is not None:
#                     rows.append(r)
#                 if n % 50 == 0 or n == len(tasks):
#                     print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
#     else:
#         for n, task in enumerate(tasks, 1):
#             r = (fn or _safe)(task)
#             if r is not None:
#                 rows.append(r)
#     return rows


# def _safe(task):
#     try:
#         return simulate_basin(task)
#     except Exception as exc:  # keep the run going, report the basin
#         logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
#         return None


# def _safe_da(task):
#     try:
#         return simulate_basin_da(task)
#     except Exception as exc:
#         logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
#         return None


# PERIOD_NAMES = {"KGE_cal": "KGE_2001_2009", "KGE_val": "KGE_2010_2014",
#                 "KGE_cal_openloop": "KGE_2001_2009_openloop", "KGE_val_openloop": "KGE_2010_2014_openloop"}


# def label_by_period(df: pd.DataFrame) -> pd.DataFrame:
#     """Rename cal/val columns to periods (for basins that were never calibrated)."""
#     return df.rename(columns=PERIOD_NAMES)


# def summarize(df: pd.DataFrame, label: str) -> None:
#     if "KGE_2001_2009" in df:
#         c1, c2, l1, l2 = "KGE_2001_2009", "KGE_2010_2014", "2001-2009", "2010-2014"
#     else:
#         c1, c2, l1, l2 = "KGE_cal", "KGE_val", "cal", "val"
#     print(f"  {label}: n = {len(df)} | median KGE {l1} {df[c1].median():.3f}, "
#           f"{l2} {df[c2].median():.3f} | KGE {l2} >= 0.5: {(df[c2] >= 0.5).mean():.3f} | "
#           f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
#     if "NRR_ET" in df:
#         print(f"  {label}: open loop median KGE {l1} {df[c1 + '_openloop'].median():.3f}, "
#               f"{l2} {df[c2 + '_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
#               f"median |G-S2 transfer| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)


# def apply_tuned_da(cfg: dict, base_result_dir: str) -> None:
#     """If da.use_tuned is true and DA_TUNING/da_tuned.json exists, use its gamma, rho, nens."""
#     da = cfg.setdefault("da", {})
#     path = os.path.join(base_result_dir, "DA_TUNING", "da_tuned.json")
#     if da.get("use_tuned", True) and os.path.exists(path):
#         with open(path) as f:
#             t = json.load(f)
#         da.update({k: t[k] for k in ("gamma", "rho", "nens") if k in t})
#         print(f"DA settings from {path}: gamma = {da['gamma']}, rho = {da['rho']}, nens = {da['nens']}",
#               flush=True)
#     elif da.get("enabled", True):
#         print(f"DA settings from config.yaml: gamma = {da.get('gamma')}, rho = {da.get('rho')}, "
#               f"nens = {da.get('nens')}", flush=True)


# def training_basins(cfg: dict) -> list[str]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     return sorted(b.zfill(8) for b in s["train_basins"])


# def da_settings(cfg: dict) -> dict | None:
#     """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
#     da = dict(cfg.get("da", {}))
#     if not da.pop("enabled", True):
#         print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
#         return None
#     fields = EnKFConfig.__dataclass_fields__
#     return {k: v for k, v in da.items() if k in fields}


# # =========================================================
# # Main entry point (called by run_budyko_da_model.py)
# # =========================================================
# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()

#     subset = cfg.get("basins", {}).get("subset")
#     basins = [b for b in (subset or d["basins"]) if b in d["col"]]

#     # one parameter set per basin from channel 1, used by all scenarios; lambda fixed per basin
#     pb = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"])).items()}
#     pu = pb
#     print("PHM parameters: channel 1 (SAC-SMA ET given), one set for all scenarios", flush=True)
#     lam_b = cal.load_lambda(resolve_path(paths["lambda_file"]))

#     def xs(p: dict, b: str, et: str) -> dict:
#         return {k: float(p[b][k]) for k in cal.PARAMS[et]}

#     def ok_base(b: str) -> bool:
#         return b in d["col"] and b in pb

#     def ok_bud(b: str) -> bool:
#         return b in d["col"] and b in pu and b in lam_b and np.isfinite(lam_b[b])

#     if cfg.get("da", {}).get("tune", False):
#         inputs = [(b, xs(pb, b, "BASE"), xs(pu, b, "BUDYKO"), lam_b[b])
#                   for b in training_basins(cfg) if ok_base(b) and ok_bud(b)]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return
#     apply_tuned_da(cfg, base_result_dir)

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
#         os.makedirs(result_dir, exist_ok=True)

#         if da is not None:
#             tasks = [(b, xs(pb, b, "BASE"), xs(pu, b, "BUDYKO"), lam_b[b], result_dir, {}, da)
#                      for b in basins if ok_base(b) and ok_bud(b)]
#         elif sc == "BUDYKO":
#             tasks = [(b, sc, xs(pu, b, "BUDYKO"), lam_b[b], result_dir, {}) for b in basins if ok_bud(b)]
#         else:
#             tasks = [(b, sc, xs(pb, b, "BASE"), np.nan, result_dir, {}) for b in basins if ok_base(b)]

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
#         summarize(df, sc)
#         print(f"  results in {result_dir}", flush=True)








# """
# run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
# "Simulation_with_BASIN_CALIB_PARAMS"), called by run_budyko_da_model.py.

# Scenarios
#     BASE       two-store model, ET = Ke * PET * min(1, S / (0.3 Smax))^2
#     BUDYKO     two-store model, Horton Index ET (Abeshu & Li, 2021, Eq. 13),
#                lambda per basin
#     BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py) on the
#                BUDYKO model, assimilating Budyko (Horton Index) ET computed from
#                PET, baseflow (data/processed/Qb_SACSMA.feather) and lambda

# Parameters      paths.calibrated_params, {scenario} -> BASE (BASE scenario) or
#                 BUDYKO (BUDYKO and BUDYKO_DA); written by scripts/calibration.py --et
# Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE),
#                 so simulations reproduce the calibration exactly.

# Outputs (<result_dir>/<SCENARIO folder>/)
#     results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs (quickflow Qq), Qb,
#                                           Perc, S, G, dS, mass_residual
#     metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
#                                           KGE_all and NSE_all (2001-2014), max |mass residual|
#   BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
#   open-loop Q and ET, ET_obs and its error sd ET_obs_sd, analysis S and G, DA increment,
#   innovations; metrics for the DA forecast and the open loop, NRR of the ET ensemble,
#   sigma_HI (Horton Index residual used for the observation error).
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import sys
# import time
# from multiprocessing import cpu_count, get_context

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
# from src.enkf import (EnKFConfig, budyko_et_observation, hi_residual_sigma, nrr,  # noqa: E402
#                       obs_error_sd, run_enkf, tune_basin)
# from src.model import run_model  # noqa: E402


# # =========================================================
# # Scenario helpers (unchanged interface)
# # =========================================================
# def scenario_folder_name(scenario: str) -> str:
#     s = str(scenario).strip().upper()
#     return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s!r}")
#     return mapping[s]


# def scenarios_from_cfg(cfg: dict) -> list[str]:
#     s = normalize_scenario_key(cfg["scenario"])
#     return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


# def resolve_path(template: str, scenario: str | None = None) -> str:
#     path = template.format(scenario=scenario) if scenario else template
#     return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# def load_json(path: str) -> dict:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
#     with open(path) as f:
#         return json.load(f)


# # =========================================================
# # One basin, one scenario (shared with the global engine)
# # =========================================================
# def nse(obs: np.ndarray, sim: np.ndarray) -> float:
#     m = np.isfinite(obs) & np.isfinite(sim)
#     o, s = obs[m], sim[m]
#     if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
#         return np.nan
#     return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


# def simulate_basin(args) -> dict | None:
#     """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
#     b, scenario, x, lam, result_dir, extra = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

#     out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
#     tag = scenario.lower()
#     df = pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep,
#         f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
#         "Qs": out["Qs"], "Qb": out["Qb"], "Perc": out["Perc"],
#         "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
#     })
#     df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

#     q = out["Q"]
#     eval_mask = D["cal"] | D["val"]
#     return {"gauge_id": b, "scenario": scenario, **extra,
#             "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
#             "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
#             "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
#             "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
#             "lambda": lam if scenario == "BUDYKO" else np.nan, **x}


# def load_qb(basins: list[str], idx) -> np.ndarray:
#     """Monthly baseflow (mm/month) from SAC-SMA MOD_RUN, aligned to the input months and basins."""
#     path = os.path.join(cal.DATA_DIR, "Qb_SACSMA.feather")
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"{path} not found; create it before running BUDYKO_DA.")
#     q = pd.read_feather(path)
#     q["Date"] = pd.to_datetime(q["Date"])
#     q = q.set_index("Date")
#     q.columns = q.columns.astype(str).str.zfill(8)
#     return q.reindex(index=idx, columns=basins).to_numpy(dtype=float)


# def add_da_inputs(d: dict) -> None:
#     """Add monthly baseflow (Qb) and SAC-SMA ET (ET) arrays to the shared inputs, once."""
#     if "Qb" not in d:
#         d["Qb"] = load_qb(d["basins"], d["idx"])
#     if "ET" not in d:
#         et = cal.load_monthly("ET_SACSMA.feather")
#         d["ET"] = et.reindex(index=d["idx"], columns=d["basins"]).to_numpy(dtype=float)
#     if "lam_period" not in d:
#         d["lam_period"] = np.asarray(pd.DatetimeIndex(d["idx"]) < pd.Timestamp("2010-01-01"))


# def observation(b: str, lam: float, cfg: EnKFConfig) -> tuple:
#     """ET_obs, its error sd per month and sigma_HI for one basin."""
#     D = cal._D
#     j = D["col"][b]
#     Ep, Qb = D["Ep"][:, j], D["Qb"][:, j]
#     y = budyko_et_observation(Ep, Qb, lam, cfg.qb_min)
#     if cfg.obs_error == "hi_residual":
#         s_hi = hi_residual_sigma(D["ET"][:, j], Ep, Qb, lam, D["lam_period"])
#         if not np.isfinite(s_hi):
#             return y, None, np.nan
#         return y, obs_error_sd(Ep, Qb, y, lam, s_hi, cfg.obs_sd_min_frac), s_hi
#     return y, None, np.nan


# def warmup_states(P, Ep, p, scenario):
#     """Initial states identical to calibration.simulate (first 12 months cycled)."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(cal.WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return S, G


# def simulate_basin_da(args) -> dict | None:
#     """args = (basin, x, lam, result_dir, extra, da_cfg dict)."""
#     b, x, lam, result_dir, extra, da = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs, Qb = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     cfg = EnKFConfig(**da)

#     y, y_sd, s_hi = observation(b, lam, cfg)
#     if cfg.obs_error == "hi_residual" and y_sd is None:
#         return None                                  # no Horton Index residual available for this basin
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     a = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=True, y_sd=y_sd)
#     o = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=False, y_sd=y_sd)
#     sd = y_sd if y_sd is not None else cfg.rho * y

#     pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep, "Qb_obs": Qb, "ET_obs": y, "ET_obs_sd": sd, "Q_obs": Qobs,
#         "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"],
#         "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
#         "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
#         "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
#         "increment": a["increment"], "bound_adjust": a["bound_adjust"],
#         "innovation": a["innovation"], "assimilated": a["assimilated"],
#         "mass_residual_forecast": a["mass_residual"],
#     }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

#     c, v = D["cal"], D["val"]
#     ev = c | v
#     return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": lam, "sigma_HI": s_hi,
#             "median_obs_sd_rel": float(np.nanmedian(sd[ev] / y[ev])),
#             "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
#             "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
#             "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
#             "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
#             "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
#             "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
#             "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
#             "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
#             "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
#             "n_assimilated": int(a["assimilated"][ev].sum()),
#             "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
#             "mean_increment": float(np.nanmean(a["increment"][ev])),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# # =========================================================
# # DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# # =========================================================
# def _tune_task(args):
#     b, x, lam, base, combos = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep = D["P"][:, j], D["Ep"][:, j]
#     p = cal.make_params(x, lam)
#     y, y_sd, _ = observation(b, lam, base)
#     if base.obs_error == "hi_residual" and y_sd is None:
#         return []
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     return tune_basin(P, Ep, y, p, S0, G0, base, combos, D["cal"], y_sd=y_sd)


# def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
#     """
#     basin_inputs: [(basin, param dict, lambda), ...] for the training basins.
#     Grid over da.tune_gammas (x da.tune_rhos when obs_error = "rho") at nens = da.nens,
#     then a sweep over da.tune_nens at the setting with median NRR closest to 1
#     (calibration period). With obs_error = "hi_residual" the observation error comes
#     from the data and only gamma and n are tuned.
#     """
#     da = dict(cfg.get("da", {}))
#     base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
#     gammas = da.get("tune_gammas", [0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25])
#     rhos = (da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25]) if base.obs_error == "rho"
#             else [0.0])                                       # rho not used with hi_residual
#     nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
#     os.makedirs(result_dir, exist_ok=True)
#     add_da_inputs(d)
#     print(f"DA tuning on {len(basin_inputs)} training basins (calibration period) | "
#           f"observation error: {base.obs_error}", flush=True)

#     def collect(combos, label):
#         tasks = [(b, x, lam, base, combos) for b, x, lam in basin_inputs]
#         rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
#         df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
#         g = df.groupby(["gamma", "rho", "nens"])["NRR"]
#         return pd.DataFrame({"NRR_median": g.median(), "NRR_q25": g.quantile(0.25),
#                              "NRR_q75": g.quantile(0.75), "n_basins": g.count()}).reset_index()

#     grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
#     best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
#     if base.obs_error == "rho":
#         print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
#         print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
#     else:
#         print(f"\nNRR by gamma (nens = {base.nens}; observation error from the Horton Index residual):")
#         print(grid[["gamma", "NRR_median", "NRR_q25", "NRR_q75"]].round(3).to_string(index=False))
#     print(f"Closest to 1: gamma = {best.gamma}" + (f", rho = {best.rho}" if base.obs_error == "rho" else "")
#           + f", NRR = {best.NRR_median:.3f}", flush=True)

#     sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
#     print("\nEnsemble size at the selected setting:")
#     print(sweep[["nens", "NRR_median", "NRR_q25", "NRR_q75"]].round(3).to_string(index=False))
#     # smallest ensemble whose median NRR is within 0.005 of the best (closest to 1)
#     dev = (sweep["NRR_median"] - 1.0).abs()
#     nens_best = int(sweep.loc[dev <= dev.min() + 0.005, "nens"].min())

#     path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
#     pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
#     tuned = {"gamma": float(best.gamma), "rho": float(best.rho), "nens": nens_best,
#              "NRR_median": float(sweep.loc[sweep["nens"] == nens_best, "NRR_median"].iloc[0]),
#              "init_std_frac": base.init_std_frac, "obs_error": base.obs_error}
#     with open(os.path.join(result_dir, "da_tuned.json"), "w") as f:
#         json.dump(tuned, f, indent=2)
#     print(f"\nSelected: gamma = {tuned['gamma']}"
#           + (f", rho = {tuned['rho']}" if base.obs_error == "rho" else "") + f", nens = {nens_best} "
#           f"(median NRR {tuned['NRR_median']:.3f})")
#     print(f"Saved {path}\nSaved {os.path.join(result_dir, 'da_tuned.json')} (used by the simulation step)",
#           flush=True)


# def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
#     par = cfg.get("parallel", {})
#     workers = int(par.get("max_workers", -1))
#     if workers <= 0:                      # Slurm allocation if present, else all cores but one
#         workers = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, cpu_count() - 1)))
#     cal.init_worker(d)
#     rows, t = [], time.time()
#     if bool(par.get("enabled", True)) and workers > 1:
#         with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
#             for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
#                 if r is not None:
#                     rows.append(r)
#                 if n % 50 == 0 or n == len(tasks):
#                     print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
#     else:
#         for n, task in enumerate(tasks, 1):
#             r = (fn or _safe)(task)
#             if r is not None:
#                 rows.append(r)
#     return rows


# def _safe(task):
#     try:
#         return simulate_basin(task)
#     except Exception as exc:  # keep the run going, report the basin
#         logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
#         return None


# def _safe_da(task):
#     try:
#         return simulate_basin_da(task)
#     except Exception as exc:
#         logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
#         return None


# def summarize(df: pd.DataFrame, label: str) -> None:
#     print(f"  {label}: n = {len(df)} | median KGE cal {df['KGE_cal'].median():.3f}, "
#           f"val {df['KGE_val'].median():.3f} | KGE_val >= 0.5: {(df['KGE_val'] >= 0.5).mean():.3f} | "
#           f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
#     if "NRR_ET" in df:
#         print(f"  {label}: open loop median KGE cal {df['KGE_cal_openloop'].median():.3f}, "
#               f"val {df['KGE_val_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
#               f"median |increment| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)
#         if "sigma_HI" in df and df["sigma_HI"].notna().any():
#             print(f"  {label}: median sigma_HI {df['sigma_HI'].median():.3f} | median obs error sd / ET_obs "
#                   f"{df['median_obs_sd_rel'].median():.3f}", flush=True)


# def apply_tuned_da(cfg: dict, base_result_dir: str) -> None:
#     """If da.use_tuned is true and DA_TUNING/da_tuned.json exists, use its gamma, rho, nens."""
#     da = cfg.setdefault("da", {})
#     path = os.path.join(base_result_dir, "DA_TUNING", "da_tuned.json")
#     if da.get("use_tuned", True) and os.path.exists(path):
#         with open(path) as f:
#             t = json.load(f)
#         da.update({k: t[k] for k in ("gamma", "rho", "nens") if k in t})
#         obs = da.get("obs_error", "hi_residual")
#         print(f"DA settings from {path}: gamma = {da['gamma']}, nens = {da['nens']}, observation error "
#               + (f"rho = {da['rho']}" if obs == "rho" else "from the Horton Index residual"), flush=True)
#     elif da.get("enabled", True):
#         print(f"DA settings from config.yaml: gamma = {da.get('gamma')}, rho = {da.get('rho')}, "
#               f"nens = {da.get('nens')}", flush=True)


# def training_basins(cfg: dict) -> list[str]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     return sorted(b.zfill(8) for b in s["train_basins"])


# def da_settings(cfg: dict) -> dict | None:
#     """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
#     da = dict(cfg.get("da", {}))
#     if not da.pop("enabled", True):
#         print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
#         return None
#     fields = EnKFConfig.__dataclass_fields__
#     return {k: v for k, v in da.items() if k in fields}


# # =========================================================
# # Main entry point (called by run_budyko_da_model.py)
# # =========================================================
# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()
#     lam_basin = {k.zfill(8): float(v) for k, v in
#                  load_json(resolve_path(paths.get("basin_lambda", os.path.relpath(cal.LAMBDA_FILE, PROJECT_ROOT)))).items()}

#     subset = cfg.get("basins", {}).get("subset")
#     basins = [b for b in (subset or d["basins"]) if b in d["col"]]

#     if cfg.get("da", {}).get("tune", False):
#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], "BUDYKO")).items()}
#         inputs = [(b, {k: float(params[b][k]) for k in cal.PARAMS["BUDYKO"]}, lam_basin[b])
#                   for b in training_basins(cfg) if b in d["col"] and b in params and b in lam_basin]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return
#     apply_tuned_da(cfg, base_result_dir)

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         model_sc = "BUDYKO" if sc == "BUDYKO_DA" else sc
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         if sc == "BUDYKO_DA":
#             add_da_inputs(d)

#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], model_sc)).items()}
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             if b not in params:
#                 continue
#             lam = lam_basin.get(b, np.nan) if model_sc == "BUDYKO" else np.nan
#             if model_sc == "BUDYKO" and not np.isfinite(lam):
#                 continue
#             x = {k: float(params[b][k]) for k in cal.PARAMS[model_sc]}
#             tasks.append((b, x, lam, result_dir, {}, da) if da is not None
#                          else (b, sc, x, lam, result_dir, {}))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
#         summarize(df, sc)
#         print(f"  results in {result_dir}", flush=True)


















# """
# run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
# "Simulation_with_BASIN_CALIB_PARAMS"), called by run_budyko_da_model.py.

# Scenarios
#     BASE       two-store model, ET = Ke * PET * min(1, S / (LP * Smax)) (HBV form)
#     BUDYKO     two-store model, Horton Index ET (Abeshu & Li, 2021, Eq. 13),
#                lambda per basin
#     BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py) on the
#                BUDYKO model, assimilating Budyko (Horton Index) ET computed from
#                PET, baseflow (data/processed/Qb_SACSMA.feather) and lambda

# Parameters      paths.calibrated_params, {scenario} -> BASE (BASE scenario) or
#                 BUDYKO (BUDYKO and BUDYKO_DA); written by scripts/calibration.py --et
# Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE),
#                 so simulations reproduce the calibration exactly.

# Outputs (<result_dir>/<SCENARIO folder>/)
#     results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs, Qb, R,
#                                           Perc, S, G, dS, mass_residual
#     metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
#                                           KGE_all and NSE_all (2001-2014), max |mass residual|
#   BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
#   open-loop Q and ET, ET_obs, analysis S and G, DA increment, innovations;
#   metrics for the DA forecast and the open loop, NRR of the ET ensemble.
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import sys
# import time
# from multiprocessing import cpu_count, get_context

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
# from src.enkf import EnKFConfig, budyko_et_observation, nrr, run_enkf, tune_basin  # noqa: E402
# from src.model import run_model  # noqa: E402


# # =========================================================
# # Scenario helpers (unchanged interface)
# # =========================================================
# def scenario_folder_name(scenario: str) -> str:
#     s = str(scenario).strip().upper()
#     return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s!r}")
#     return mapping[s]


# def scenarios_from_cfg(cfg: dict) -> list[str]:
#     s = normalize_scenario_key(cfg["scenario"])
#     return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


# def resolve_path(template: str, scenario: str | None = None) -> str:
#     path = template.format(scenario=scenario) if scenario else template
#     return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# def load_json(path: str) -> dict:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
#     with open(path) as f:
#         return json.load(f)


# # =========================================================
# # One basin, one scenario (shared with the global engine)
# # =========================================================
# def nse(obs: np.ndarray, sim: np.ndarray) -> float:
#     m = np.isfinite(obs) & np.isfinite(sim)
#     o, s = obs[m], sim[m]
#     if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
#         return np.nan
#     return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


# def simulate_basin(args) -> dict | None:
#     """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
#     b, scenario, x, lam, result_dir, extra = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

#     out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
#     tag = scenario.lower()
#     df = pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep,
#         f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
#         "Qs": out["Qs"], "Qb": out["Qb"], "R": out["R"], "Perc": out["Perc"],
#         "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
#     })
#     df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

#     q = out["Q"]
#     eval_mask = D["cal"] | D["val"]
#     return {"gauge_id": b, "scenario": scenario, **extra,
#             "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
#             "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
#             "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
#             "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
#             "lambda": lam if scenario == "BUDYKO" else np.nan, **x}


# def load_qb(basins: list[str], idx) -> np.ndarray:
#     """Monthly baseflow (mm/month) from SAC-SMA MOD_RUN, aligned to the input months and basins."""
#     path = os.path.join(cal.DATA_DIR, "Qb_SACSMA.feather")
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"{path} not found; create it before running BUDYKO_DA.")
#     q = pd.read_feather(path)
#     q["Date"] = pd.to_datetime(q["Date"])
#     q = q.set_index("Date")
#     q.columns = q.columns.astype(str).str.zfill(8)
#     return q.reindex(index=idx, columns=basins).to_numpy(dtype=float)


# def warmup_states(P, Ep, p, scenario):
#     """Initial states identical to calibration.simulate (first 12 months cycled)."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(cal.WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return S, G


# def simulate_basin_da(args) -> dict | None:
#     """args = (basin, x, lam, result_dir, extra, da_cfg dict)."""
#     b, x, lam, result_dir, extra, da = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs, Qb = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     cfg = EnKFConfig(**da)

#     y = budyko_et_observation(Ep, Qb, lam, cfg.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     a = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=True)
#     o = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=False)

#     pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep, "Qb_obs": Qb, "ET_obs": y, "Q_obs": Qobs,
#         "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"],
#         "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
#         "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
#         "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
#         "increment": a["increment"], "bound_adjust": a["bound_adjust"],
#         "innovation": a["innovation"], "assimilated": a["assimilated"],
#         "mass_residual_forecast": a["mass_residual"],
#     }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

#     c, v = D["cal"], D["val"]
#     ev = c | v
#     return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": lam,
#             "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
#             "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
#             "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
#             "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
#             "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
#             "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
#             "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
#             "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
#             "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
#             "n_assimilated": int(a["assimilated"][ev].sum()),
#             "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
#             "mean_increment": float(np.nanmean(a["increment"][ev])),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# # =========================================================
# # DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# # =========================================================
# def _tune_task(args):
#     b, x, lam, base, combos = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qb = D["P"][:, j], D["Ep"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     y = budyko_et_observation(Ep, Qb, lam, base.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     return tune_basin(P, Ep, y, p, S0, G0, base, combos, D["cal"])


# def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
#     """
#     basin_inputs: [(basin, param dict, lambda), ...] for the training basins.
#     Grid over da.tune_gammas x da.tune_rhos at nens = da.nens, then a sweep over
#     da.tune_nens at the combination with median NRR closest to 1 (calibration period).
#     """
#     da = dict(cfg.get("da", {}))
#     base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
#     gammas = da.get("tune_gammas", [0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25])
#     rhos = da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25])
#     nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
#     os.makedirs(result_dir, exist_ok=True)
#     if "Qb" not in d:
#         d["Qb"] = load_qb(d["basins"], d["idx"])
#     print(f"DA tuning on {len(basin_inputs)} training basins (calibration period)", flush=True)

#     def collect(combos, label):
#         tasks = [(b, x, lam, base, combos) for b, x, lam in basin_inputs]
#         rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
#         df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
#         g = df.groupby(["gamma", "rho", "nens"])["NRR"]
#         return pd.DataFrame({"NRR_median": g.median(), "NRR_q25": g.quantile(0.25),
#                              "NRR_q75": g.quantile(0.75), "n_basins": g.count()}).reset_index()

#     grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
#     best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
#     print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
#     print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
#     print(f"Closest to 1: gamma = {best.gamma}, rho = {best.rho}, NRR = {best.NRR_median:.3f}", flush=True)

#     sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
#     print("\nEnsemble size at the selected gamma and rho:")
#     print(sweep[["nens", "NRR_median", "NRR_q25", "NRR_q75"]].round(3).to_string(index=False))
#     # smallest ensemble whose median NRR is within 0.005 of the best (closest to 1)
#     dev = (sweep["NRR_median"] - 1.0).abs()
#     nens_best = int(sweep.loc[dev <= dev.min() + 0.005, "nens"].min())

#     path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
#     pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
#     tuned = {"gamma": float(best.gamma), "rho": float(best.rho), "nens": nens_best,
#              "NRR_median": float(sweep.loc[sweep["nens"] == nens_best, "NRR_median"].iloc[0]),
#              "init_std_frac": base.init_std_frac}
#     with open(os.path.join(result_dir, "da_tuned.json"), "w") as f:
#         json.dump(tuned, f, indent=2)
#     print(f"\nSelected: gamma = {tuned['gamma']}, rho = {tuned['rho']}, nens = {nens_best} "
#           f"(median NRR {tuned['NRR_median']:.3f})")
#     print(f"Saved {path}\nSaved {os.path.join(result_dir, 'da_tuned.json')} (used by the simulation step)",
#           flush=True)


# def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
#     par = cfg.get("parallel", {})
#     workers = int(par.get("max_workers", -1))
#     workers = max(1, cpu_count() - 1) if workers <= 0 else workers
#     cal.init_worker(d)
#     rows, t = [], time.time()
#     if bool(par.get("enabled", True)) and workers > 1:
#         with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
#             for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
#                 if r is not None:
#                     rows.append(r)
#                 if n % 50 == 0 or n == len(tasks):
#                     print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
#     else:
#         for n, task in enumerate(tasks, 1):
#             r = (fn or _safe)(task)
#             if r is not None:
#                 rows.append(r)
#     return rows


# def _safe(task):
#     try:
#         return simulate_basin(task)
#     except Exception as exc:  # keep the run going, report the basin
#         logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
#         return None


# def _safe_da(task):
#     try:
#         return simulate_basin_da(task)
#     except Exception as exc:
#         logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
#         return None


# def summarize(df: pd.DataFrame, label: str) -> None:
#     print(f"  {label}: n = {len(df)} | median KGE cal {df['KGE_cal'].median():.3f}, "
#           f"val {df['KGE_val'].median():.3f} | KGE_val >= 0.5: {(df['KGE_val'] >= 0.5).mean():.3f} | "
#           f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
#     if "NRR_ET" in df:
#         print(f"  {label}: open loop median KGE cal {df['KGE_cal_openloop'].median():.3f}, "
#               f"val {df['KGE_val_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
#               f"median |increment| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)


# def apply_tuned_da(cfg: dict, base_result_dir: str) -> None:
#     """If da.use_tuned is true and DA_TUNING/da_tuned.json exists, use its gamma, rho, nens."""
#     da = cfg.setdefault("da", {})
#     path = os.path.join(base_result_dir, "DA_TUNING", "da_tuned.json")
#     if da.get("use_tuned", True) and os.path.exists(path):
#         with open(path) as f:
#             t = json.load(f)
#         da.update({k: t[k] for k in ("gamma", "rho", "nens") if k in t})
#         print(f"DA settings from {path}: gamma = {da['gamma']}, rho = {da['rho']}, nens = {da['nens']}",
#               flush=True)
#     elif da.get("enabled", True):
#         print(f"DA settings from config.yaml: gamma = {da.get('gamma')}, rho = {da.get('rho')}, "
#               f"nens = {da.get('nens')}", flush=True)


# def training_basins(cfg: dict) -> list[str]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     return sorted(b.zfill(8) for b in s["train_basins"])


# def da_settings(cfg: dict) -> dict | None:
#     """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
#     da = dict(cfg.get("da", {}))
#     if not da.pop("enabled", True):
#         print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
#         return None
#     fields = EnKFConfig.__dataclass_fields__
#     return {k: v for k, v in da.items() if k in fields}


# # =========================================================
# # Main entry point (called by run_budyko_da_model.py)
# # =========================================================
# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()
#     lam_basin = {k.zfill(8): float(v) for k, v in
#                  load_json(resolve_path(paths.get("basin_lambda", os.path.relpath(cal.LAMBDA_FILE, PROJECT_ROOT)))).items()}

#     subset = cfg.get("basins", {}).get("subset")
#     basins = [b for b in (subset or d["basins"]) if b in d["col"]]

#     if cfg.get("da", {}).get("tune", False):
#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], "BUDYKO")).items()}
#         inputs = [(b, {k: float(params[b][k]) for k in cal.PARAMS["BUDYKO"]}, lam_basin[b])
#                   for b in training_basins(cfg) if b in d["col"] and b in params and b in lam_basin]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return
#     apply_tuned_da(cfg, base_result_dir)

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         model_sc = "BUDYKO" if sc == "BUDYKO_DA" else sc
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         if sc == "BUDYKO_DA" and "Qb" not in d:
#             d["Qb"] = load_qb(d["basins"], d["idx"])

#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], model_sc)).items()}
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             if b not in params:
#                 continue
#             lam = lam_basin.get(b, np.nan) if model_sc == "BUDYKO" else np.nan
#             if model_sc == "BUDYKO" and not np.isfinite(lam):
#                 continue
#             x = {k: float(params[b][k]) for k in cal.PARAMS[model_sc]}
#             tasks.append((b, x, lam, result_dir, {}, da) if da is not None
#                          else (b, sc, x, lam, result_dir, {}))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
#         summarize(df, sc)
#         print(f"  results in {result_dir}", flush=True)





# """
# run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
# "Simulation_with_BASIN_CALIB_PARAMS"), called by run_budyko_da_model.py.

# Scenarios
#     BASE       two-store model, ET = Ke * PET * min(1, S / (LP * Smax)) (HBV form)
#     BUDYKO     two-store model, Horton Index ET (Abeshu & Li, 2021, Eq. 13),
#                lambda per basin
#     BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py) on the
#                BUDYKO model, assimilating Budyko (Horton Index) ET computed from
#                PET, observed baseflow (data/processed/Qb_USGS.feather) and lambda

# Parameters      paths.calibrated_params, {scenario} -> BASE (BASE scenario) or
#                 BUDYKO (BUDYKO and BUDYKO_DA); written by scripts/calibration.py --et
# Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE),
#                 so simulations reproduce the calibration exactly.

# Outputs (<result_dir>/<SCENARIO folder>/)
#     results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs, Qb, R,
#                                           Perc, S, G, dS, mass_residual
#     metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
#                                           KGE_all and NSE_all (2001-2014), max |mass residual|
#   BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
#   open-loop Q and ET, ET_obs, analysis S and G, DA increment, innovations;
#   metrics for the DA forecast and the open loop, NRR of the ET ensemble.
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import sys
# import time
# from multiprocessing import cpu_count, get_context

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
# from src.enkf import EnKFConfig, budyko_et_observation, nrr, run_enkf, tune_basin  # noqa: E402
# from src.model import run_model  # noqa: E402


# # =========================================================
# # Scenario helpers (unchanged interface)
# # =========================================================
# def scenario_folder_name(scenario: str) -> str:
#     s = str(scenario).strip().upper()
#     return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s!r}")
#     return mapping[s]


# def scenarios_from_cfg(cfg: dict) -> list[str]:
#     s = normalize_scenario_key(cfg["scenario"])
#     return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


# def resolve_path(template: str, scenario: str | None = None) -> str:
#     path = template.format(scenario=scenario) if scenario else template
#     return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# def load_json(path: str) -> dict:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
#     with open(path) as f:
#         return json.load(f)


# # =========================================================
# # One basin, one scenario (shared with the global engine)
# # =========================================================
# def nse(obs: np.ndarray, sim: np.ndarray) -> float:
#     m = np.isfinite(obs) & np.isfinite(sim)
#     o, s = obs[m], sim[m]
#     if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
#         return np.nan
#     return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


# def simulate_basin(args) -> dict | None:
#     """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
#     b, scenario, x, lam, result_dir, extra = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

#     out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
#     tag = scenario.lower()
#     df = pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep,
#         f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
#         "Qs": out["Qs"], "Qb": out["Qb"], "R": out["R"], "Perc": out["Perc"],
#         "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
#     })
#     df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

#     q = out["Q"]
#     eval_mask = D["cal"] | D["val"]
#     return {"gauge_id": b, "scenario": scenario, **extra,
#             "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
#             "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
#             "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
#             "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
#             "lambda": lam if scenario == "BUDYKO" else np.nan, **x}


# def load_qb(basins: list[str], idx) -> np.ndarray:
#     """Observed monthly baseflow (mm/month), aligned to the input months and basins."""
#     path = os.path.join(cal.DATA_DIR, "Qb_USGS.feather")
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"{path} not found; create it before running BUDYKO_DA.")
#     q = pd.read_feather(path)
#     q["Date"] = pd.to_datetime(q["Date"])
#     q = q.set_index("Date")
#     q.columns = q.columns.astype(str).str.zfill(8)
#     return q.reindex(index=idx, columns=basins).to_numpy(dtype=float)


# def warmup_states(P, Ep, p, scenario):
#     """Initial states identical to calibration.simulate (first 12 months cycled)."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(cal.WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return S, G


# def simulate_basin_da(args) -> dict | None:
#     """args = (basin, x, lam, result_dir, extra, da_cfg dict)."""
#     b, x, lam, result_dir, extra, da = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs, Qb = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     cfg = EnKFConfig(**da)

#     y = budyko_et_observation(Ep, Qb, lam, cfg.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     a = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=True)
#     o = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=False)

#     pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep, "Qb_obs": Qb, "ET_obs": y, "Q_obs": Qobs,
#         "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"],
#         "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
#         "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
#         "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
#         "increment": a["increment"], "bound_adjust": a["bound_adjust"],
#         "innovation": a["innovation"], "assimilated": a["assimilated"],
#         "mass_residual_forecast": a["mass_residual"],
#     }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

#     c, v = D["cal"], D["val"]
#     ev = c | v
#     return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": lam,
#             "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
#             "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
#             "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
#             "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
#             "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
#             "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
#             "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
#             "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
#             "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
#             "n_assimilated": int(a["assimilated"][ev].sum()),
#             "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
#             "mean_increment": float(np.nanmean(a["increment"][ev])),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# # =========================================================
# # DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# # =========================================================
# def _tune_task(args):
#     b, x, lam, base, combos = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qb = D["P"][:, j], D["Ep"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     y = budyko_et_observation(Ep, Qb, lam, base.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     return tune_basin(P, Ep, y, p, S0, G0, base, combos, D["cal"])


# def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
#     """
#     basin_inputs: [(basin, param dict, lambda), ...] for the training basins.
#     Grid over da.tune_gammas x da.tune_rhos at nens = da.nens, then a sweep over
#     da.tune_nens at the combination with median NRR closest to 1 (calibration period).
#     """
#     da = dict(cfg.get("da", {}))
#     base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
#     gammas = da.get("tune_gammas", [0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25])
#     rhos = da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25])
#     nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
#     os.makedirs(result_dir, exist_ok=True)
#     if "Qb" not in d:
#         d["Qb"] = load_qb(d["basins"], d["idx"])
#     print(f"DA tuning on {len(basin_inputs)} training basins (calibration period)", flush=True)

#     def collect(combos, label):
#         tasks = [(b, x, lam, base, combos) for b, x, lam in basin_inputs]
#         rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
#         df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
#         g = df.groupby(["gamma", "rho", "nens"])["NRR"]
#         return pd.DataFrame({"NRR_median": g.median(), "NRR_q25": g.quantile(0.25),
#                              "NRR_q75": g.quantile(0.75), "n_basins": g.count()}).reset_index()

#     grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
#     best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
#     print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
#     print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
#     print(f"Closest to 1: gamma = {best.gamma}, rho = {best.rho}, NRR = {best.NRR_median:.3f}", flush=True)

#     sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
#     print("\nEnsemble size at the selected gamma and rho:")
#     print(sweep[["nens", "NRR_median", "NRR_q25", "NRR_q75"]].round(3).to_string(index=False))
#     # smallest ensemble whose median NRR is within 0.005 of the best (closest to 1)
#     dev = (sweep["NRR_median"] - 1.0).abs()
#     nens_best = int(sweep.loc[dev <= dev.min() + 0.005, "nens"].min())

#     path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
#     pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
#     tuned = {"gamma": float(best.gamma), "rho": float(best.rho), "nens": nens_best,
#              "NRR_median": float(sweep.loc[sweep["nens"] == nens_best, "NRR_median"].iloc[0]),
#              "init_std_frac": base.init_std_frac}
#     with open(os.path.join(result_dir, "da_tuned.json"), "w") as f:
#         json.dump(tuned, f, indent=2)
#     print(f"\nSelected: gamma = {tuned['gamma']}, rho = {tuned['rho']}, nens = {nens_best} "
#           f"(median NRR {tuned['NRR_median']:.3f})")
#     print(f"Saved {path}\nSaved {os.path.join(result_dir, 'da_tuned.json')} (used by the simulation step)",
#           flush=True)


# def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
#     par = cfg.get("parallel", {})
#     workers = int(par.get("max_workers", -1))
#     workers = max(1, cpu_count() - 1) if workers <= 0 else workers
#     cal.init_worker(d)
#     rows, t = [], time.time()
#     if bool(par.get("enabled", True)) and workers > 1:
#         with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
#             for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
#                 if r is not None:
#                     rows.append(r)
#                 if n % 50 == 0 or n == len(tasks):
#                     print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
#     else:
#         for n, task in enumerate(tasks, 1):
#             r = (fn or _safe)(task)
#             if r is not None:
#                 rows.append(r)
#     return rows


# def _safe(task):
#     try:
#         return simulate_basin(task)
#     except Exception as exc:  # keep the run going, report the basin
#         logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
#         return None


# def _safe_da(task):
#     try:
#         return simulate_basin_da(task)
#     except Exception as exc:
#         logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
#         return None


# def summarize(df: pd.DataFrame, label: str) -> None:
#     print(f"  {label}: n = {len(df)} | median KGE cal {df['KGE_cal'].median():.3f}, "
#           f"val {df['KGE_val'].median():.3f} | KGE_val >= 0.5: {(df['KGE_val'] >= 0.5).mean():.3f} | "
#           f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
#     if "NRR_ET" in df:
#         print(f"  {label}: open loop median KGE cal {df['KGE_cal_openloop'].median():.3f}, "
#               f"val {df['KGE_val_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
#               f"median |increment| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)


# def apply_tuned_da(cfg: dict, base_result_dir: str) -> None:
#     """If da.use_tuned is true and DA_TUNING/da_tuned.json exists, use its gamma, rho, nens."""
#     da = cfg.setdefault("da", {})
#     path = os.path.join(base_result_dir, "DA_TUNING", "da_tuned.json")
#     if da.get("use_tuned", True) and os.path.exists(path):
#         with open(path) as f:
#             t = json.load(f)
#         da.update({k: t[k] for k in ("gamma", "rho", "nens") if k in t})
#         print(f"DA settings from {path}: gamma = {da['gamma']}, rho = {da['rho']}, nens = {da['nens']}",
#               flush=True)
#     elif da.get("enabled", True):
#         print(f"DA settings from config.yaml: gamma = {da.get('gamma')}, rho = {da.get('rho')}, "
#               f"nens = {da.get('nens')}", flush=True)


# def training_basins(cfg: dict) -> list[str]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     return sorted(b.zfill(8) for b in s["train_basins"])


# def da_settings(cfg: dict) -> dict | None:
#     """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
#     da = dict(cfg.get("da", {}))
#     if not da.pop("enabled", True):
#         print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
#         return None
#     fields = EnKFConfig.__dataclass_fields__
#     return {k: v for k, v in da.items() if k in fields}


# # =========================================================
# # Main entry point (called by run_budyko_da_model.py)
# # =========================================================
# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()
#     lam_basin = {k.zfill(8): float(v) for k, v in
#                  load_json(resolve_path(paths.get("basin_lambda", os.path.relpath(cal.LAMBDA_FILE, PROJECT_ROOT)))).items()}

#     subset = cfg.get("basins", {}).get("subset")
#     basins = [b for b in (subset or d["basins"]) if b in d["col"]]

#     if cfg.get("da", {}).get("tune", False):
#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], "BUDYKO")).items()}
#         inputs = [(b, {k: float(params[b][k]) for k in cal.PARAMS["BUDYKO"]}, lam_basin[b])
#                   for b in training_basins(cfg) if b in d["col"] and b in params and b in lam_basin]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return
#     apply_tuned_da(cfg, base_result_dir)

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         model_sc = "BUDYKO" if sc == "BUDYKO_DA" else sc
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         if sc == "BUDYKO_DA" and "Qb" not in d:
#             d["Qb"] = load_qb(d["basins"], d["idx"])

#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"], model_sc)).items()}
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             if b not in params:
#                 continue
#             lam = lam_basin.get(b, np.nan) if model_sc == "BUDYKO" else np.nan
#             if model_sc == "BUDYKO" and not np.isfinite(lam):
#                 continue
#             x = {k: float(params[b][k]) for k in cal.PARAMS[model_sc]}
#             tasks.append((b, x, lam, result_dir, {}, da) if da is not None
#                          else (b, sc, x, lam, result_dir, {}))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
#         summarize(df, sc)
#         print(f"  results in {result_dir}", flush=True)








# """
# run_simulation.py — basin-level simulation engine (param_mode CALIBRATED,
# "Simulation_with_BASIN_CALIB_PARAMS"), called by run.py.

# Scenarios
#     BASE       two-store model, ET = Ke * PET * min(1, S / (LP * Smax)) (HBV form)
#     BUDYKO     two-store model, Horton Index ET (Abeshu & Li, 2021, Eq. 13),
#                lambda per basin
#     BUDYKO_DA  state EnKF (Moradkhani et al., 2005, Section 2; src/enkf.py) on the
#                BUDYKO model, assimilating Budyko (Horton Index) ET computed from
#                PET, observed baseflow (data/processed/Qb_USGS.feather) and lambda

# Parameters      paths.calibrated_params with {scenario} -> BASE / BUDYKO
#                 (written by scripts/calibration.py)
# Inputs/model    shared with scripts/calibration.py (same data, warm-up, periods, KGE),
#                 so simulations reproduce the calibration exactly.

# Outputs (<result_dir>/<SCENARIO folder>/)
#     results_<SCENARIO>_<basin>.feather   monthly P, PET, ET, Q_obs, Q_sim, Qs, Qb, R,
#                                           Perc, S, G, dS, mass_residual
#     metrics_<SCENARIO>.csv               KGE_cal (2001-2009), KGE_val (2010-2014),
#                                           KGE_all and NSE_all (2001-2014), max |mass residual|
#   BUDYKO_DA additionally: forecast (prior) ensemble mean/sd/percentiles of Q and ET,
#   open-loop Q and ET, ET_obs, analysis S and G, DA increment, innovations;
#   metrics for the DA forecast and the open loop, NRR of the ET ensemble.
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import sys
# import time
# from multiprocessing import cpu_count, get_context

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402  (shared data loading, warm-up, periods, KGE)
# from src.enkf import EnKFConfig, budyko_et_observation, nrr, run_enkf, tune_basin  # noqa: E402
# from src.model import run_model  # noqa: E402


# # =========================================================
# # Scenario helpers (unchanged interface)
# # =========================================================
# def scenario_folder_name(scenario: str) -> str:
#     s = str(scenario).strip().upper()
#     return {"BASE": "BASE_MODEL", "BUDYKO": "BUDYKO_MODEL", "BUDYKO_DA": "BUDYKO_DA"}.get(s, f"{s}_SCENARIO")


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL", "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA", "ASSIMILATION": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s!r}")
#     return mapping[s]


# def scenarios_from_cfg(cfg: dict) -> list[str]:
#     s = normalize_scenario_key(cfg["scenario"])
#     return ["BASE", "BUDYKO", "BUDYKO_DA"] if s == "ALL" else [s]


# def resolve_path(template: str, scenario: str | None = None) -> str:
#     path = template.format(scenario=scenario) if scenario else template
#     return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# def load_json(path: str) -> dict:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Not found: {path}\nRun the corresponding calibration first.")
#     with open(path) as f:
#         return json.load(f)


# # =========================================================
# # One basin, one scenario (shared with the global engine)
# # =========================================================
# def nse(obs: np.ndarray, sim: np.ndarray) -> float:
#     m = np.isfinite(obs) & np.isfinite(sim)
#     o, s = obs[m], sim[m]
#     if o.size < cal.MIN_VALID_MONTHS or o.var() == 0:
#         return np.nan
#     return 1.0 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


# def simulate_basin(args) -> dict | None:
#     """args = (basin, scenario, x (param dict), lam, result_dir, extra metric fields)."""
#     b, scenario, x, lam, result_dir, extra = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j]

#     out = cal.simulate(P, Ep, cal.make_params(x, lam), scenario)
#     tag = scenario.lower()
#     df = pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep,
#         f"ET_{tag}": out["E"], "Q_obs": Qobs, f"Q_{tag}": out["Q"],
#         "Qs": out["Qs"], "Qb": out["Qb"], "R": out["R"], "Perc": out["Perc"],
#         "S": out["S"], "G": out["G"], "dS": out["dS"], "mass_residual": out["mass_residual"],
#     })
#     df.to_feather(os.path.join(result_dir, f"results_{scenario}_{b}.feather"))

#     q = out["Q"]
#     eval_mask = D["cal"] | D["val"]
#     return {"gauge_id": b, "scenario": scenario, **extra,
#             "KGE_cal": cal.kge_2012(Qobs[D["cal"]], q[D["cal"]]),
#             "KGE_val": cal.kge_2012(Qobs[D["val"]], q[D["val"]]),
#             "KGE_all": cal.kge_2012(Qobs[eval_mask], q[eval_mask]),
#             "NSE_all": nse(Qobs[eval_mask], q[eval_mask]),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(out["mass_residual"]))),
#             "lambda": lam if scenario == "BUDYKO" else np.nan, **x}


# def load_qb(basins: list[str], idx) -> np.ndarray:
#     """Observed monthly baseflow (mm/month), aligned to the input months and basins."""
#     path = os.path.join(cal.DATA_DIR, "Qb_USGS.feather")
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"{path} not found; create it before running BUDYKO_DA.")
#     q = pd.read_feather(path)
#     q["Date"] = pd.to_datetime(q["Date"])
#     q = q.set_index("Date")
#     q.columns = q.columns.astype(str).str.zfill(8)
#     return q.reindex(index=idx, columns=basins).to_numpy(dtype=float)


# def warmup_states(P, Ep, p, scenario):
#     """Initial states identical to calibration.simulate (first 12 months cycled)."""
#     S, G = 0.5 * p.Smax, 0.0
#     for _ in range(cal.WARMUP_CYCLES):
#         w = run_model(P[:12], Ep[:12], p, S, G, scenario)
#         S, G = w["S"][-1], w["G"][-1]
#     return S, G


# def simulate_basin_da(args) -> dict | None:
#     """args = (basin, x, lam, result_dir, extra, da_cfg dict)."""
#     b, x, lam, result_dir, extra, da = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qobs, Qb = D["P"][:, j], D["Ep"][:, j], D["Q"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     cfg = EnKFConfig(**da)

#     y = budyko_et_observation(Ep, Qb, lam, cfg.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     a = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=True)
#     o = run_enkf(P, Ep, y, p, S0, G0, cfg, assimilate=False)

#     pd.DataFrame({
#         "time": D["idx"], "P": P, "PET": Ep, "Qb_obs": Qb, "ET_obs": y, "Q_obs": Qobs,
#         "ET_da": a["ET_f"], "ET_da_sd": a["ET_f_sd"],
#         "Q_da": a["Q_f"], "Q_da_sd": a["Q_f_sd"], "Q_da_p05": a["Q_f_p05"], "Q_da_p95": a["Q_f_p95"],
#         "ET_ol": o["ET_f"], "Q_ol": o["Q_f"], "Q_ol_p05": o["Q_f_p05"], "Q_ol_p95": o["Q_f_p95"],
#         "S_a": a["S_a"], "G_a": a["G_a"], "dS_forecast": a["dS_f"],
#         "increment": a["increment"], "bound_adjust": a["bound_adjust"],
#         "innovation": a["innovation"], "assimilated": a["assimilated"],
#         "mass_residual_forecast": a["mass_residual"],
#     }).to_feather(os.path.join(result_dir, f"results_BUDYKO_DA_{b}.feather"))

#     c, v = D["cal"], D["val"]
#     ev = c | v
#     return {"gauge_id": b, "scenario": "BUDYKO_DA", **extra, "lambda": lam,
#             "KGE_cal": cal.kge_2012(Qobs[c], a["Q_f"][c]),
#             "KGE_val": cal.kge_2012(Qobs[v], a["Q_f"][v]),
#             "KGE_all": cal.kge_2012(Qobs[ev], a["Q_f"][ev]),
#             "NSE_all": nse(Qobs[ev], a["Q_f"][ev]),
#             "KGE_cal_openloop": cal.kge_2012(Qobs[c], o["Q_f"][c]),
#             "KGE_val_openloop": cal.kge_2012(Qobs[v], o["Q_f"][v]),
#             "KGE_ET_da": cal.kge_2012(y[ev], a["ET_f"][ev]),
#             "KGE_ET_openloop": cal.kge_2012(y[ev], o["ET_f"][ev]),
#             "NRR_ET": nrr(a["ET_f_ens"][ev], y[ev]),
#             "n_assimilated": int(a["assimilated"][ev].sum()),
#             "mean_abs_increment": float(np.nanmean(np.abs(a["increment"][ev]))),
#             "mean_increment": float(np.nanmean(a["increment"][ev])),
#             "max_abs_mass_residual": float(np.nanmax(np.abs(a["mass_residual"]))), **x}


# # =========================================================
# # DA tuning (da.tune: true) — Moradkhani et al. (2005), Sections 2.2-2.3
# # =========================================================
# def _tune_task(args):
#     b, x, lam, base, combos = args
#     D = cal._D
#     j = D["col"][b]
#     P, Ep, Qb = D["P"][:, j], D["Ep"][:, j], D["Qb"][:, j]
#     p = cal.make_params(x, lam)
#     y = budyko_et_observation(Ep, Qb, lam, base.qb_min)
#     S0, G0 = warmup_states(P, Ep, p, "BUDYKO")
#     return tune_basin(P, Ep, y, p, S0, G0, base, combos, D["cal"])


# def run_da_tuning(cfg: dict, d: dict, basin_inputs: list[tuple], result_dir: str) -> None:
#     """
#     basin_inputs: [(basin, param dict, lambda), ...] for the training basins.
#     Grid over da.tune_gammas x da.tune_rhos at nens = da.nens, then a sweep over
#     da.tune_nens at the combination with median NRR closest to 1 (calibration period).
#     """
#     da = dict(cfg.get("da", {}))
#     base = EnKFConfig(**{k: v for k, v in da.items() if k in EnKFConfig.__dataclass_fields__})
#     gammas = da.get("tune_gammas", [0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25])
#     rhos = da.get("tune_rhos", [0.05, 0.10, 0.15, 0.20, 0.25])
#     nens_sweep = da.get("tune_nens", [20, 30, 40, 50, 60, 80, 100])
#     os.makedirs(result_dir, exist_ok=True)
#     if "Qb" not in d:
#         d["Qb"] = load_qb(d["basins"], d["idx"])
#     print(f"DA tuning on {len(basin_inputs)} training basins (calibration period)", flush=True)

#     def collect(combos, label):
#         tasks = [(b, x, lam, base, combos) for b, x, lam in basin_inputs]
#         rows = [r for res in run_tasks(tasks, d, cfg, label, fn=_tune_task) for r in res]
#         df = pd.DataFrame(rows, columns=["gamma", "rho", "nens", "NRR"])
#         g = df.groupby(["gamma", "rho", "nens"])["NRR"]
#         return pd.DataFrame({"NRR_median": g.median(), "NRR_q25": g.quantile(0.25),
#                              "NRR_q75": g.quantile(0.75), "n_basins": g.count()}).reset_index()

#     grid = collect([(gm, rh, base.nens) for gm in gammas for rh in rhos], "tuning grid")
#     best = grid.iloc[(grid["NRR_median"] - 1.0).abs().argmin()]
#     print(f"\nMedian NRR (nens = {base.nens}); rows gamma, columns rho:")
#     print(grid.pivot(index="gamma", columns="rho", values="NRR_median").round(3).to_string())
#     print(f"Closest to 1: gamma = {best.gamma}, rho = {best.rho}, NRR = {best.NRR_median:.3f}", flush=True)

#     sweep = collect([(best.gamma, best.rho, n) for n in nens_sweep], "ensemble size")
#     print("\nEnsemble size at the selected gamma and rho:")
#     print(sweep[["nens", "NRR_median", "NRR_q25", "NRR_q75"]].round(3).to_string(index=False))

#     path = os.path.join(result_dir, "enkf_tuning_nrr.csv")
#     pd.concat([grid.assign(stage="grid"), sweep.assign(stage="ensemble_size")]).to_csv(path, index=False)
#     print(f"\nSaved {path}\nSet da.gamma, da.rho, da.nens in config.yaml and da.tune: false to run the DA.",
#           flush=True)


# def run_tasks(tasks: list, d: dict, cfg: dict, desc: str, fn=None) -> list[dict]:
#     par = cfg.get("parallel", {})
#     workers = int(par.get("max_workers", -1))
#     workers = max(1, cpu_count() - 1) if workers <= 0 else workers
#     cal.init_worker(d)
#     rows, t = [], time.time()
#     if bool(par.get("enabled", True)) and workers > 1:
#         with get_context("spawn").Pool(workers, initializer=cal.init_worker, initargs=(d,)) as pool:
#             for n, r in enumerate(pool.imap_unordered(fn or _safe, tasks), 1):
#                 if r is not None:
#                     rows.append(r)
#                 if n % 50 == 0 or n == len(tasks):
#                     print(f"  {desc}: {n}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
#     else:
#         for n, task in enumerate(tasks, 1):
#             r = (fn or _safe)(task)
#             if r is not None:
#                 rows.append(r)
#     return rows


# def _safe(task):
#     try:
#         return simulate_basin(task)
#     except Exception as exc:  # keep the run going, report the basin
#         logging.error(f"Basin {task[0]} ({task[1]}) failed: {exc}")
#         return None


# def _safe_da(task):
#     try:
#         return simulate_basin_da(task)
#     except Exception as exc:
#         logging.error(f"Basin {task[0]} (BUDYKO_DA) failed: {exc}")
#         return None


# def summarize(df: pd.DataFrame, label: str) -> None:
#     print(f"  {label}: n = {len(df)} | median KGE cal {df['KGE_cal'].median():.3f}, "
#           f"val {df['KGE_val'].median():.3f} | KGE_val >= 0.5: {(df['KGE_val'] >= 0.5).mean():.3f} | "
#           f"max |mass residual| {df['max_abs_mass_residual'].max():.2e} mm", flush=True)
#     if "NRR_ET" in df:
#         print(f"  {label}: open loop median KGE cal {df['KGE_cal_openloop'].median():.3f}, "
#               f"val {df['KGE_val_openloop'].median():.3f} | median NRR(ET) {df['NRR_ET'].median():.3f} | "
#               f"median |increment| {df['mean_abs_increment'].median():.2f} mm/month", flush=True)


# def training_basins(cfg: dict) -> list[str]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     return sorted(b.zfill(8) for b in s["train_basins"])


# def da_settings(cfg: dict) -> dict | None:
#     """EnKFConfig fields from config.yaml (da block); None if DA is disabled."""
#     da = dict(cfg.get("da", {}))
#     if not da.pop("enabled", True):
#         print("  BUDYKO_DA skipped: da.enabled is false.", flush=True)
#         return None
#     fields = EnKFConfig.__dataclass_fields__
#     return {k: v for k, v in da.items() if k in fields}


# # =========================================================
# # Main entry point (called by run.py)
# # =========================================================
# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()
#     lam_basin = {k.zfill(8): float(v) for k, v in
#                  load_json(resolve_path(paths.get("basin_lambda", os.path.relpath(cal.LAMBDA_FILE, PROJECT_ROOT)))).items()}

#     subset = cfg.get("basins", {}).get("subset")
#     basins = [b for b in (subset or d["basins"]) if b in d["col"]]

#     if cfg.get("da", {}).get("tune", False):
#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"])).items()}
#         inputs = [(b, {k: float(params[b][k]) for k in cal.PARAMS["BUDYKO"]}, lam_basin[b])
#                   for b in training_basins(cfg) if b in d["col"] and b in params and b in lam_basin]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         model_sc = "BUDYKO" if sc == "BUDYKO_DA" else sc
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         if sc == "BUDYKO_DA" and "Qb" not in d:
#             d["Qb"] = load_qb(d["basins"], d["idx"])

#         params = {k.zfill(8): v for k, v in load_json(resolve_path(paths["calibrated_params"])).items()}
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc))
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             if b not in params:
#                 continue
#             lam = lam_basin.get(b, np.nan) if model_sc == "BUDYKO" else np.nan
#             if model_sc == "BUDYKO" and not np.isfinite(lam):
#                 continue
#             x = {k: float(params[b][k]) for k in cal.PARAMS[model_sc]}
#             tasks.append((b, x, lam, result_dir, {}, da) if da is not None
#                          else (b, sc, x, lam, result_dir, {}))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}.csv"), index=False)
#         summarize(df, sc)
#         print(f"  results in {result_dir}", flush=True)









