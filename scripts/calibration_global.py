# calibration_global.py
"""
Global calibration of the PHM two-store model (src/model.py) from CAMELS SAC-SMA outputs
(channel 1): one parameter set common to all training basins, applied unchanged to the
test basins by all scenarios (run_simulation_uncalib_global.py).

Channel 1, training basins only (model, inputs, periods, warm-up and metric as in calibration.py)
    The PHM runs month by month with ET given by SAC-SMA ET (ET = min(ET_SACSMA, S2)).
    1. SCE-UA calibrates one common Smax, Kperc, Kb, Cqq against SAC-SMA MOD_RUN.
    2. One common Ke from the same runs: ET_SACSMA = Ke * PET * min(1, S2 / Smax),
       least squares over the calibration months of all training basins, within
       0 < Ke <= 1 (as in calibration.py).
No data of a test basin is used.

Basin split
    SCE_global_params/basin_split.json (existing split, reused). If absent, a
    70/30 random split (seed 42) is created and saved there.

Objective (minimized)
    1 - [mean KGE-2012 against SAC-SMA MOD_RUN over training basins (calibration period)
    minus a penalty equal to the fraction of training basins with non-finite KGE];
    parameter sets valid in fewer than 80 % of training basins are rejected.
    SCE-UA settings as in calibration.py (ngs = 5, kstop = 100, pcento = peps = 1e-7).

Reported (training basins only, channel-1 Q against MOD_RUN)
    KGE_cal (2001-2009), KGE_val (2010-2014), frac_ET_capped.
    Test basins are evaluated only in the simulation step, against USGS streamflow.

Run
    python -u scripts/calibration_global.py
Outputs (SCE_global_params/)
    global_calibrated_params_PHM.json
    global_calibration_summary_PHM.json
    train_basin_metrics_PHM.csv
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
for p in (PROJECT_ROOT, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from calibration import (BOUNDS, CAL_PARAMS, KSTOP, NGS, PCENTO, PEPS, SEED,  # noqa: E402
                         channel1_metrics, init_worker, ke_from_terms, load_inputs)

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_global_params")
SPLIT_FILE = os.path.join(OUT_DIR, "basin_split.json")
REPS_GLOBAL = 3000
MIN_VALID_BASIN_FRACTION = 0.8
INVALID_BASIN_PENALTY = 1.0
TRAIN_FRACTION, SPLIT_SEED = 0.7, 42


# --------------------------------------------------------------------------------------
# Basin split
# --------------------------------------------------------------------------------------
def resolve_basin_split(all_basins: list[str]) -> tuple[list[str], list[str]]:
    if os.path.exists(SPLIT_FILE):
        with open(SPLIT_FILE) as f:
            s = json.load(f)
        train = sorted(b.zfill(8) for b in s["train_basins"] if b.zfill(8) in all_basins)
        test = sorted(b.zfill(8) for b in s["test_basins"] if b.zfill(8) in all_basins)
        print(f"Split: existing {SPLIT_FILE}", flush=True)
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        shuffled = np.array(sorted(all_basins), dtype=object)
        rng.shuffle(shuffled)
        n_train = int(round(TRAIN_FRACTION * len(shuffled)))
        train, test = sorted(shuffled[:n_train].tolist()), sorted(shuffled[n_train:].tolist())
        with open(SPLIT_FILE, "w") as f:
            json.dump({"train_basins": train, "test_basins": test,
                       "n_train": len(train), "n_test": len(test)}, f, indent=2)
        print(f"Split: new 70/30 (seed {SPLIT_SEED}) saved to {SPLIT_FILE}", flush=True)
    if set(train) & set(test):
        raise ValueError("Train/test split overlaps.")
    return train, test


# --------------------------------------------------------------------------------------
# SpotPY global model class (channel 1)
# --------------------------------------------------------------------------------------
def _metrics_task(args):
    b, x = args
    return channel1_metrics(b, x)


class GlobalTwoStoreModelSCE:
    def __init__(self, train, pool):
        self.train, self.pool = train, pool

    def parameters(self):
        return spotpy.parameter.generate(
            [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in CAL_PARAMS])

    def simulation(self, x):
        x = dict(zip(CAL_PARAMS, map(float, x)))
        out = self.pool.map(_metrics_task, [(b, x) for b in self.train], chunksize=8)
        return [m["KGE_cal"] if np.isfinite(m["KGE_cal"]) else np.nan for m in out]

    def evaluation(self):
        return [1.0] * len(self.train)

    def objectivefunction(self, simulation, evaluation, params=None):
        k = np.asarray(simulation, dtype=float)
        valid = np.isfinite(k)
        frac = valid.mean()
        if frac < MIN_VALID_BASIN_FRACTION:
            return 1e6
        return 1.0 - (float(k[valid].mean()) - INVALID_BASIN_PENALTY * (1.0 - frac))


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Global PHM calibration (channel 1: SAC-SMA ET given) | workers {a.workers}", flush=True)

    d = load_inputs()
    init_worker(d)
    train, test = resolve_basin_split(d["basins"])
    print(f"Training basins {len(train)} | test basins {len(test)}", flush=True)

    with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
        sampler = spotpy.algorithms.sceua(GlobalTwoStoreModelSCE(train, pool),
                                          dbname="sce_global", dbformat="ram",
                                          save_sim=False, random_state=SEED)
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            sampler.sample(REPS_GLOBAL, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
            res = sampler.getdata()
            i, _ = spotpy.analyser.get_minlikeindex(res)
        x = {n: float(res["par" + n][i]) for n in CAL_PARAMS}
        n_evals = int(sampler.status.rep)
        print(f"SCE-UA: {n_evals} evaluations in {time.time() - t:.0f} s", flush=True)

        # training basins: KGE, ET-cap fraction and the sums for the common Ke
        ms = pool.map(_metrics_task, [(b, x) for b in train], chunksize=8)

    sxy, sxx = sum(m["sxy"] for m in ms), sum(m["sxx"] for m in ms)
    x["Ke"] = ke_from_terms(sxy, sxx)
    print("Global parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

    df = pd.DataFrame([{"basin": b, "KGE_cal": m["KGE_cal"], "KGE_val": m["KGE_val"],
                        "frac_ET_capped": m["frac_ET_capped"]} for b, m in zip(train, ms)]
                      ).set_index("basin")
    print(f"\n[train] n = {len(df)} (channel-1 Q against SAC-SMA MOD_RUN)")
    print(f"  median KGE cal (2001-2009) {df['KGE_cal'].median():.3f} | "
          f"val (2010-2014) {df['KGE_val'].median():.3f}")
    print(f"  months with ET_SACSMA > S2 (ET = S2): median fraction {df['frac_ET_capped'].median():.3f} | "
          f"basins above 0.05: {(df['frac_ET_capped'] > 0.05).sum()}", flush=True)

    summary = {"n_train": len(train), "n_test": len(test), "n_evals": n_evals, "params": x,
               "median_train_KGE_cal": float(df["KGE_cal"].median()),
               "median_train_KGE_val": float(df["KGE_val"].median()),
               "median_train_frac_ET_capped": float(df["frac_ET_capped"].median())}
    with open(os.path.join(OUT_DIR, "global_calibrated_params_PHM.json"), "w") as f:
        json.dump(x, f, indent=2)
    with open(os.path.join(OUT_DIR, "global_calibration_summary_PHM.json"), "w") as f:
        json.dump(summary, f, indent=2)
    df.round(4).to_csv(os.path.join(OUT_DIR, "train_basin_metrics_PHM.csv"))
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()












# # calibration_global.py
# """
# Global SCE-UA calibration of the PHM two-store model (src/model.py), outside DA:
# one parameter set shared by all training basins, applied unchanged to the test
# basins. As in calibration.py, the PHM is calibrated separately with each ET
# formulation (--et BASE -> BASE scenario; --et BUDYKO -> BUDYKO and BUDYKO_DA).
# Model, parameters, inputs, periods, warm-up and metric are identical to calibration.py.

# Basin split
#     SCE_global_params/basin_split.json (existing split, reused). If absent, a
#     70/30 random split (seed 42) is created and saved there.

# Lambda (BUDYKO)
#     Calibrated together with the other PHM parameters: one common lambda, like every
#     other parameter in global mode (no external lambda).

# Objective
#     mean KGE-2012 over training basins (calibration period) minus a penalty
#     equal to the fraction of training basins with non-finite KGE; parameter
#     sets valid in fewer than 80 % of training basins are rejected.

# Run
#     python -u scripts/calibration_global.py --et BASE
#     python -u scripts/calibration_global.py --et BUDYKO
# Outputs (SCE_global_params/)
#     global_calibrated_params_<ET>.json
#     global_calibration_summary_<ET>.json
#     train_basin_metrics_<ET>.csv, test_basin_metrics_<ET>.csv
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

# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# from calibration import (BOUNDS, KSTOP, NGS, PARAMS, PCENTO, PEPS, SEED,  # noqa: E402
#                          basin_metrics, init_worker, load_inputs)

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_global_params")
# SPLIT_FILE = os.path.join(OUT_DIR, "basin_split.json")
# REPS_GLOBAL = 3000
# MIN_VALID_BASIN_FRACTION = 0.8
# INVALID_BASIN_PENALTY = 1.0
# TRAIN_FRACTION, SPLIT_SEED = 0.7, 42


# # --------------------------------------------------------------------------------------
# # Basin split
# # --------------------------------------------------------------------------------------
# def resolve_basin_split(all_basins: list[str]) -> tuple[list[str], list[str]]:
#     if os.path.exists(SPLIT_FILE):
#         with open(SPLIT_FILE) as f:
#             s = json.load(f)
#         train = sorted(b.zfill(8) for b in s["train_basins"] if b.zfill(8) in all_basins)
#         test = sorted(b.zfill(8) for b in s["test_basins"] if b.zfill(8) in all_basins)
#         print(f"Split: existing {SPLIT_FILE}", flush=True)
#     else:
#         rng = np.random.default_rng(SPLIT_SEED)
#         shuffled = np.array(sorted(all_basins), dtype=object)
#         rng.shuffle(shuffled)
#         n_train = int(round(TRAIN_FRACTION * len(shuffled)))
#         train, test = sorted(shuffled[:n_train].tolist()), sorted(shuffled[n_train:].tolist())
#         with open(SPLIT_FILE, "w") as f:
#             json.dump({"train_basins": train, "test_basins": test,
#                        "n_train": len(train), "n_test": len(test)}, f, indent=2)
#         print(f"Split: new 70/30 (seed {SPLIT_SEED}) saved to {SPLIT_FILE}", flush=True)
#     if set(train) & set(test):
#         raise ValueError("Train/test split overlaps.")
#     return train, test


# # --------------------------------------------------------------------------------------
# # SpotPY global model class
# # --------------------------------------------------------------------------------------
# def _kge_task(args):
#     b, x, lam, scenario = args
#     return basin_metrics(b, x, lam, scenario)


# class GlobalTwoStoreModelSCE:
#     def __init__(self, train, lam, scenario, pool):
#         self.train, self.lam, self.scenario, self.pool = train, lam, scenario, pool
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         x = dict(zip(self.names, map(float, x)))
#         out = self.pool.map(_kge_task, [(b, x, self.lam[b], self.scenario) for b in self.train],
#                             chunksize=8)
#         return [k if np.isfinite(k) else np.nan for k, _ in out]

#     def evaluation(self):
#         return [1.0] * len(self.train)

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = np.asarray(simulation, dtype=float)
#         valid = np.isfinite(k)
#         frac = valid.mean()
#         if frac < MIN_VALID_BASIN_FRACTION:
#             return 9999.0
#         return -(float(k[valid].mean()) - INVALID_BASIN_PENALTY * (1.0 - frac))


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
#     print(f"Global PHM calibration | ET {a.et} | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     train, test = resolve_basin_split(d["basins"])
#     sc = a.et

#     # lambda (BUDYKO) is one of the calibrated common parameters, so no per-basin value
#     lam = {b: np.nan for b in train + test}
#     print(f"Training basins {len(train)} | test basins {len(test)}", flush=True)

#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         sampler = spotpy.algorithms.sceua(GlobalTwoStoreModelSCE(train, lam, sc, pool),
#                                           dbname="sce_global", dbformat="ram",
#                                           save_sim=False, random_state=SEED)
#         t = time.time()
#         with contextlib.redirect_stdout(io.StringIO()):
#             sampler.sample(REPS_GLOBAL, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#             res = sampler.getdata()
#             i, _ = spotpy.analyser.get_minlikeindex(res)
#         x = {n: float(res["par" + n][i]) for n in PARAMS[sc]}
#         print(f"SCE-UA: {len(res)} evaluations in {time.time() - t:.0f} s", flush=True)
#         print("Global parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

#         tables = {}
#         for group, basins in (("train", train), ("test", test)):
#             ks = pool.map(_kge_task, [(b, x, lam[b], sc) for b in basins], chunksize=8)
#             tables[group] = pd.DataFrame(
#                 [{"basin": b, "KGE_cal": kc, "KGE_val": kv} for b, (kc, kv) in zip(basins, ks)]
#             ).set_index("basin")

#     summary = {"et": sc, "n_train": len(train), "n_test": len(test), "n_evals": int(len(res)), "params": x}
#     for g, df in tables.items():
#         print(f"\n[{g}] n = {len(df)}")
#         print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#         print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")
#         for c in ("KGE_cal", "KGE_val"):
#             summary[f"median_{g}_{c}"] = float(df[c].median())

#     with open(os.path.join(OUT_DIR, f"global_calibrated_params_{sc}.json"), "w") as f:
#         json.dump(x, f, indent=2)
#     with open(os.path.join(OUT_DIR, f"global_calibration_summary_{sc}.json"), "w") as f:
#         json.dump(summary, f, indent=2)
#     for g, df in tables.items():
#         df.round(4).to_csv(os.path.join(OUT_DIR, f"{g}_basin_metrics_{sc}.csv"))
#     print(f"\nSaved results to {OUT_DIR}")


# if __name__ == "__main__":
#     main()









# # calibration_global.py
# """
# Global SCE-UA calibration of the PHM two-store model (src/model.py), outside DA:
# one parameter set shared by all training basins, applied unchanged to the test
# basins. As in calibration.py, the PHM is calibrated separately with each ET
# formulation (--et BASE -> BASE scenario; --et BUDYKO -> BUDYKO and BUDYKO_DA).
# Model, parameters, inputs, periods, warm-up and metric are identical to calibration.py.

# Basin split
#     SCE_global_params/basin_split.json (existing split, reused). If absent, a
#     70/30 random split (seed 42) is created and saved there.

# Lambda (BUDYKO; not calibrated here)
#     Every basin (training and test) uses its own lambda from
#     scripts/calibrate_hi_lambda.py (SCE_HI_params/HI_lambda_calibrated_SACSMA.json),
#     the same value as in the basin-level runs.

# Objective
#     mean KGE-2012 over training basins (calibration period) minus a penalty
#     equal to the fraction of training basins with non-finite KGE; parameter
#     sets valid in fewer than 80 % of training basins are rejected.

# Run
#     python -u scripts/calibration_global.py --et BASE
#     python -u scripts/calibration_global.py --et BUDYKO
# Outputs (SCE_global_params/)
#     global_calibrated_params_<ET>.json
#     global_lambda.json                   {basin: lambda for BUDYKO, train + test} (copy of the calibrated values)
#     global_calibration_summary_<ET>.json
#     train_basin_metrics_<ET>.csv, test_basin_metrics_<ET>.csv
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

# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# from calibration import (BOUNDS, KSTOP, NGS, PARAMS, PCENTO, PEPS, SEED,  # noqa: E402
#                          basin_metrics, init_worker, load_inputs)

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_global_params")
# SPLIT_FILE = os.path.join(OUT_DIR, "basin_split.json")
# REPS_GLOBAL = 3000
# MIN_VALID_BASIN_FRACTION = 0.8
# INVALID_BASIN_PENALTY = 1.0
# TRAIN_FRACTION, SPLIT_SEED = 0.7, 42


# # --------------------------------------------------------------------------------------
# # Split and lambda transfer
# # --------------------------------------------------------------------------------------
# def resolve_basin_split(all_basins: list[str]) -> tuple[list[str], list[str]]:
#     if os.path.exists(SPLIT_FILE):
#         with open(SPLIT_FILE) as f:
#             s = json.load(f)
#         train = sorted(b.zfill(8) for b in s["train_basins"] if b.zfill(8) in all_basins)
#         test = sorted(b.zfill(8) for b in s["test_basins"] if b.zfill(8) in all_basins)
#         print(f"Split: existing {SPLIT_FILE}", flush=True)
#     else:
#         rng = np.random.default_rng(SPLIT_SEED)
#         shuffled = np.array(sorted(all_basins), dtype=object)
#         rng.shuffle(shuffled)
#         n_train = int(round(TRAIN_FRACTION * len(shuffled)))
#         train, test = sorted(shuffled[:n_train].tolist()), sorted(shuffled[n_train:].tolist())
#         with open(SPLIT_FILE, "w") as f:
#             json.dump({"train_basins": train, "test_basins": test,
#                        "n_train": len(train), "n_test": len(test)}, f, indent=2)
#         print(f"Split: new 70/30 (seed {SPLIT_SEED}) saved to {SPLIT_FILE}", flush=True)
#     if set(train) & set(test):
#         raise ValueError("Train/test split overlaps.")
#     return train, test


# # --------------------------------------------------------------------------------------
# # SpotPY global model class
# # --------------------------------------------------------------------------------------
# def _kge_task(args):
#     b, x, lam, scenario = args
#     return basin_metrics(b, x, lam, scenario)


# class GlobalTwoStoreModelSCE:
#     def __init__(self, train, lam, scenario, pool):
#         self.train, self.lam, self.scenario, self.pool = train, lam, scenario, pool
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         x = dict(zip(self.names, map(float, x)))
#         out = self.pool.map(_kge_task, [(b, x, self.lam[b], self.scenario) for b in self.train],
#                             chunksize=8)
#         return [k if np.isfinite(k) else np.nan for k, _ in out]

#     def evaluation(self):
#         return [1.0] * len(self.train)

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = np.asarray(simulation, dtype=float)
#         valid = np.isfinite(k)
#         frac = valid.mean()
#         if frac < MIN_VALID_BASIN_FRACTION:
#             return 9999.0
#         return -(float(k[valid].mean()) - INVALID_BASIN_PENALTY * (1.0 - frac))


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
#     print(f"Global PHM calibration | ET {a.et} | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     train, test = resolve_basin_split(d["basins"])
#     sc = a.et

#     # lambda: every basin uses its own calibrated value (calibrate_hi_lambda.py)
#     lam_bud = {b: d["lam"][b] for b in train + test if b in d["lam"]}
#     print(f"Lambda: own calibrated value for {len(lam_bud)} basins", flush=True)
#     if sc == "BUDYKO":
#         train = [b for b in train if b in lam_bud]
#         test = [b for b in test if b in lam_bud]
#         lam = lam_bud
#     else:
#         lam = {b: np.nan for b in train + test}
#     print(f"Training basins {len(train)} | test basins {len(test)}", flush=True)

#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         sampler = spotpy.algorithms.sceua(GlobalTwoStoreModelSCE(train, lam, sc, pool),
#                                           dbname="sce_global", dbformat="ram",
#                                           save_sim=False, random_state=SEED)
#         t = time.time()
#         with contextlib.redirect_stdout(io.StringIO()):
#             sampler.sample(REPS_GLOBAL, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#             res = sampler.getdata()
#             i, _ = spotpy.analyser.get_minlikeindex(res)
#         x = {n: float(res["par" + n][i]) for n in PARAMS[sc]}
#         print(f"SCE-UA: {len(res)} evaluations in {time.time() - t:.0f} s", flush=True)
#         print("Global parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

#         tables = {}
#         for group, basins in (("train", train), ("test", test)):
#             ks = pool.map(_kge_task, [(b, x, lam[b], sc) for b in basins], chunksize=8)
#             tables[group] = pd.DataFrame(
#                 [{"basin": b, "KGE_cal": kc, "KGE_val": kv} for b, (kc, kv) in zip(basins, ks)]
#             ).set_index("basin")

#     summary = {"et": sc, "n_train": len(train), "n_test": len(test), "n_evals": int(len(res)), "params": x}
#     for g, df in tables.items():
#         print(f"\n[{g}] n = {len(df)}")
#         print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#         print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")
#         for c in ("KGE_cal", "KGE_val"):
#             summary[f"median_{g}_{c}"] = float(df[c].median())

#     with open(os.path.join(OUT_DIR, f"global_calibrated_params_{sc}.json"), "w") as f:
#         json.dump(x, f, indent=2)
#     with open(os.path.join(OUT_DIR, "global_lambda.json"), "w") as f:
#         json.dump({b: float(v) for b, v in lam_bud.items()}, f, indent=2)
#     with open(os.path.join(OUT_DIR, f"global_calibration_summary_{sc}.json"), "w") as f:
#         json.dump(summary, f, indent=2)
#     for g, df in tables.items():
#         df.round(4).to_csv(os.path.join(OUT_DIR, f"{g}_basin_metrics_{sc}.csv"))
#     print(f"\nSaved results to {OUT_DIR}")


# if __name__ == "__main__":
#     main()














# # calibration_global.py
# """
# Global SCE-UA calibration of the PHM two-store model (src/model.py), outside DA:
# one parameter set shared by all training basins, applied unchanged to the test
# basins. Model, ET used during calibration, parameters, inputs, periods, warm-up
# and metric are identical to calibration.py. The same parameters are used by all
# scenarios (BASE, BUDYKO, BUDYKO_DA).

# Basin split
#     SCE_global_params/basin_split.json (existing split, reused). If absent, a
#     70/30 random split (seed 42) is created and saved there.

# Lambda for the BUDYKO scenario (not calibrated here; written for the simulation)
#     Training basins  own calibrated lambda (HI_lambda_calibrated_SACSMA.json)
#     Test basins      mean lambda of training basins with the same CAMELS dominant
#                      land cover (dom_land_cover); median of all training basins
#                      if the class is absent. No test-basin data are used.

# Objective
#     mean KGE-2012 over training basins (calibration period) minus a penalty
#     equal to the fraction of training basins with non-finite KGE; parameter
#     sets valid in fewer than 80 % of training basins are rejected.

# Run
#     python -u scripts/calibration_global.py
# Outputs (SCE_global_params/)
#     global_calibrated_params.json
#     global_lambda.json                   {basin: lambda for BUDYKO, train + test}
#     global_calibration_summary.json
#     train_basin_metrics.csv, test_basin_metrics.csv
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

# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# from calibration import (BOUNDS, CAL_SCENARIO, KSTOP, NGS, PARAMS, PCENTO,  # noqa: E402
#                          PEPS, SEED, basin_metrics, init_worker, load_inputs)

# # --------------------------------------------------------------------------------------
# # Configuration
# # --------------------------------------------------------------------------------------
# OUT_DIR = os.path.join(PROJECT_ROOT, "SCE_global_params")
# SPLIT_FILE = os.path.join(OUT_DIR, "basin_split.json")
# ATTR_URL = ("https://www.hydroshare.org/resource/658c359b8c83494aac0f58145b1b04e6/"
#             "data/contents/camels_attributes_v2.0.feather?download=1")

# REPS_GLOBAL = 3000
# MIN_VALID_BASIN_FRACTION = 0.8
# INVALID_BASIN_PENALTY = 1.0
# TRAIN_FRACTION, SPLIT_SEED = 0.7, 42


# # --------------------------------------------------------------------------------------
# # Split and lambda transfer
# # --------------------------------------------------------------------------------------
# def resolve_basin_split(all_basins: list[str]) -> tuple[list[str], list[str]]:
#     if os.path.exists(SPLIT_FILE):
#         with open(SPLIT_FILE) as f:
#             s = json.load(f)
#         train = sorted(b.zfill(8) for b in s["train_basins"] if b.zfill(8) in all_basins)
#         test = sorted(b.zfill(8) for b in s["test_basins"] if b.zfill(8) in all_basins)
#         print(f"Split: existing {SPLIT_FILE}", flush=True)
#     else:
#         rng = np.random.default_rng(SPLIT_SEED)
#         shuffled = np.array(sorted(all_basins), dtype=object)
#         rng.shuffle(shuffled)
#         n_train = int(round(TRAIN_FRACTION * len(shuffled)))
#         train, test = sorted(shuffled[:n_train].tolist()), sorted(shuffled[n_train:].tolist())
#         with open(SPLIT_FILE, "w") as f:
#             json.dump({"train_basins": train, "test_basins": test,
#                        "n_train": len(train), "n_test": len(test)}, f, indent=2)
#         print(f"Split: new 70/30 (seed {SPLIT_SEED}) saved to {SPLIT_FILE}", flush=True)
#     if set(train) & set(test):
#         raise ValueError("Train/test split overlaps.")
#     return train, test


# def transfer_lambda(train: list[str], test: list[str], lam: dict) -> dict:
#     """Test-basin lambda from training basins of the same dominant land cover."""
#     import geopandas as gpd
#     import requests

#     r = requests.get(ATTR_URL, timeout=120)
#     r.raise_for_status()
#     a = gpd.read_feather(io.BytesIO(r.content))
#     if "gauge_id" not in a.columns:
#         a = a.reset_index()
#     a["gauge_id"] = a["gauge_id"].astype(str).str.zfill(8)
#     lc = a.set_index("gauge_id")["dom_land_cover"].astype(str).str.strip()

#     tr = pd.Series({b: lam[b] for b in train})
#     by_class = tr.groupby(lc.reindex(tr.index)).mean()
#     fallback = float(tr.median())
#     out = {b: float(by_class.get(lc.get(b), fallback)) for b in test}
#     print(f"Lambda transfer: {len(by_class)} land-cover classes | fallback median {fallback:.3f} | "
#           f"test basins using fallback {sum(lc.get(b) not in by_class.index for b in test)}", flush=True)
#     return out


# # --------------------------------------------------------------------------------------
# # SpotPY global model class
# # --------------------------------------------------------------------------------------
# def _kge_task(args):
#     b, x, lam, scenario = args
#     return basin_metrics(b, x, lam, scenario)


# class GlobalTwoStoreModelSCE:
#     def __init__(self, train, lam, scenario, pool):
#         self.train, self.lam, self.scenario, self.pool = train, lam, scenario, pool
#         self.names = PARAMS[scenario]

#     def parameters(self):
#         return spotpy.parameter.generate(
#             [spotpy.parameter.Uniform(n, *BOUNDS[n]) for n in self.names])

#     def simulation(self, x):
#         x = dict(zip(self.names, map(float, x)))
#         out = self.pool.map(_kge_task, [(b, x, self.lam[b], self.scenario) for b in self.train],
#                             chunksize=8)
#         return [k if np.isfinite(k) else np.nan for k, _ in out]

#     def evaluation(self):
#         return [1.0] * len(self.train)

#     def objectivefunction(self, simulation, evaluation, params=None):
#         k = np.asarray(simulation, dtype=float)
#         valid = np.isfinite(k)
#         frac = valid.mean()
#         if frac < MIN_VALID_BASIN_FRACTION:
#             return 9999.0
#         return -(float(k[valid].mean()) - INVALID_BASIN_PENALTY * (1.0 - frac))


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--workers", type=int,
#                     default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, os.cpu_count() - 1))))
#     a = ap.parse_args()
#     os.makedirs(OUT_DIR, exist_ok=True)
#     print(f"Global PHM calibration | workers {a.workers}", flush=True)

#     d = load_inputs()
#     init_worker(d)
#     train, test = resolve_basin_split(d["basins"])
#     print(f"Training basins {len(train)} | test basins {len(test)}", flush=True)

#     sc = CAL_SCENARIO
#     no_lam = {b: np.nan for b in train + test}
#     with get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(d,)) as pool:
#         sampler = spotpy.algorithms.sceua(GlobalTwoStoreModelSCE(train, no_lam, sc, pool),
#                                           dbname="sce_global", dbformat="ram",
#                                           save_sim=False, random_state=SEED)
#         t = time.time()
#         with contextlib.redirect_stdout(io.StringIO()):
#             sampler.sample(REPS_GLOBAL, ngs=NGS, kstop=KSTOP, pcento=PCENTO, peps=PEPS)
#             res = sampler.getdata()
#             i, _ = spotpy.analyser.get_minlikeindex(res)
#         x = {n: float(res["par" + n][i]) for n in PARAMS[sc]}
#         print(f"SCE-UA: {len(res)} evaluations in {time.time() - t:.0f} s", flush=True)
#         print("Global parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

#         tables = {}
#         for group, basins in (("train", train), ("test", test)):
#             ks = pool.map(_kge_task, [(b, x, np.nan, sc) for b in basins], chunksize=8)
#             tables[group] = pd.DataFrame(
#                 [{"basin": b, "KGE_cal": kc, "KGE_val": kv} for b, (kc, kv) in zip(basins, ks)]
#             ).set_index("basin")

#     # lambda for the BUDYKO scenario: training basins own value, test basins transferred
#     train_lam = [b for b in train if b in d["lam"]]
#     lam = {**{b: d["lam"][b] for b in train_lam}, **transfer_lambda(train_lam, test, d["lam"])}

#     summary = {"n_train": len(train), "n_test": len(test), "n_evals": int(len(res)), "params": x}
#     for g, df in tables.items():
#         print(f"\n[{g}] n = {len(df)}")
#         print(df[["KGE_cal", "KGE_val"]].describe().round(3).to_string())
#         print(f"KGE >= 0.5: cal {(df['KGE_cal'] >= 0.5).mean():.3f} | val {(df['KGE_val'] >= 0.5).mean():.3f}")
#         for c in ("KGE_cal", "KGE_val"):
#             summary[f"median_{g}_{c}"] = float(df[c].median())

#     with open(os.path.join(OUT_DIR, "global_calibrated_params.json"), "w") as f:
#         json.dump(x, f, indent=2)
#     with open(os.path.join(OUT_DIR, "global_lambda.json"), "w") as f:
#         json.dump({b: float(v) for b, v in lam.items()}, f, indent=2)
#     with open(os.path.join(OUT_DIR, "global_calibration_summary.json"), "w") as f:
#         json.dump(summary, f, indent=2)
#     for g, df in tables.items():
#         df.round(4).to_csv(os.path.join(OUT_DIR, f"{g}_basin_metrics.csv"))
#     print(f"\nSaved results to {OUT_DIR}")


# if __name__ == "__main__":
#     main()










# # calibration.py
# import os
# import sys
# import json
# import warnings
# from typing import Dict, Any, Tuple, List

# import numpy as np
# import pandas as pd
# import spotpy
# import yaml
# from tqdm import tqdm
# import contextlib
# import io


# # Ensure project root path
# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from src.model import ModelParams, two_store_model_step
# from src.metrics import calculate_nse

# warnings.filterwarnings(
#     "ignore",
#     category=RuntimeWarning,
#     message="invalid value encountered in true_divide"
# )


# # --------------------------------------------------------------------------------------
# # Utilities
# # --------------------------------------------------------------------------------------
# def clean_dict_for_json(data: Dict[str, Any]) -> Dict[str, Any]:
#     cleaned = {}
#     for k, v in data.items():
#         if isinstance(v, dict):
#             cleaned[k] = clean_dict_for_json(v)
#         elif isinstance(v, list):
#             cleaned[k] = [
#                 float(x) if isinstance(x, (np.float32, np.float64)) else
#                 int(x) if isinstance(x, (np.int32, np.int64)) else x
#                 for x in v
#             ]
#         elif isinstance(v, (np.float32, np.float64)):
#             cleaned[k] = float(v)
#         elif isinstance(v, (np.int32, np.int64)):
#             cleaned[k] = int(v)
#         else:
#             cleaned[k] = v
#     return cleaned


# def load_feather_df(fname: str, ddir: str) -> pd.DataFrame:
#     path = os.path.join(ddir, fname)
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Missing file: {path}")

#     df = pd.read_feather(path).dropna(axis=1, how="all")

#     if "time" in df.columns:
#         df["time"] = pd.to_datetime(df["time"])
#         df.set_index("time", inplace=True)

#     return df


# def kge_2012(evaluation, simulation, eps=1e-12):
#     evaluation = np.asarray(evaluation, dtype=np.float64)
#     simulation = np.asarray(simulation, dtype=np.float64)

#     obs_mean = np.mean(evaluation)
#     sim_mean = np.mean(simulation)

#     obs_std = np.std(evaluation)
#     sim_std = np.std(simulation)

#     r_num = np.sum((simulation - sim_mean) * (evaluation - obs_mean))
#     r_den = np.sqrt(
#         np.sum((simulation - sim_mean) ** 2) *
#         np.sum((evaluation - obs_mean) ** 2)
#     )
#     r = r_num / (r_den + eps)

#     beta = (sim_mean + eps) / (obs_mean + eps)
#     gamma = (sim_std / (sim_mean + eps)) / ((obs_std / (obs_mean + eps)) + eps)

#     return 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)


# def align_common_data(data_dir: str):
#     rainf = load_feather_df("Rainf.feather", data_dir)
#     pet = load_feather_df("PotEvap.feather", data_dir)
#     q_usgs = load_feather_df("Q_USGS.feather", data_dir)

#     common_cols = sorted(set(rainf.columns) & set(pet.columns) & set(q_usgs.columns))
#     if not common_cols:
#         raise ValueError("No common basins across Rainf, PotEvap, and Q_USGS.")

#     common_idx = rainf.index.intersection(pet.index).intersection(q_usgs.index)

#     rainf = rainf.loc[common_idx, common_cols]
#     pet = pet.loc[common_idx, common_cols]
#     q_usgs = q_usgs.loc[common_idx, common_cols]

#     return rainf, pet, q_usgs


# def resolve_basin_split(all_basins: List[str], cfg: dict) -> Tuple[List[str], List[str]]:
#     split_cfg = cfg.get("basins", {}).get("split", {})

#     train_basins = split_cfg.get("train_basins", None)
#     test_basins = split_cfg.get("test_basins", None)

#     if train_basins is not None and test_basins is not None:
#         train_basins = sorted([b for b in train_basins if b in all_basins])
#         test_basins = sorted([b for b in test_basins if b in all_basins])

#         overlap = set(train_basins) & set(test_basins)
#         if overlap:
#             raise ValueError(f"Train/test split overlaps: {sorted(overlap)}")

#         if len(train_basins) == 0:
#             raise ValueError("No valid training basins remain after filtering.")
#         return train_basins, test_basins

#     seed = int(split_cfg.get("seed", 42))
#     train_fraction = float(split_cfg.get("train_fraction", 0.7))

#     if not (0.0 < train_fraction < 1.0):
#         raise ValueError("train_fraction must be between 0 and 1.")

#     rng = np.random.default_rng(seed)
#     shuffled = np.array(sorted(all_basins), dtype=object)
#     rng.shuffle(shuffled)

#     n_train = max(1, int(round(train_fraction * len(shuffled))))
#     train_basins = sorted(shuffled[:n_train].tolist())
#     test_basins = sorted(shuffled[n_train:].tolist())

#     return train_basins, test_basins


# def get_bounds_from_config(cfg: dict) -> dict:
#     default_bounds = {
#         "Kperc": (0.01, 1.0),
#         "Kb": (0.01, 1.0),
#         "Ke": (0.01, 1.0),
#         "Cqq": (0.01, 1.0),
#         "Smax": (0.02, 500.0),
#         "fS0": (0.01, 0.99),
#         "fG0": (0.00, 0.99),
#         "Gmax_factor": (1.0, 100.0),
#     }

#     user_bounds = cfg.get("global_calibration", {}).get("bounds", {})
#     for k, v in user_bounds.items():
#         if isinstance(v, (list, tuple)) and len(v) == 2:
#             default_bounds[k] = (float(v[0]), float(v[1]))

#     return default_bounds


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
#     min_valid_months: int = 12,
# ) -> tuple:
#     """
#     Run monthly forward simulation.
#     Returns simulated + observed series with spin-up removed and valid-mask applied.
#     """
#     nmonths = len(P_data)
#     S_curr, G_curr = initial_state
#     Q_sim = np.zeros(nmonths, dtype=float)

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

#     mask = np.isfinite(Q_obs_clean)

#     if mask.sum() < min_valid_months:
#         return np.zeros(1, dtype=float), np.zeros(1, dtype=float)

#     return Q_sim_clean[mask], Q_obs_clean[mask]


# # --------------------------------------------------------------------------------------
# # Global calibration model
# # --------------------------------------------------------------------------------------
# class GlobalTwoStoreModelSCE:
#     """
#     One shared parameter set calibrated over all TRAIN basins.

#     Objective:
#         maximize mean KGE across training basins
#         while penalizing parameter sets that fail on many basins.
#     """

#     INVALID_SCORE = -999.0

#     def __init__(
#         self,
#         basin_data: Dict[str, Dict[str, np.ndarray]],
#         bounds: dict,
#         min_valid_months: int = 12,
#         min_valid_basin_fraction: float = 0.8,
#         invalid_basin_penalty: float = 1.0,
#     ):
#         self.basin_data = basin_data
#         self.train_basins = sorted(list(basin_data.keys()))
#         self.bounds = bounds
#         self.min_valid_months = int(min_valid_months)
#         self.min_valid_basin_fraction = float(min_valid_basin_fraction)
#         self.invalid_basin_penalty = float(invalid_basin_penalty)

#     def parameters(self):
#         b = self.bounds
#         return spotpy.parameter.generate([
#             spotpy.parameter.Uniform(*b["Kperc"], name="Kperc"),
#             spotpy.parameter.Uniform(*b["Kb"], name="Kb"),
#             spotpy.parameter.Uniform(*b["Ke"], name="Ke"),
#             spotpy.parameter.Uniform(*b["Cqq"], name="Cqq"),
#             spotpy.parameter.Uniform(*b["Smax"], name="Smax"),
#             spotpy.parameter.Uniform(*b["fS0"], name="fS0"),
#             spotpy.parameter.Uniform(*b["fG0"], name="fG0"),
#             spotpy.parameter.Uniform(*b["Gmax_factor"], name="Gmax_factor"),
#         ])

#     @staticmethod
#     def _mk_params(d: Dict[str, float]) -> ModelParams:
#         return ModelParams(
#             Smax=float(d["Smax"]),
#             Kperc=float(d["Kperc"]),
#             Kb=float(d["Kb"]),
#             Ke=float(d["Ke"]),
#             Cqq=float(d["Cqq"]),
#         )

#     def _evaluate_parameter_set(self, params: Dict[str, float]):
#         mp = self._mk_params(params)

#         S0 = float(params["fS0"]) * float(params["Smax"])
#         G0 = float(params["fG0"]) * float(params["Smax"])

#         basin_kges = np.full(len(self.train_basins), self.INVALID_SCORE, dtype=float)
#         basin_nses = np.full(len(self.train_basins), np.nan, dtype=float)
#         basin_nvalid = np.zeros(len(self.train_basins), dtype=int)

#         for i, basin in enumerate(self.train_basins):
#             P = self.basin_data[basin]["P"]
#             PET = self.basin_data[basin]["PET"]
#             Q = self.basin_data[basin]["Q"]

#             qsim, qobs = run_forward_model(
#                 P_data=P,
#                 PET_data=PET,
#                 Q_obs=Q,
#                 initial_state=(S0, G0),
#                 params=mp,
#                 gmax_factor=float(params["Gmax_factor"]),
#                 min_valid_months=self.min_valid_months,
#             )

#             if len(qsim) < self.min_valid_months or len(qobs) != len(qsim):
#                 continue
#             if not (np.all(np.isfinite(qsim)) and np.all(np.isfinite(qobs))):
#                 continue

#             eps = 1e-6
#             qobs_c = np.clip(qobs, eps, None)
#             qsim_c = np.clip(qsim, eps, None)

#             kge = kge_2012(qobs_c, qsim_c)
#             nse = calculate_nse(qobs_c, qsim_c)
#   # The main core idea of this step is to assign           
#             if np.isfinite(kge):
#                 basin_kges[i] = float(kge)
#                 basin_nses[i] = float(nse) if np.isfinite(nse) else np.nan
#                 basin_nvalid[i] = len(qsim_c)

#         return basin_kges, basin_nses, basin_nvalid

#     def simulation(self, params: Dict[str, float]):
#         basin_kges, _, _ = self._evaluate_parameter_set(params)
#         return basin_kges.tolist()

#     def evaluation(self):
#         return [1.0] * len(self.train_basins)

#     def objectivefunction(self, evaluation, simulation):
#         sim = np.asarray(simulation, dtype=float)

#         valid_mask = sim > self.INVALID_SCORE / 10.0
#         n_valid = int(valid_mask.sum())
#         n_total = len(sim)

#         if n_total == 0:
#             return 9999.0

#         valid_fraction = n_valid / n_total
#         if valid_fraction < self.min_valid_basin_fraction:
#             return 9999.0

#         sim_valid = sim[valid_mask]
#         mean_kge = float(np.mean(sim_valid))

#         if not np.isfinite(mean_kge):
#             return 9999.0

#         missing_fraction = 1.0 - valid_fraction
#         penalized_score = mean_kge - self.invalid_basin_penalty * missing_fraction

#         return -penalized_score


# # --------------------------------------------------------------------------------------
# # Reporting helpers
# # --------------------------------------------------------------------------------------
# def evaluate_global_params_on_basins(
#     params: Dict[str, float],
#     basin_data: Dict[str, Dict[str, np.ndarray]],
#     min_valid_months: int = 12,
# ) -> pd.DataFrame:
#     mp = ModelParams(
#         Smax=float(params["Smax"]),
#         Kperc=float(params["Kperc"]),
#         Kb=float(params["Kb"]),
#         Ke=float(params["Ke"]),
#         Cqq=float(params["Cqq"]),
#     )

#     S0 = float(params["fS0"]) * float(params["Smax"])
#     G0 = float(params["fG0"]) * float(params["Smax"])
#     gmax_factor = float(params["Gmax_factor"])

#     rows = []

#     for basin, d in basin_data.items():
#         qsim, qobs = run_forward_model(
#             P_data=d["P"],
#             PET_data=d["PET"],
#             Q_obs=d["Q"],
#             initial_state=(S0, G0),
#             params=mp,
#             gmax_factor=gmax_factor,
#             min_valid_months=min_valid_months,
#         )

#         if len(qsim) < min_valid_months or len(qsim) != len(qobs):
#             rows.append({
#                 "basin": basin,
#                 "KGE": np.nan,
#                 "NSE": np.nan,
#                 "n_valid": 0,
#             })
#             continue

#         eps = 1e-6
#         qobs_c = np.clip(qobs, eps, None)
#         qsim_c = np.clip(qsim, eps, None)

#         kge = kge_2012(qobs_c, qsim_c)
#         nse = calculate_nse(qobs_c, qsim_c)

#         rows.append({
#             "basin": basin,
#             "KGE": float(kge) if np.isfinite(kge) else np.nan,
#             "NSE": float(nse) if np.isfinite(nse) else np.nan,
#             "n_valid": int(len(qsim_c)),
#         })

#     return pd.DataFrame(rows).sort_values("KGE", ascending=False)


# # --------------------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------------------
# if __name__ == "__main__":
#     cfg_path = os.path.join(PROJECT_ROOT, "config.yaml")
#     with open(cfg_path, "r") as f:
#         cfg = yaml.safe_load(f)

#     data_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["data_dir"])
#     # output_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["global_calibration_dir"])
#     output_dir = os.path.join(PROJECT_ROOT, cfg["paths"].get("global_calibration_dir", "SCE_global_params"))
    
#     os.makedirs(output_dir, exist_ok=True)

#     gcfg = cfg.get("global_calibration", {})
#     reps_fast = int(gcfg.get("reps_fast", 1000))             # chnage the repetitions for the fast stage to 10 for testing, can be set back to 100 or more for final runs
#     reps_slow = int(gcfg.get("reps_slow", 1000))
#     min_valid_months = int(gcfg.get("min_valid_months", 12))
#     min_valid_basin_fraction = float(gcfg.get("min_valid_basin_fraction", 0.8))
#     invalid_basin_penalty = float(gcfg.get("invalid_basin_penalty", 1.0))
#     refine_threshold = float(gcfg.get("refine_threshold", -0.60))

#     bounds = get_bounds_from_config(cfg)

#     print("Loading aligned data...")
#     rainf_df, pet_df, q_df = align_common_data(data_dir)

#     all_basins = sorted(list(rainf_df.columns))
#     train_basins, test_basins = resolve_basin_split(all_basins, cfg)

#     print(f"Total basins : {len(all_basins)}")
#     print(f"Train basins : {len(train_basins)}")
#     print(f"Test basins  : {len(test_basins)}")

#     basin_data_train = {
#         b: {
#             "P": rainf_df[b].values.astype(float),
#             "PET": pet_df[b].values.astype(float),
#             "Q": q_df[b].values.astype(float),
#         }
#         for b in train_basins
#     }

#     model = GlobalTwoStoreModelSCE(
#         basin_data=basin_data_train,
#         bounds=bounds,
#         min_valid_months=min_valid_months,
#         min_valid_basin_fraction=min_valid_basin_fraction,
#         invalid_basin_penalty=invalid_basin_penalty,
#     )

#     db_path = os.path.join(output_dir, "global_sceua")


#     def _run_sce(reps: int):
#         sampler = spotpy.algorithms.sceua(
#             model,
#             dbname=db_path,
#             dbformat="csv",
#             save_sim=False,
#         )

#         # Suppress SpotPY prints (no chunking!)
#         f = io.StringIO()
#         with contextlib.redirect_stdout(f):
#             sampler.sample(
#                 repetitions=reps,
#                 ngs=70,
#                 kstop=30,
#                 peps=1e-4,
#                 pcento=1e-4,
#             )

#         # Clean progress indicator (after completion)
#         with tqdm(total=reps, desc="SCE-UA Calibration", ncols=100) as pbar:
#             pbar.update(reps)

#         # Retrieve results
#         res = sampler.getdata()
#         if res is None or len(res) == 0:
#             raise RuntimeError("No results returned from SCE-UA.")

#         idx, _ = spotpy.analyser.get_minlikeindex(res)

#         return res, idx

#     print("Running global calibration...")
#     res, idx = _run_sce(reps_fast)
#     # like = float(res["like1"][idx][0])
#     like = float(res["like1"][idx])

#     if like > refine_threshold:
#         print("Refining with second SCE-UA stage...")
#         res, idx = _run_sce(reps_slow)

#     best = {
#         k: float(res[k][idx])
#         for k in res.dtype.names
#         if k.startswith(("par", "like"))
#     }

#     global_params = {
#         "Kperc": best["parKperc"],
#         "Kb": best["parKb"],
#         "Ke": best["parKe"],
#         "Cqq": best["parCqq"],
#         "Smax": best["parSmax"],
#         "fS0": best["parfS0"],
#         "fG0": best["parfG0"],
#         "Gmax_factor": best["parGmax_factor"],
#     }
#     global_params["S_init"] = global_params["fS0"] * global_params["Smax"]
#     global_params["G_init"] = global_params["fG0"] * global_params["Smax"]

#     train_eval = evaluate_global_params_on_basins(
#         params=global_params,
#         basin_data=basin_data_train,
#         min_valid_months=min_valid_months,
#     )

#     basin_data_test = {
#         b: {
#             "P": rainf_df[b].values.astype(float),
#             "PET": pet_df[b].values.astype(float),
#             "Q": q_df[b].values.astype(float),
#         }
#         for b in test_basins
#     }

#     if len(test_basins) > 0:
#         test_eval = evaluate_global_params_on_basins(
#             params=global_params,
#             basin_data=basin_data_test,
#             min_valid_months=min_valid_months,
#         )
#     else:
#         test_eval = pd.DataFrame(columns=["basin", "KGE", "NSE", "n_valid"])

#     split_info = {
#         "train_basins": train_basins,
#         "test_basins": test_basins,
#         "n_train": len(train_basins),
#         "n_test": len(test_basins),
#     }

#     summary = {
#         "mean_train_kge": float(train_eval["KGE"].mean()) if len(train_eval) else np.nan,
#         "median_train_kge": float(train_eval["KGE"].median()) if len(train_eval) else np.nan,
#         "mean_test_kge": float(test_eval["KGE"].mean()) if len(test_eval) else np.nan,
#         "median_test_kge": float(test_eval["KGE"].median()) if len(test_eval) else np.nan,
#         "n_train": len(train_basins),
#         "n_test": len(test_basins),
#         "reps_fast": reps_fast,
#         "reps_slow": reps_slow,
#         "min_valid_months": min_valid_months,
#         "min_valid_basin_fraction": min_valid_basin_fraction,
#         "invalid_basin_penalty": invalid_basin_penalty,
#     }

#     with open(os.path.join(output_dir, "global_calibrated_params.json"), "w") as f:
#         json.dump(clean_dict_for_json(global_params), f, indent=2)

#     with open(os.path.join(output_dir, "basin_split.json"), "w") as f:
#         json.dump(clean_dict_for_json(split_info), f, indent=2)

#     with open(os.path.join(output_dir, "global_calibration_summary.json"), "w") as f:
#         json.dump(clean_dict_for_json(summary), f, indent=2)

#     train_eval.to_csv(os.path.join(output_dir, "train_basin_metrics.csv"), index=False)
#     test_eval.to_csv(os.path.join(output_dir, "test_basin_metrics.csv"), index=False)

#     csv_path = db_path + ".csv"
#     if os.path.exists(csv_path):
#         try:
#             os.remove(csv_path)
#         except Exception:
#             pass

#     print("\n" + "=" * 80)
#     print("GLOBAL CALIBRATION COMPLETED")
#     print("=" * 80)
#     print(json.dumps(clean_dict_for_json(summary), indent=2))
#     print(f"\nSaved global params to: {os.path.join(output_dir, 'global_calibrated_params.json')}")