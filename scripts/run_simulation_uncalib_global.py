"""
run_simulation_uncalib_global.py — global-parameter simulation engine
(param_mode UNCALIBRATED, "Simulation_with_GLOBAL_CAL_PARAMS"), called by run_budyko_da_model.py.

One common PHM parameter set from channel 1 (scripts/calibration_global.py: PHM with SAC-SMA
ET given, training basins only; Ke from the same runs), used unchanged by all scenarios
(BASE, BUDYKO, BUDYKO_DA) in the basins selected by prediction.target_group
(test | train | all) of paths.basin_split_file.

lambda (BUDYKO and the DA observation run), from scripts/calibrate_hi_lambda.py:
    training basins  their own lambda
    test basins      median lambda of the training basins, per season for seasonal lambda
                     (no data of a test basin is used)

DA tuning uses the training basins only. Scenarios and outputs as in run_simulation.py.
KGE of test basins is labelled by period (KGE_2001_2009, KGE_2010_2014), since they are
never calibrated.

Outputs (<result_dir>/<SCENARIO folder>/<TEST|TRAIN|ALL>/)
    results_<SCENARIO>_<basin>.feather
    metrics_<SCENARIO>_<group>.csv
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
for p in (PROJECT_ROOT, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibration as cal  # noqa: E402
from run_simulation import (_safe_da, apply_tuned_da, da_settings, label_by_period,  # noqa: E402
                            load_json, resolve_path, run_da_tuning, run_tasks,
                            scenario_folder_name, scenarios_from_cfg, summarize)


def load_split(cfg: dict) -> tuple[list[str], list[str]]:
    s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
    train = sorted(b.zfill(8) for b in s["train_basins"])
    test = sorted(b.zfill(8) for b in s["test_basins"])
    if set(train) & set(test):
        raise ValueError("Saved basin split has overlapping basins.")
    return train, test


def run_simulations_from_config(cfg: dict) -> None:
    paths = cfg["paths"]
    base_result_dir = resolve_path(paths["result_dir"])
    d = cal.load_inputs()

    train, test = load_split(cfg)
    group = str(cfg.get("prediction", {}).get("target_group", "test")).lower()
    basins = {"train": train, "test": test, "all": sorted(set(train) | set(test))}.get(group, test)
    basins = [b for b in basins if b in d["col"]]
    split_of = {**{b: "train" for b in train}, **{b: "test" for b in test}}
    print(f"Global simulation | target group {group} | {len(basins)} basins", flush=True)

    # one common parameter set from channel 1 (training basins only), used by all scenarios
    p = load_json(resolve_path(paths["global_calibrated_params"]))
    x = {k: float(p[k]) for k in cal.PARAMS["BASE"]}
    xb = {k: x[k] for k in cal.PARAMS["BUDYKO"]}
    print("PHM parameters: channel 1 (SAC-SMA ET given), one common set for all scenarios: "
          + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

    # lambda: training basins their own, test basins the training median
    lam_all = cal.load_lambda(resolve_path(paths["lambda_file"]))
    lam_train = {b: lam_all[b] for b in train if b in lam_all and cal.lam_ok(lam_all[b])}
    lam_med = cal.lam_median(list(lam_train.values()))     # seasonal lambda: median per season
    lam_b = {**{b: lam_med for b in test}, **lam_train}
    print(f"lambda: {len(lam_train)} training basins (own) | test basins: training median "
          f"{cal.lam_label(lam_med) if np.ndim(lam_med) else f'{lam_med:.4f}'}"
          + (" (DJF/MAM/JJA/SON)" if np.ndim(lam_med) else ""), flush=True)

    if cfg.get("da", {}).get("tune", False):
        inputs = [(b, x, xb, lam_train[b]) for b in train if b in d["col"] and b in lam_train]
        run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
        return
    apply_tuned_da(cfg, base_result_dir)

    for sc in scenarios_from_cfg(cfg):
        print(f"\nScenario {sc}", flush=True)
        da = da_settings(cfg) if sc == "BUDYKO_DA" else None
        if sc == "BUDYKO_DA" and da is None:
            continue
        result_dir = os.path.join(base_result_dir, scenario_folder_name(sc), group.upper())
        os.makedirs(result_dir, exist_ok=True)

        tasks = []
        for b in basins:
            extra = {"split": split_of.get(b, "")}
            if sc == "BASE":
                tasks.append((b, sc, x, np.nan, result_dir, extra))
            elif b in lam_b:
                if da is not None:
                    tasks.append((b, x, xb, lam_b[b], result_dir, extra, da))
                else:
                    tasks.append((b, sc, xb, lam_b[b], result_dir, extra))

        rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
        df = pd.DataFrame(rows).sort_values("gauge_id")
        if group != "train":                      # test basins were never calibrated
            df = label_by_period(df)
        df.to_csv(os.path.join(result_dir, f"metrics_{sc}_{group}.csv"), index=False)
        summarize(df, f"{sc} ({group})")
        print(f"  results in {result_dir}", flush=True)





# """
# run_simulation_uncalib_global.py — global-parameter simulation engine
# (param_mode UNCALIBRATED, "Simulation_with_GLOBAL_CAL_PARAMS"), called by run_budyko_da_model.py.

# One common PHM parameter set from channel 1 (scripts/calibration_global.py: PHM with SAC-SMA
# ET given, training basins only; Ke from the same runs), used unchanged by all scenarios
# (BASE, BUDYKO, BUDYKO_DA) in the basins selected by prediction.target_group
# (test | train | all) of paths.basin_split_file.

# lambda (BUDYKO and the DA observation run), from scripts/calibrate_hi_lambda.py:
#     training basins  their own lambda
#     test basins      median lambda of the training basins (no data of a test basin is used)

# DA tuning uses the training basins only. Scenarios and outputs as in run_simulation.py.
# KGE of test basins is labelled by period (KGE_2001_2009, KGE_2010_2014), since they are
# never calibrated.

# Outputs (<result_dir>/<SCENARIO folder>/<TEST|TRAIN|ALL>/)
#     results_<SCENARIO>_<basin>.feather
#     metrics_<SCENARIO>_<group>.csv
# """

# from __future__ import annotations

# import os
# import sys

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402
# from run_simulation import (_safe_da, apply_tuned_da, da_settings, label_by_period,  # noqa: E402
#                             load_json, resolve_path, run_da_tuning, run_tasks,
#                             scenario_folder_name, scenarios_from_cfg, summarize)


# def load_split(cfg: dict) -> tuple[list[str], list[str]]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     train = sorted(b.zfill(8) for b in s["train_basins"])
#     test = sorted(b.zfill(8) for b in s["test_basins"])
#     if set(train) & set(test):
#         raise ValueError("Saved basin split has overlapping basins.")
#     return train, test


# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()

#     train, test = load_split(cfg)
#     group = str(cfg.get("prediction", {}).get("target_group", "test")).lower()
#     basins = {"train": train, "test": test, "all": sorted(set(train) | set(test))}.get(group, test)
#     basins = [b for b in basins if b in d["col"]]
#     split_of = {**{b: "train" for b in train}, **{b: "test" for b in test}}
#     print(f"Global simulation | target group {group} | {len(basins)} basins", flush=True)

#     # one common parameter set from channel 1 (training basins only), used by all scenarios
#     p = load_json(resolve_path(paths["global_calibrated_params"]))
#     x = {k: float(p[k]) for k in cal.PARAMS["BASE"]}
#     xb = {k: x[k] for k in cal.PARAMS["BUDYKO"]}
#     print("PHM parameters: channel 1 (SAC-SMA ET given), one common set for all scenarios: "
#           + ", ".join(f"{k}={v:.4f}" for k, v in x.items()), flush=True)

#     # lambda: training basins their own, test basins the training median
#     lam_all = cal.load_lambda(resolve_path(paths["lambda_file"]))
#     lam_train = {b: lam_all[b] for b in train if b in lam_all and np.isfinite(lam_all[b])}
#     lam_med = float(np.median(list(lam_train.values())))
#     lam_b = {**{b: lam_med for b in test}, **lam_train}
#     print(f"lambda: {len(lam_train)} training basins (own) | test basins: training median {lam_med:.4f}",
#           flush=True)

#     if cfg.get("da", {}).get("tune", False):
#         inputs = [(b, x, xb, lam_train[b]) for b in train if b in d["col"] and b in lam_train]
#         run_da_tuning(cfg, d, inputs, os.path.join(base_result_dir, "DA_TUNING"))
#         return
#     apply_tuned_da(cfg, base_result_dir)

#     for sc in scenarios_from_cfg(cfg):
#         print(f"\nScenario {sc}", flush=True)
#         da = da_settings(cfg) if sc == "BUDYKO_DA" else None
#         if sc == "BUDYKO_DA" and da is None:
#             continue
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc), group.upper())
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             extra = {"split": split_of.get(b, "")}
#             if sc == "BASE":
#                 tasks.append((b, sc, x, np.nan, result_dir, extra))
#             elif b in lam_b:
#                 if da is not None:
#                     tasks.append((b, x, xb, lam_b[b], result_dir, extra, da))
#                 else:
#                     tasks.append((b, sc, xb, lam_b[b], result_dir, extra))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         if group != "train":                      # test basins were never calibrated
#             df = label_by_period(df)
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}_{group}.csv"), index=False)
#         summarize(df, f"{sc} ({group})")
#         print(f"  results in {result_dir}", flush=True)











# """
# run_simulation_uncalib_global.py — global-parameter simulation engine
# (param_mode UNCALIBRATED, "Simulation_with_GLOBAL_CAL_PARAMS"), called by run_budyko_da_model.py.

# One parameter set per ET formulation (BASE for the BASE scenario, BUDYKO for BUDYKO
# and BUDYKO_DA), calibrated on the training basins by scripts/calibration_global.py --et,
# applied unchanged to the basins selected by
# prediction.target_group (test | train | all) of paths.basin_split_file.

# Scenarios and outputs as in run_simulation.py. For BUDYKO and BUDYKO_DA, lambda comes from
# paths.global_lambda (every basin's own lambda from calibrate_hi_lambda.py,
# written by calibration_global.py).

# Outputs (<result_dir>/<SCENARIO folder>/<TEST|TRAIN|ALL>/)
#     results_<SCENARIO>_<basin>.feather
#     metrics_<SCENARIO>_<group>.csv
# """

# from __future__ import annotations

# import os
# import sys

# import numpy as np
# import pandas as pd

# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# SCRIPT_DIR = os.path.join(PROJECT_ROOT, "scripts")
# for p in (PROJECT_ROOT, SCRIPT_DIR):
#     if p not in sys.path:
#         sys.path.insert(0, p)

# import calibration as cal  # noqa: E402
# from run_simulation import (_safe_da, apply_tuned_da, da_settings, load_json, add_da_inputs, load_qb,  # noqa: E402
#                             resolve_path, run_da_tuning, run_tasks, scenario_folder_name,
#                             scenarios_from_cfg, summarize)


# def load_split(cfg: dict) -> tuple[list[str], list[str]]:
#     s = load_json(resolve_path(cfg["paths"].get("basin_split_file", "SCE_global_params/basin_split.json")))
#     train = sorted(b.zfill(8) for b in s["train_basins"])
#     test = sorted(b.zfill(8) for b in s["test_basins"])
#     if set(train) & set(test):
#         raise ValueError("Saved basin split has overlapping basins.")
#     return train, test


# def run_simulations_from_config(cfg: dict) -> None:
#     paths = cfg["paths"]
#     base_result_dir = resolve_path(paths["result_dir"])
#     d = cal.load_inputs()

#     train, test = load_split(cfg)
#     group = str(cfg.get("prediction", {}).get("target_group", "test")).lower()
#     basins = {"train": train, "test": test, "all": sorted(set(train) | set(test))}.get(group, test)
#     basins = [b for b in basins if b in d["col"]]
#     split_of = {**{b: "train" for b in train}, **{b: "test" for b in test}}
#     print(f"Global simulation | target group {group} | {len(basins)} basins", flush=True)

#     def global_params(model_sc: str) -> dict:
#         return load_json(resolve_path(paths["global_calibrated_params"], model_sc))

#     lam_all = {k.zfill(8): float(v) for k, v in load_json(resolve_path(paths["global_lambda"])).items()}

#     if cfg.get("da", {}).get("tune", False):
#         xb = {k: float(v) for k, v in global_params("BUDYKO").items() if k in cal.PARAMS["BUDYKO"]}
#         inputs = [(b, xb, lam_all[b]) for b in train if b in d["col"] and b in lam_all]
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

#         x = {k: float(v) for k, v in global_params(model_sc).items() if k in cal.PARAMS[model_sc]}
#         result_dir = os.path.join(base_result_dir, scenario_folder_name(sc), group.upper())
#         os.makedirs(result_dir, exist_ok=True)

#         tasks = []
#         for b in basins:
#             l = lam_all.get(b, np.nan) if model_sc == "BUDYKO" else np.nan
#             if model_sc == "BUDYKO" and not np.isfinite(l):
#                 continue
#             extra = {"split": split_of.get(b, "")}
#             tasks.append((b, x, l, result_dir, extra, da) if da is not None
#                          else (b, sc, x, l, result_dir, extra))

#         rows = run_tasks(tasks, d, cfg, sc, fn=_safe_da if da is not None else None)
#         df = pd.DataFrame(rows).sort_values("gauge_id")
#         df.to_csv(os.path.join(result_dir, f"metrics_{sc}_{group}.csv"), index=False)
#         summarize(df, f"{sc} ({group})")
#         print(f"  results in {result_dir}", flush=True)






