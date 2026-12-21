# run_budyko_da_model.py
"""
Unified entry point. Each step is switched on/off in config.yaml (pipeline block)
or on the command line (true/false overrides the config):

    python run_budyko_da_model.py                                   # as set in config.yaml
    python run_budyko_da_model.py --baseflow false --phm false --tune true --simulate true --param_mode Simulation_with_BASIN_CALIB_PARAMS
    python run_budyko_da_model.py --dry-run                         # print the plan only

Steps
    1  --baseflow  monthly SAC-SMA MOD_RUN (PHM calibration target) and baseflow
    1b --lambda    lambda of the Horton Index per basin (scripts/calibrate_hi_lambda.py:
                   SAC-SMA ET, PET and baseflow), held fixed afterwards
    2  --phm       PHM parameter calibration, channel 1 (basin-level calibration.py,
                   global calibration_global.py): the PHM runs with SAC-SMA ET given;
                   Smax, Kperc, Kb, Cqq against SAC-SMA MOD_RUN, Ke from the same run.
                   One set used unchanged by BASE, BUDYKO (lambda from 1b) and BUDYKO_DA
    3  --tune      DA tuning (NRR) -> <result_dir>/DA_TUNING/da_tuned.json
    4  --simulate  BASE / BUDYKO / BUDYKO_DA simulations (scenario from config.yaml)
A step set to false uses the existing files; the plan printed at start shows whether they exist.
"""
import os
import sys
import argparse
import copy
import subprocess
import yaml
import shutil
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_simulation import run_simulations_from_config as run_sim_calibrated
from scripts.run_simulation_uncalib_global import run_simulations_from_config as run_sim_uncalibrated

STEP_KEYS = {"baseflow": "extract_baseflow", "lambda": "calibrate_lambda", "phm": "calibrate_phm",
             "tune": "tune_da", "simulate": "simulate"}
ALL_MODES = ["Simulation_with_BASIN_CALIB_PARAMS", "Simulation_with_GLOBAL_CAL_PARAMS"]


# ============================================================
# UTILITIES
# ============================================================
def print_centered(text: str, width: int = None):
    if width is None:
        width = shutil.get_terminal_size((120, 20)).columns
    for line in text.split("\n"):
        print(line.center(width))


def banner():
    ascii_header = r"""
==========================================================================================================
Embedding Budyko-Constrained ET Assimilation into a Parsimonious Hydrologic Model for Streamflow Prediction

               Authors:   Habtamu Tamiru, Mesfin Mekonnen, Hamid Moradkhani, Parnian Ghaneei
Department of Civil, Construction, and Environmental Engineering, University of Alabama, Tuscaloosa, AL, USA
               Corresponding author: Habtamu Tamiru (hdagne1@crimson.ua.edu)

  SCENARIOS IMPLEMENTED:
     [1] BASE       : PET scaling with soil-moisture control, Ke x PET x S/Smax
     [2] BUDYKO     : Horton Index (Budyko-type) ET, Abeshu & Li (2021)
     [3] BUDYKO_DA  : BASE model with EnKF assimilation of the BUDYKO-run ET, Moradkhani et al. (2005)
==========================================================================================================
"""
    print_centered(ascii_header)


def load_config(config_path: str) -> dict:
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found:\n  {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"YAML file is empty/invalid:\n  {config_path}")
    cfg["_config_path"] = config_path
    return cfg


def normalize_scenario_key(s: str) -> str:
    s = str(s).strip().upper()
    mapping = {
        "ALL": "ALL",
        "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
        "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
        "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
        "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA",
    }
    if s not in mapping:
        raise ValueError(f"Unknown scenario: {s}")
    return mapping[s]


def validate_config(cfg: dict):
    for k in ("scenario", "paths"):
        if k not in cfg:
            raise KeyError(f"Missing required config key: {k}")
    for k in ("data_dir", "result_dir", "calibrated_params", "global_calibrated_params",
              "basin_split_file", "lambda_file"):
        if k not in cfg["paths"]:
            raise KeyError(f"Missing required config key: paths.{k}")


def normalize_param_mode(mode: str) -> str:
    """CALIBRATED = basin-level parameters; UNCALIBRATED = global parameters."""
    s = str(mode).strip().upper()
    mapping = {
        "CALIBRATED": "CALIBRATED", "UNCALIBRATED": "UNCALIBRATED",
        "SIMULATION_WITH_BASIN_CALIB_PARAMS": "CALIBRATED",
        "SIMULATION_WITH_GLOBAL_CAL_PARAMS": "UNCALIBRATED",
    }
    if s not in mapping:
        raise ValueError(f"Unknown param_mode: {mode}\nAllowed: {' | '.join(ALL_MODES)}")
    return mapping[s]


def mode_cfg(cfg: dict, mode: str) -> dict:
    """Copy of cfg for one parameter mode (params block, result_dir)."""
    c = copy.deepcopy(cfg)
    pmode = normalize_param_mode(mode)
    c["param_mode"] = pmode
    params_cfg = c.get("params")
    if isinstance(params_cfg, dict) and pmode in params_cfg:
        c["params"] = params_cfg[pmode]
    sub = "Simulation_with_BASIN_CALIB_PARAMS" if pmode == "CALIBRATED" else "Simulation_with_GLOBAL_CAL_PARAMS"
    c["paths"]["result_dir"] = os.path.join(cfg["paths"]["result_dir"], sub)
    return c


def workers_arg(cfg: dict) -> list[str]:
    w = int(cfg.get("parallel", {}).get("max_workers", -1))
    return ["--workers", str(w)] if w > 0 else []


def run_script(rel_path: str, *args: str) -> None:
    """Run one pipeline script with the current Python; stop the pipeline if it fails."""
    cmd = [sys.executable, "-u", os.path.join(PROJECT_ROOT, rel_path), *args]
    print(f"-> {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def header(title: str) -> None:
    print(f"\n{'=' * 30}  {title}  {'=' * 30}\n", flush=True)


def tf(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().upper()
    if s == "TRUE":
        return True
    if s == "FALSE":
        return False
    raise ValueError(f"Expected true or false, got {v!r}")


def path_in(cfg: dict, key: str, scenario: str | None = None) -> str:
    p = cfg["paths"][key]
    p = p.format(scenario=scenario) if scenario else p
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


def status(path: str) -> str:
    rel = os.path.relpath(path, PROJECT_ROOT)
    return f"{'found  ' if os.path.exists(path) else 'MISSING'}  {rel}"


def plan(cfg: dict, run: dict, modes: list[str]) -> list[str]:
    """Print the plan; return the list of required files that are missing."""
    missing = []
    rows = []

    qb = os.path.join(path_in(cfg, "data_dir"), "Qb_SACSMA.feather")
    qs = os.path.join(path_in(cfg, "data_dir"), "Q_SACSMA.feather")
    rows.append(("1  SAC-SMA streamflow and baseflow", run["baseflow"], [qs, qb]))
    if not run["baseflow"]:
        missing += [p for p in (qs,) if not os.path.exists(p)]

    lam = path_in(cfg, "lambda_file")
    needs_lam = cfg["scenario"] in ("ALL", "BUDYKO", "BUDYKO_DA")
    rows.append(("1b Horton Index lambda (SAC-SMA ET, PET, baseflow)", run["lambda"], [lam]))
    if not run["lambda"] and needs_lam and (run["phm"] or run["tune"] or run["simulate"]) \
            and not os.path.exists(lam):
        missing.append(lam)

    split = path_in(cfg, "basin_split_file")
    split_made = run["phm"] and any(normalize_param_mode(m) != "CALIBRATED" for m in modes)

    for mode in modes:
        basin = normalize_param_mode(mode) == "CALIBRATED"
        tag, lab = ("2a", "basin-level") if basin else ("2b", "global")
        key = "calibrated_params" if basin else "global_calibrated_params"
        files = [path_in(cfg, key)]
        rows.append((f"{tag} PHM calibration ({lab}, channel 1: SAC-SMA ET)", run["phm"], files))
        if not run["phm"]:
            missing += [p for p in files if not os.path.exists(p)]

        res = os.path.join(path_in(cfg, "result_dir"), mode)
        da_on = cfg.get("da", {}).get("enabled", False) and cfg["scenario"] in ("ALL", "BUDYKO_DA")
        tuned = os.path.join(res, "DA_TUNING", "da_tuned.json")
        tune_files = ([tuned] + ([split] if basin else [])) if da_on else []
        rows.append((f"3  DA tuning ({lab})", run["tune"] and da_on, tune_files))
        # basin-level tuning uses the training basins of the global split
        if basin and run["tune"] and da_on and not split_made and not os.path.exists(split):
            missing.append(split)
        rows.append((f"4  Simulation ({lab}, scenario {cfg['scenario']})", run["simulate"], [res]))

    print("\n  STEP                                                  RUN    FILES")
    for name, on, files in rows:
        first = True
        for f in files or ["-"]:
            line = status(f) if f != "-" else "-"
            print(f"  {name if first else '':<54} {('true' if on else 'false') if first else ' ':<6} {line}")
            first = False
    return missing


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Unified Budyko + DA pipeline (settings in config.yaml)")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML file")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only")
    parser.add_argument("--no-parallel", action="store_true", help="Force sequential run (debugging)")
    parser.add_argument("--baseflow", default=None, help="true/false: step 1, SAC-SMA MOD_RUN streamflow and baseflow")
    parser.add_argument("--lambda", dest="lam", default=None, help="true/false: step 1b, Horton Index lambda")
    parser.add_argument("--phm", default=None, help="true/false: step 2, PHM parameter calibration")
    parser.add_argument("--tune", default=None, help="true/false: step 3, DA tuning")
    parser.add_argument("--simulate", default=None, help="true/false: step 4, simulations")
    parser.add_argument("--param-mode", "--param_mode", dest="param_mode", default=None,
                        help="One mode only: Simulation_with_BASIN_CALIB_PARAMS or Simulation_with_GLOBAL_CAL_PARAMS")
    args = parser.parse_args()

    banner()
    cfg = load_config(args.config)
    validate_config(cfg)
    cfg["scenario"] = normalize_scenario_key(cfg["scenario"])
    if args.no_parallel:
        cfg.setdefault("parallel", {})["enabled"] = False

    pipe = cfg.get("pipeline", {})
    cli = {"baseflow": args.baseflow, "lambda": args.lam, "phm": args.phm, "tune": args.tune,
           "simulate": args.simulate}
    run = {k: tf(cli[k]) if cli[k] is not None else tf(pipe.get(STEP_KEYS[k], True)) for k in STEP_KEYS}
    modes = [args.param_mode] if args.param_mode else pipe.get("param_modes", ALL_MODES)
    modes = [m for m in ALL_MODES if normalize_param_mode(m) in {normalize_param_mode(x) for x in modes}]

    da = cfg.get("da", {})
    print("\n" + "-" * 110)
    print(f"✅ Project Root : {PROJECT_ROOT}")
    print(f"✅ Config File  : {cfg['_config_path']}")
    print(f"✅ Param modes  : {', '.join(modes)}")
    print(f"✅ Scenario     : {cfg['scenario']}")
    print(f"✅ DA settings  : enabled={da.get('enabled', False)}, use_tuned={da.get('use_tuned', True)}, "
          f"init_std_frac={da.get('init_std_frac')}")
    print(f"✅ Start Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    missing = plan(cfg, run, modes)
    print("-" * 110)

    if missing:
        print("\n❌ Steps set to false need existing files that are missing:")
        for p in missing:
            print(f"   {os.path.relpath(p, PROJECT_ROOT)}")
        print("   Set the corresponding step to true.\n")
        sys.exit(1)
    if args.dry_run:
        print("\n🟡 DRY RUN enabled. No execution performed.\n")
        return

    # ---- 1. SAC-SMA MOD_RUN streamflow and baseflow (shared by both modes) ----
    if run["baseflow"]:
        header("STEP 1: SAC-SMA STREAMFLOW AND BASEFLOW")
        run_script("data/baseflow_extractor.py")

    # ---- 1b. Horton Index lambda per basin (fixed afterwards) ----
    if run["lambda"]:
        header("STEP 1b: HORTON INDEX LAMBDA")
        run_script("scripts/calibrate_hi_lambda.py")

    # ---- 2. PHM calibration for all modes first (global step writes basin_split.json) ----
    def mode_info(mode):
        c = mode_cfg(cfg, mode)
        basin = c["param_mode"] == "CALIBRATED"
        return (c, basin, run_sim_calibrated if basin else run_sim_uncalibrated,
                "BASIN-LEVEL" if basin else "GLOBAL")

    if run["phm"]:
        for mode in modes:
            c, basin, _, label = mode_info(mode)
            header(f"STEP 2{'a' if basin else 'b'}: PHM CALIBRATION ({label})")
            script = "scripts/calibration.py" if basin else "scripts/calibration_global.py"
            run_script(script, *workers_arg(c))

    # ---- 3-4. DA tuning and simulation per mode ----
    for mode in modes:
        c, basin, engine, label = mode_info(mode)

        if run["tune"] and c.get("da", {}).get("enabled", False) and c["scenario"] in ("ALL", "BUDYKO_DA"):
            header(f"STEP 3: DA TUNING ({label})")
            t = copy.deepcopy(c)
            t["da"]["tune"] = True
            engine(t)

        if run["simulate"]:
            header(f"STEP 4: SIMULATION ({label})")
            s = copy.deepcopy(c)
            s.setdefault("da", {})["tune"] = False
            engine(s)

    print(f"\n✅ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()







# # run_budyko_da_model.py
# """
# Unified entry point. Each step is switched on/off in config.yaml (pipeline block)
# or on the command line (true/false overrides the config):

#     python run_budyko_da_model.py                                   # as set in config.yaml
#     python run_budyko_da_model.py --lambda false --phm false --tune true --simulate true --param_mode Simulation_with_BASIN_CALIB_PARAMS
#     python run_budyko_da_model.py --dry-run                         # print the plan only

# Steps
#     1  --lambda    Horton Index lambda calibration + observed monthly baseflow (shared by both modes)
#     2  --phm       PHM parameter calibration (basin-level: calibration.py, global: calibration_global.py),
#                    once per ET formulation needed by the scenarios (BASE and/or BUDYKO)
#     3  --tune      DA tuning (NRR) -> <result_dir>/DA_TUNING/da_tuned.json
#     4  --simulate  BASE / BUDYKO / BUDYKO_DA simulations (scenario from config.yaml)
# A step set to false uses the existing files; the plan printed at start shows whether they exist.
# """
# import os
# import sys
# import argparse
# import copy
# import subprocess
# import yaml
# import shutil
# from datetime import datetime

# PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from scripts.run_simulation import run_simulations_from_config as run_sim_calibrated
# from scripts.run_simulation_uncalib_global import run_simulations_from_config as run_sim_uncalibrated

# STEP_KEYS = {"lambda": "calibrate_lambda", "phm": "calibrate_phm", "tune": "tune_da", "simulate": "simulate"}
# ALL_MODES = ["Simulation_with_BASIN_CALIB_PARAMS", "Simulation_with_GLOBAL_CAL_PARAMS"]


# # ============================================================
# # UTILITIES
# # ============================================================
# def print_centered(text: str, width: int = None):
#     if width is None:
#         width = shutil.get_terminal_size((120, 20)).columns
#     for line in text.split("\n"):
#         print(line.center(width))


# def banner():
#     ascii_header = r"""
# ==========================================================================================================
# Embedding Budyko-Constrained ET Assimilation into a Parsimonious Hydrologic Model for Streamflow Prediction

#                Authors:   Habtamu Tamiru, Mesfin Mekonnen, Parnian Ghaneei, Hamid Moradkhani
# Department of Civil, Construction, and Environmental Engineering, University of Alabama, Tuscaloosa, AL, USA
#                Corresponding author: Habtamu Tamiru (hdagne1@crimson.ua.edu)

#   SCENARIOS IMPLEMENTED:
#      [1] BASE       : PET-scaling ET with soil-moisture stress
#      [2] BUDYKO     : Horton Index (Budyko-type) ET, Abeshu & Li (2021)
#      [3] BUDYKO_DA  : BUDYKO model with EnKF assimilation of Budyko ET, Moradkhani et al. (2005)
# ==========================================================================================================
# """
#     print_centered(ascii_header)


# def load_config(config_path: str) -> dict:
#     if not os.path.isabs(config_path):
#         config_path = os.path.join(PROJECT_ROOT, config_path)
#     if not os.path.exists(config_path):
#         raise FileNotFoundError(f"Config file not found:\n  {config_path}")
#     with open(config_path, "r", encoding="utf-8") as f:
#         cfg = yaml.safe_load(f)
#     if cfg is None:
#         raise ValueError(f"YAML file is empty/invalid:\n  {config_path}")
#     cfg["_config_path"] = config_path
#     return cfg


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL",
#         "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s}")
#     return mapping[s]


# def validate_config(cfg: dict):
#     for k in ("scenario", "paths"):
#         if k not in cfg:
#             raise KeyError(f"Missing required config key: {k}")
#     for k in ("data_dir", "result_dir", "calibrated_params", "global_calibrated_params",
#               "basin_split_file", "basin_lambda", "global_lambda"):
#         if k not in cfg["paths"]:
#             raise KeyError(f"Missing required config key: paths.{k}")


# def normalize_param_mode(mode: str) -> str:
#     """CALIBRATED = basin-level parameters; UNCALIBRATED = global parameters."""
#     s = str(mode).strip().upper()
#     mapping = {
#         "CALIBRATED": "CALIBRATED", "UNCALIBRATED": "UNCALIBRATED",
#         "SIMULATION_WITH_BASIN_CALIB_PARAMS": "CALIBRATED",
#         "SIMULATION_WITH_GLOBAL_CAL_PARAMS": "UNCALIBRATED",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown param_mode: {mode}\nAllowed: {' | '.join(ALL_MODES)}")
#     return mapping[s]


# def mode_cfg(cfg: dict, mode: str) -> dict:
#     """Copy of cfg for one parameter mode (params block, result_dir)."""
#     c = copy.deepcopy(cfg)
#     pmode = normalize_param_mode(mode)
#     c["param_mode"] = pmode
#     params_cfg = c.get("params")
#     if isinstance(params_cfg, dict) and pmode in params_cfg:
#         c["params"] = params_cfg[pmode]
#     sub = "Simulation_with_BASIN_CALIB_PARAMS" if pmode == "CALIBRATED" else "Simulation_with_GLOBAL_CAL_PARAMS"
#     c["paths"]["result_dir"] = os.path.join(cfg["paths"]["result_dir"], sub)
#     return c


# def et_needed(scenario: str) -> list[str]:
#     """ET formulations to calibrate: BASE for BASE; BUDYKO for BUDYKO and BUDYKO_DA."""
#     return {"ALL": ["BASE", "BUDYKO"], "BASE": ["BASE"],
#             "BUDYKO": ["BUDYKO"], "BUDYKO_DA": ["BUDYKO"]}[scenario]


# def workers_arg(cfg: dict) -> list[str]:
#     w = int(cfg.get("parallel", {}).get("max_workers", -1))
#     return ["--workers", str(w)] if w > 0 else []


# def run_script(rel_path: str, *args: str) -> None:
#     """Run one pipeline script with the current Python; stop the pipeline if it fails."""
#     cmd = [sys.executable, "-u", os.path.join(PROJECT_ROOT, rel_path), *args]
#     print(f"-> {' '.join(cmd[1:])}", flush=True)
#     subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


# def header(title: str) -> None:
#     print(f"\n{'=' * 30}  {title}  {'=' * 30}\n", flush=True)


# def tf(v) -> bool:
#     if isinstance(v, bool):
#         return v
#     s = str(v).strip().upper()
#     if s == "TRUE":
#         return True
#     if s == "FALSE":
#         return False
#     raise ValueError(f"Expected true or false, got {v!r}")


# def path_in(cfg: dict, key: str, scenario: str | None = None) -> str:
#     p = cfg["paths"][key]
#     p = p.format(scenario=scenario) if scenario else p
#     return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


# def status(path: str) -> str:
#     rel = os.path.relpath(path, PROJECT_ROOT)
#     return f"{'found  ' if os.path.exists(path) else 'MISSING'}  {rel}"


# def plan(cfg: dict, run: dict, modes: list[str]) -> list[str]:
#     """Print the plan; return the list of required files that are missing."""
#     missing = []
#     ets = et_needed(cfg["scenario"])
#     rows = []

#     lam = path_in(cfg, "basin_lambda")
#     qb = os.path.join(path_in(cfg, "data_dir"), "Qb_SACSMA.feather")
#     rows.append(("1  Lambda calibration + baseflow", run["lambda"], [lam, qb]))
#     if not run["lambda"]:
#         missing += [p for p in (lam, qb) if not os.path.exists(p)]

#     split = path_in(cfg, "basin_split_file")
#     split_made = run["phm"] and any(normalize_param_mode(m) != "CALIBRATED" for m in modes)

#     for mode in modes:
#         basin = normalize_param_mode(mode) == "CALIBRATED"
#         tag, lab = ("2a", "basin-level") if basin else ("2b", "global")
#         key = "calibrated_params" if basin else "global_calibrated_params"
#         files = [path_in(cfg, key, et) for et in ets]
#         if not basin and "BUDYKO" in ets:
#             files.append(path_in(cfg, "global_lambda"))
#         rows.append((f"{tag} PHM calibration ({lab}, ET: {'+'.join(ets)})", run["phm"], files))
#         if not run["phm"]:
#             missing += [p for p in files if not os.path.exists(p)]

#         res = os.path.join(path_in(cfg, "result_dir"), mode)
#         da_on = cfg.get("da", {}).get("enabled", False) and cfg["scenario"] in ("ALL", "BUDYKO_DA")
#         tuned = os.path.join(res, "DA_TUNING", "da_tuned.json")
#         tune_files = ([tuned] + ([split] if basin else [])) if da_on else []
#         rows.append((f"3  DA tuning ({lab})", run["tune"] and da_on, tune_files))
#         # basin-level tuning uses the training basins of the global split
#         if basin and run["tune"] and da_on and not split_made and not os.path.exists(split):
#             missing.append(split)
#         rows.append((f"4  Simulation ({lab}, scenario {cfg['scenario']})", run["simulate"], [res]))

#     print("\n  STEP                                                  RUN    FILES")
#     for name, on, files in rows:
#         first = True
#         for f in files or ["-"]:
#             line = status(f) if f != "-" else "-"
#             print(f"  {name if first else '':<54} {('true' if on else 'false') if first else ' ':<6} {line}")
#             first = False
#     return missing


# # ============================================================
# # MAIN
# # ============================================================
# def main():
#     parser = argparse.ArgumentParser(description="Unified Budyko + DA pipeline (settings in config.yaml)")
#     parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML file")
#     parser.add_argument("--dry-run", action="store_true", help="Print the plan only")
#     parser.add_argument("--no-parallel", action="store_true", help="Force sequential run (debugging)")
#     parser.add_argument("--lambda", dest="lam", default=None, help="true/false: step 1, lambda calibration")
#     parser.add_argument("--phm", default=None, help="true/false: step 2, PHM parameter calibration")
#     parser.add_argument("--tune", default=None, help="true/false: step 3, DA tuning")
#     parser.add_argument("--simulate", default=None, help="true/false: step 4, simulations")
#     parser.add_argument("--param-mode", "--param_mode", dest="param_mode", default=None,
#                         help="One mode only: Simulation_with_BASIN_CALIB_PARAMS or Simulation_with_GLOBAL_CAL_PARAMS")
#     args = parser.parse_args()

#     banner()
#     cfg = load_config(args.config)
#     validate_config(cfg)
#     cfg["scenario"] = normalize_scenario_key(cfg["scenario"])
#     if args.no_parallel:
#         cfg.setdefault("parallel", {})["enabled"] = False

#     pipe = cfg.get("pipeline", {})
#     cli = {"lambda": args.lam, "phm": args.phm, "tune": args.tune, "simulate": args.simulate}
#     run = {k: tf(cli[k]) if cli[k] is not None else tf(pipe.get(STEP_KEYS[k], True)) for k in STEP_KEYS}
#     modes = [args.param_mode] if args.param_mode else pipe.get("param_modes", ALL_MODES)
#     modes = [m for m in ALL_MODES if normalize_param_mode(m) in {normalize_param_mode(x) for x in modes}]

#     da = cfg.get("da", {})
#     print("\n" + "-" * 110)
#     print(f"✅ Project Root : {PROJECT_ROOT}")
#     print(f"✅ Config File  : {cfg['_config_path']}")
#     print(f"✅ Param modes  : {', '.join(modes)}")
#     print(f"✅ Scenario     : {cfg['scenario']}")
#     print(f"✅ DA settings  : enabled={da.get('enabled', False)}, use_tuned={da.get('use_tuned', True)}, "
#           f"init_std_frac={da.get('init_std_frac')}")
#     print(f"✅ Start Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
#     missing = plan(cfg, run, modes)
#     print("-" * 110)

#     if missing:
#         print("\n❌ Steps set to false need existing files that are missing:")
#         for p in missing:
#             print(f"   {os.path.relpath(p, PROJECT_ROOT)}")
#         print("   Set the corresponding step to true.\n")
#         sys.exit(1)
#     if args.dry_run:
#         print("\n🟡 DRY RUN enabled. No execution performed.\n")
#         return

#     # ---- 1. lambda (shared by both modes) ----
#     if run["lambda"]:
#         header("STEP 1: LAMBDA CALIBRATION + OBSERVED BASEFLOW")
#         run_script("scripts/calibrate_hi_lambda.py")
#         run_script("data/baseflow_extractor.py")

#     # ---- 2. PHM calibration for all modes first (global step writes basin_split.json) ----
#     def mode_info(mode):
#         c = mode_cfg(cfg, mode)
#         basin = c["param_mode"] == "CALIBRATED"
#         return (c, basin, run_sim_calibrated if basin else run_sim_uncalibrated,
#                 "BASIN-LEVEL" if basin else "GLOBAL")

#     if run["phm"]:
#         for mode in modes:
#             c, basin, _, label = mode_info(mode)
#             header(f"STEP 2{'a' if basin else 'b'}: PHM CALIBRATION ({label})")
#             script = "scripts/calibration.py" if basin else "scripts/calibration_global.py"
#             for et in et_needed(c["scenario"]):
#                 run_script(script, "--et", et, *workers_arg(c))

#     # ---- 3-4. DA tuning and simulation per mode ----
#     for mode in modes:
#         c, basin, engine, label = mode_info(mode)

#         if run["tune"] and c.get("da", {}).get("enabled", False) and c["scenario"] in ("ALL", "BUDYKO_DA"):
#             header(f"STEP 3: DA TUNING ({label})")
#             t = copy.deepcopy(c)
#             t["da"]["tune"] = True
#             engine(t)

#         if run["simulate"]:
#             header(f"STEP 4: SIMULATION ({label})")
#             s = copy.deepcopy(c)
#             s.setdefault("da", {})["tune"] = False
#             engine(s)

#     print(f"\n✅ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# if __name__ == "__main__":
#     main()












# # run_budyko_da_model.py
# """
# Unified entry point. Each step is switched on/off in config.yaml (pipeline block)
# or on the command line (true/false overrides the config):

#     python run_budyko_da_model.py                                   # as set in config.yaml
#     python run_budyko_da_model.py --lambda false --phm false --tune true --simulate true --param_mode Simulation_with_BASIN_CALIB_PARAMS
#     python run_budyko_da_model.py --dry-run                         # print the plan only

# Steps
#     1  --lambda    Horton Index lambda calibration + observed monthly baseflow (shared by both modes)
#     2  --phm       PHM parameter calibration (basin-level: calibration.py, global: calibration_global.py),
#                    once per ET formulation needed by the scenarios (BASE and/or BUDYKO)
#     3  --tune      DA tuning (NRR) -> <result_dir>/DA_TUNING/da_tuned.json
#     4  --simulate  BASE / BUDYKO / BUDYKO_DA simulations (scenario from config.yaml)
# A step set to false uses the existing files; the plan printed at start shows whether they exist.
# """
# import os
# import sys
# import argparse
# import copy
# import subprocess
# import yaml
# import shutil
# from datetime import datetime

# PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from scripts.run_simulation import run_simulations_from_config as run_sim_calibrated
# from scripts.run_simulation_uncalib_global import run_simulations_from_config as run_sim_uncalibrated

# STEP_KEYS = {"lambda": "calibrate_lambda", "phm": "calibrate_phm", "tune": "tune_da", "simulate": "simulate"}
# ALL_MODES = ["Simulation_with_BASIN_CALIB_PARAMS", "Simulation_with_GLOBAL_CAL_PARAMS"]


# # ============================================================
# # UTILITIES
# # ============================================================
# def print_centered(text: str, width: int = None):
#     if width is None:
#         width = shutil.get_terminal_size((120, 20)).columns
#     for line in text.split("\n"):
#         print(line.center(width))


# def banner():
#     ascii_header = r"""
# ==========================================================================================================
# Embedding Budyko-Constrained ET Assimilation into a Parsimonious Hydrologic Model for Streamflow Prediction

#                Authors:   Habtamu Tamiru, Mesfin Mekonnen, Parnian Ghaneei, Hamid Moradkhani
# Department of Civil, Construction, and Environmental Engineering, University of Alabama, Tuscaloosa, AL, USA
#                Corresponding author: Habtamu Tamiru (hdagne1@crimson.ua.edu)

#   SCENARIOS:
#      [1] BASE       : storage-dependent PET-scaling ET (HBV form)
#      [2] BUDYKO     : Horton Index (Budyko-type) ET, Abeshu & Li (2021)
#      [3] BUDYKO_DA  : BUDYKO model with EnKF assimilation of Budyko ET, Moradkhani et al. (2005)
# ==========================================================================================================
# """
#     print_centered(ascii_header)


# def load_config(config_path: str) -> dict:
#     if not os.path.isabs(config_path):
#         config_path = os.path.join(PROJECT_ROOT, config_path)
#     if not os.path.exists(config_path):
#         raise FileNotFoundError(f"Config file not found:\n  {config_path}")
#     with open(config_path, "r", encoding="utf-8") as f:
#         cfg = yaml.safe_load(f)
#     if cfg is None:
#         raise ValueError(f"YAML file is empty/invalid:\n  {config_path}")
#     cfg["_config_path"] = config_path
#     return cfg


# def normalize_scenario_key(s: str) -> str:
#     s = str(s).strip().upper()
#     mapping = {
#         "ALL": "ALL",
#         "BASE": "BASE", "BASE_MODEL": "BASE", "BASE-MODEL": "BASE",
#         "BUDYKO": "BUDYKO", "BUDYKO_MODEL": "BUDYKO", "BUDYKO-MODEL": "BUDYKO",
#         "BUDYKO_DA": "BUDYKO_DA", "BUDYKO_DA_MODEL": "BUDYKO_DA", "BUDYKO+DA": "BUDYKO_DA",
#         "DA": "BUDYKO_DA", "ENKF": "BUDYKO_DA",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown scenario: {s}")
#     return mapping[s]


# def validate_config(cfg: dict):
#     for k in ("scenario", "paths"):
#         if k not in cfg:
#             raise KeyError(f"Missing required config key: {k}")
#     for k in ("data_dir", "result_dir", "calibrated_params", "global_calibrated_params",
#               "basin_split_file", "basin_lambda", "global_lambda"):
#         if k not in cfg["paths"]:
#             raise KeyError(f"Missing required config key: paths.{k}")


# def normalize_param_mode(mode: str) -> str:
#     """CALIBRATED = basin-level parameters; UNCALIBRATED = global parameters."""
#     s = str(mode).strip().upper()
#     mapping = {
#         "CALIBRATED": "CALIBRATED", "UNCALIBRATED": "UNCALIBRATED",
#         "SIMULATION_WITH_BASIN_CALIB_PARAMS": "CALIBRATED",
#         "SIMULATION_WITH_GLOBAL_CAL_PARAMS": "UNCALIBRATED",
#     }
#     if s not in mapping:
#         raise ValueError(f"Unknown param_mode: {mode}\nAllowed: {' | '.join(ALL_MODES)}")
#     return mapping[s]


# def mode_cfg(cfg: dict, mode: str) -> dict:
#     """Copy of cfg for one parameter mode (params block, result_dir)."""
#     c = copy.deepcopy(cfg)
#     pmode = normalize_param_mode(mode)
#     c["param_mode"] = pmode
#     params_cfg = c.get("params")
#     if isinstance(params_cfg, dict) and pmode in params_cfg:
#         c["params"] = params_cfg[pmode]
#     sub = "Simulation_with_BASIN_CALIB_PARAMS" if pmode == "CALIBRATED" else "Simulation_with_GLOBAL_CAL_PARAMS"
#     c["paths"]["result_dir"] = os.path.join(cfg["paths"]["result_dir"], sub)
#     return c


# def et_needed(scenario: str) -> list[str]:
#     """ET formulations to calibrate: BASE for BASE; BUDYKO for BUDYKO and BUDYKO_DA."""
#     return {"ALL": ["BASE", "BUDYKO"], "BASE": ["BASE"],
#             "BUDYKO": ["BUDYKO"], "BUDYKO_DA": ["BUDYKO"]}[scenario]


# def workers_arg(cfg: dict) -> list[str]:
#     w = int(cfg.get("parallel", {}).get("max_workers", -1))
#     return ["--workers", str(w)] if w > 0 else []


# def run_script(rel_path: str, *args: str) -> None:
#     """Run one pipeline script with the current Python; stop the pipeline if it fails."""
#     cmd = [sys.executable, "-u", os.path.join(PROJECT_ROOT, rel_path), *args]
#     print(f"-> {' '.join(cmd[1:])}", flush=True)
#     subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


# def header(title: str) -> None:
#     print(f"\n{'=' * 30}  {title}  {'=' * 30}\n", flush=True)


# def tf(v) -> bool:
#     if isinstance(v, bool):
#         return v
#     s = str(v).strip().upper()
#     if s == "TRUE":
#         return True
#     if s == "FALSE":
#         return False
#     raise ValueError(f"Expected true or false, got {v!r}")


# def path_in(cfg: dict, key: str, scenario: str | None = None) -> str:
#     p = cfg["paths"][key]
#     p = p.format(scenario=scenario) if scenario else p
#     return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


# def status(path: str) -> str:
#     rel = os.path.relpath(path, PROJECT_ROOT)
#     return f"{'found  ' if os.path.exists(path) else 'MISSING'}  {rel}"


# def plan(cfg: dict, run: dict, modes: list[str]) -> list[str]:
#     """Print the plan; return the list of required files that are missing."""
#     missing = []
#     ets = et_needed(cfg["scenario"])
#     rows = []

#     lam = path_in(cfg, "basin_lambda")
#     qb = os.path.join(path_in(cfg, "data_dir"), "Qb_USGS.feather")
#     rows.append(("1  Lambda calibration + baseflow", run["lambda"], [lam, qb]))
#     if not run["lambda"]:
#         missing += [p for p in (lam, qb) if not os.path.exists(p)]

#     split = path_in(cfg, "basin_split_file")
#     split_made = run["phm"] and any(normalize_param_mode(m) != "CALIBRATED" for m in modes)

#     for mode in modes:
#         basin = normalize_param_mode(mode) == "CALIBRATED"
#         tag, lab = ("2a", "basin-level") if basin else ("2b", "global")
#         key = "calibrated_params" if basin else "global_calibrated_params"
#         files = [path_in(cfg, key, et) for et in ets]
#         if not basin and "BUDYKO" in ets:
#             files.append(path_in(cfg, "global_lambda"))
#         rows.append((f"{tag} PHM calibration ({lab}, ET: {'+'.join(ets)})", run["phm"], files))
#         if not run["phm"]:
#             missing += [p for p in files if not os.path.exists(p)]

#         res = os.path.join(path_in(cfg, "result_dir"), mode)
#         da_on = cfg.get("da", {}).get("enabled", False) and cfg["scenario"] in ("ALL", "BUDYKO_DA")
#         tuned = os.path.join(res, "DA_TUNING", "da_tuned.json")
#         tune_files = ([tuned] + ([split] if basin else [])) if da_on else []
#         rows.append((f"3  DA tuning ({lab})", run["tune"] and da_on, tune_files))
#         # basin-level tuning uses the training basins of the global split
#         if basin and run["tune"] and da_on and not split_made and not os.path.exists(split):
#             missing.append(split)
#         rows.append((f"4  Simulation ({lab}, scenario {cfg['scenario']})", run["simulate"], [res]))

#     print("\n  STEP                                                  RUN    FILES")
#     for name, on, files in rows:
#         first = True
#         for f in files or ["-"]:
#             line = status(f) if f != "-" else "-"
#             print(f"  {name if first else '':<54} {('true' if on else 'false') if first else ' ':<6} {line}")
#             first = False
#     return missing


# # ============================================================
# # MAIN
# # ============================================================
# def main():
#     parser = argparse.ArgumentParser(description="Unified Budyko + DA pipeline (settings in config.yaml)")
#     parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML file")
#     parser.add_argument("--dry-run", action="store_true", help="Print the plan only")
#     parser.add_argument("--no-parallel", action="store_true", help="Force sequential run (debugging)")
#     parser.add_argument("--lambda", dest="lam", default=None, help="true/false: step 1, lambda calibration")
#     parser.add_argument("--phm", default=None, help="true/false: step 2, PHM parameter calibration")
#     parser.add_argument("--tune", default=None, help="true/false: step 3, DA tuning")
#     parser.add_argument("--simulate", default=None, help="true/false: step 4, simulations")
#     parser.add_argument("--param-mode", "--param_mode", dest="param_mode", default=None,
#                         help="One mode only: Simulation_with_BASIN_CALIB_PARAMS or Simulation_with_GLOBAL_CAL_PARAMS")
#     args = parser.parse_args()

#     banner()
#     cfg = load_config(args.config)
#     validate_config(cfg)
#     cfg["scenario"] = normalize_scenario_key(cfg["scenario"])
#     if args.no_parallel:
#         cfg.setdefault("parallel", {})["enabled"] = False

#     pipe = cfg.get("pipeline", {})
#     cli = {"lambda": args.lam, "phm": args.phm, "tune": args.tune, "simulate": args.simulate}
#     run = {k: tf(cli[k]) if cli[k] is not None else tf(pipe.get(STEP_KEYS[k], True)) for k in STEP_KEYS}
#     modes = [args.param_mode] if args.param_mode else pipe.get("param_modes", ALL_MODES)
#     modes = [m for m in ALL_MODES if normalize_param_mode(m) in {normalize_param_mode(x) for x in modes}]

#     da = cfg.get("da", {})
#     print("\n" + "-" * 110)
#     print(f"✅ Project Root : {PROJECT_ROOT}")
#     print(f"✅ Config File  : {cfg['_config_path']}")
#     print(f"✅ Param modes  : {', '.join(modes)}")
#     print(f"✅ Scenario     : {cfg['scenario']}")
#     print(f"✅ DA settings  : enabled={da.get('enabled', False)}, use_tuned={da.get('use_tuned', True)}, "
#           f"init_std_frac={da.get('init_std_frac')}")
#     print(f"✅ Start Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
#     missing = plan(cfg, run, modes)
#     print("-" * 110)

#     if missing:
#         print("\n❌ Steps set to false need existing files that are missing:")
#         for p in missing:
#             print(f"   {os.path.relpath(p, PROJECT_ROOT)}")
#         print("   Set the corresponding step to true.\n")
#         sys.exit(1)
#     if args.dry_run:
#         print("\n🟡 DRY RUN enabled. No execution performed.\n")
#         return

#     # ---- 1. lambda (shared by both modes) ----
#     if run["lambda"]:
#         header("STEP 1: LAMBDA CALIBRATION + OBSERVED BASEFLOW")
#         run_script("scripts/calibrate_hi_lambda.py")
#         run_script("data/baseflow_extractor.py")

#     # ---- 2. PHM calibration for all modes first (global step writes basin_split.json) ----
#     def mode_info(mode):
#         c = mode_cfg(cfg, mode)
#         basin = c["param_mode"] == "CALIBRATED"
#         return (c, basin, run_sim_calibrated if basin else run_sim_uncalibrated,
#                 "BASIN-LEVEL" if basin else "GLOBAL")

#     if run["phm"]:
#         for mode in modes:
#             c, basin, _, label = mode_info(mode)
#             header(f"STEP 2{'a' if basin else 'b'}: PHM CALIBRATION ({label})")
#             script = "scripts/calibration.py" if basin else "scripts/calibration_global.py"
#             for et in et_needed(c["scenario"]):
#                 run_script(script, "--et", et, *workers_arg(c))

#     # ---- 3-4. DA tuning and simulation per mode ----
#     for mode in modes:
#         c, basin, engine, label = mode_info(mode)

#         if run["tune"] and c.get("da", {}).get("enabled", False) and c["scenario"] in ("ALL", "BUDYKO_DA"):
#             header(f"STEP 3: DA TUNING ({label})")
#             t = copy.deepcopy(c)
#             t["da"]["tune"] = True
#             engine(t)

#         if run["simulate"]:
#             header(f"STEP 4: SIMULATION ({label})")
#             s = copy.deepcopy(c)
#             s.setdefault("da", {})["tune"] = False
#             engine(s)

#     print(f"\n✅ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# if __name__ == "__main__":
#     main()











