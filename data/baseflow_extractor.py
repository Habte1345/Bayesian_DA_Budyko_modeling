"""
baseflow_extractor.py

Monthly CAMELS SAC-SMA streamflow and baseflow (mm/month), 2000-2014, from the daily
SAC-SMA simulated streamflow MOD_RUN (mean over calibration runs), summed to complete months.
    Q_SACSMA   MOD_RUN                                     -> PHM calibration target
    Qb_SACSMA  baseflow from the one-parameter recursive digital filter on MOD_RUN
               (Lyne & Hollick, 1979; Nathan & McMahon, 1990; alpha 0.925, 3 passes,
               30-day reflection, Ladson et al., 2013)      -> reference only (not used by
                                                              the PHM or the DA)
Same source, filter and settings as scripts/calibrate_hi_lambda.py.
USGS streamflow is not used here; it is used only to evaluate the simulated streamflow.

Run
    python data/baseflow_extractor.py
Output
    data/processed/Q_SACSMA.feather    (Date column + one column per gauge, mm/month)
    data/processed/Qb_SACSMA.feather   (Date column + one column per gauge, mm/month)
"""

import os
import sys

DATA_DIR_SCRIPT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(DATA_DIR_SCRIPT, ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, DATA_DIR_SCRIPT)

from calibrate_hi_lambda import baseflow_daily, load_sacsma_daily, monthly_sum_complete  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


def save(df, name: str) -> None:
    df = df.copy()
    df.index.name = "Date"
    df.columns = df.columns.astype(str)
    path = os.path.join(OUT_DIR, name)
    df.reset_index().to_feather(path)
    print(f"Saved {df.shape} mm/month -> {path}", flush=True)


if __name__ == "__main__":
    q_day = load_sacsma_daily("MOD_RUN")
    Q_m = monthly_sum_complete(q_day)
    Qb_m = monthly_sum_complete(baseflow_daily(q_day))
    print(f"SAC-SMA MOD_RUN: {q_day.shape[1]} basins | BFI median "
          f"{(Qb_m.sum() / Q_m.sum()).median():.3f}", flush=True)
    save(Q_m, "Q_SACSMA.feather")
    save(Qb_m, "Qb_SACSMA.feather")






# """
# baseflow_extractor.py

# Monthly baseflow (mm/month), 2000-2014, for the CAMELS basins: one-parameter
# recursive digital filter (Lyne & Hollick, 1979; Nathan & McMahon, 1990; alpha 0.925,
# 3 passes, 30-day reflection, Ladson et al., 2013) on daily CAMELS SAC-SMA simulated
# streamflow (MOD_RUN, mean over calibration runs), summed to complete months.
# Same source (QB_SOURCE), filter and settings as scripts/calibrate_hi_lambda.py.

# Run
#     python data/baseflow_extractor.py
# Output
#     data/processed/Qb_SACSMA.feather   (Date column + one column per gauge, mm/month)
# """

# import os
# import sys

# DATA_DIR_SCRIPT = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(DATA_DIR_SCRIPT, ".."))
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
# sys.path.insert(0, DATA_DIR_SCRIPT)

# from calibrate_hi_lambda import QB_SOURCE, monthly_baseflow  # noqa: E402

# OUT = os.path.join(PROJECT_ROOT, "data", "processed", f"Qb_{QB_SOURCE}.feather")

# if __name__ == "__main__":
#     qb = monthly_baseflow()
#     qb.index.name = "Date"
#     qb.columns = qb.columns.astype(str)
#     qb.reset_index().to_feather(OUT)
#     print(f"Saved {qb.shape} mm/month -> {OUT}")