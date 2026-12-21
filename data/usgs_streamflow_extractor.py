"""
usgs_streamflow_extractor.py

Monthly USGS streamflow (mm/month) for the 671 CAMELS basins, 2000-2014.

Source
    CAMELS daily USGS streamflow, quality-controlled files *_streamflow_qc.txt
    (Newman et al., 2015, HESS; Addor et al., 2017, HESS).
    Columns: gauge_id, year, month, day, Q [ft3/s], QC flag; missing = -999.
Basin area
    area_gages2 [km2] from CAMELS attributes v2.0 (HydroShare resource
    658c359b8c83494aac0f58145b1b04e6).
Conversion
    Q [mm/day] = Q [ft3/s] * 0.028316846592 * 86400 / (A [km2] * 1e6) * 1000
Monthly aggregation
    Sum of daily mm; a month is kept only if every day is observed, else NaN.
Output
    data/processed/Q_USGS.feather  (Date column + one column per gauge, mm/month)
    An existing file is backed up before writing.
"""

import glob
import io
import os
from datetime import datetime

import geopandas as gpd
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/bighome/hdagne1/Bayesian_DA_Budyko_modeling"
CAMELS_Q_DIR = os.path.join(PROJECT_ROOT, "data", "input_data", "usgs_streamflow")  # set if different
OUT_FILE = os.path.join(PROJECT_ROOT, "data", "processed", "Q_USGS.feather")

T0, T1 = "2000-01-01", "2014-12-31"
N_MONTHS = 180

BASIN_URL = ("https://www.hydroshare.org/resource/658c359b8c83494aac0f58145b1b04e6/"
             "data/contents/camels_attributes_v2.0.feather?download=1")
CFS_TO_M3S = 0.028316846592


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def load_attributes() -> pd.DataFrame:
    r = requests.get(BASIN_URL, timeout=120)
    r.raise_for_status()
    attrs = gpd.read_feather(io.BytesIO(r.content))
    if "gauge_id" not in attrs.columns:
        attrs = attrs.reset_index()
    attrs["gauge_id"] = attrs["gauge_id"].astype(str).str.zfill(8)
    attrs = attrs.set_index("gauge_id")
    if attrs["area_gages2"].isna().any() or (attrs["area_gages2"] <= 0).any():
        raise ValueError("Invalid area_gages2 values in CAMELS attributes.")
    print(f"Attributes: {len(attrs)} basins")
    return attrs


def read_daily_cfs(q_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(q_dir, "**", "*_streamflow_qc.txt"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No *_streamflow_qc.txt files under {q_dir}")

    days = pd.date_range(T0, T1, freq="D")
    series = {}
    for f in files:
        d = pd.read_csv(
            f, sep=r"\s+", header=None,
            names=["gauge_id", "year", "month", "day", "Q_cfs", "flag"],
            dtype={"gauge_id": str},
        )
        gid = d["gauge_id"].iloc[0].zfill(8)
        idx = pd.to_datetime(d[["year", "month", "day"]])
        q = pd.Series(d["Q_cfs"].to_numpy(dtype=float), index=idx)
        series[gid] = q.where(q >= 0).reindex(days)      # -999 -> NaN

    q_cfs = pd.DataFrame(series)
    print(f"Daily files: {len(files)}  |  daily table {q_cfs.shape}  |  "
          f"median missing-day fraction {q_cfs.isna().mean().median():.4f}")
    return q_cfs


def to_monthly_mm(q_cfs: pd.DataFrame, area_km2: pd.Series) -> pd.DataFrame:
    common = q_cfs.columns.intersection(area_km2.index)
    dropped = sorted(set(q_cfs.columns) - set(common))
    if dropped:
        print(f"No area for {len(dropped)} gauges, dropped: {dropped}")
    q_cfs = q_cfs[common]

    q_mm_day = q_cfs * CFS_TO_M3S * 86400.0 / (area_km2[common] * 1e6) * 1000.0

    monthly = q_mm_day.resample("MS")
    complete = monthly.count().eq(monthly.size(), axis=0)
    q_month = monthly.sum(min_count=1).where(complete)
    q_month.index.name = "Date"

    if len(q_month) != N_MONTHS:
        raise ValueError(f"Expected {N_MONTHS} months, got {len(q_month)}")
    return q_month, q_mm_day


def check(q_month: pd.DataFrame, q_mm_day: pd.DataFrame, attrs: pd.DataFrame) -> None:
    print(f"Monthly table: {q_month.shape} (months x basins), mm/month")
    print(f"Basins with no missing month: {int(q_month.notna().all().sum())}")
    print(f"Missing basin-months: {int(q_month.isna().sum().sum())}")
    print(f"Annual Q median over basins: {float((q_month.mean() * 12).median()):.1f} mm/yr")

    q_new = q_mm_day.loc["2000":"2009"].mean()
    q_cam = attrs["q_mean"].reindex(q_new.index)
    print(f"Mean daily Q vs CAMELS q_mean (1989-2009): "
          f"median ratio {float((q_new / q_cam).median()):.3f}, r = {float(q_new.corr(q_cam)):.3f}")


def save(q_month: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    if os.path.exists(OUT_FILE):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = OUT_FILE.replace(".feather", f"_backup_{stamp}.feather")
        os.rename(OUT_FILE, backup)
        print(f"Existing file backed up -> {backup}")
    q_month.reset_index().to_feather(OUT_FILE)
    print(f"Saved {q_month.shape} mm/month -> {OUT_FILE}")


def main() -> None:
    attrs = load_attributes()
    q_cfs = read_daily_cfs(CAMELS_Q_DIR)
    q_month, q_mm_day = to_monthly_mm(q_cfs, attrs["area_gages2"].astype(float))
    check(q_month, q_mm_day, attrs)
    save(q_month)


if __name__ == "__main__":
    main()