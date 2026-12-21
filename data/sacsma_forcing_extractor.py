"""
sacsma_forcing_extractor.py
Monthly P (RAIM = rain + snowmelt) and PET from CAMELS SAC-SMA model output, 2000-2014, mm/month.
"""
import glob
import os

import pandas as pd

ROOT = "/bighome/hdagne1/Bayesian_DA_Budyko_modeling"
SAC_DIR = os.path.join(ROOT, "data", "input_data", "CAMELS_SACSMA_daymet",
                       "model_output_daymet", "model_output", "flow_timeseries", "daymet")
OUT_DIR = os.path.join(ROOT, "data", "processed")
DAYS = pd.date_range("2000-01-01", "2014-12-31", freq="D")

raim, pet = {}, {}
for f in sorted(glob.glob(os.path.join(SAC_DIR, "*", "*_model_output.txt"))):
    name = os.path.basename(f)
    if name.startswith("._") or not name[:8].isdigit() or os.path.getsize(f) == 0:
        continue
    d = pd.read_csv(f, sep=r"\s+", usecols=["YR", "MNTH", "DY", "RAIM", "PET"])
    d.index = pd.to_datetime(dict(year=d["YR"], month=d["MNTH"], day=d["DY"]))
    gid = name[:8]
    raim.setdefault(gid, []).append(d["RAIM"].reindex(DAYS))
    pet.setdefault(gid, []).append(d["PET"].reindex(DAYS))


def to_monthly(runs):
    daily = pd.DataFrame({g: pd.concat(v, axis=1).mean(axis=1) for g, v in runs.items()}, index=DAYS)
    daily = daily.where(daily >= 0)
    m = daily.resample("MS")
    out = m.sum(min_count=1).where(m.count().eq(m.size(), axis=0))
    out.index.name = "Date"
    return out


P_m, PET_m = to_monthly(raim), to_monthly(pet)

for df, fname in [(P_m, "P_SACSMA.feather"), (PET_m, "PET_SACSMA.feather")]:
    df.reset_index().to_feather(os.path.join(OUT_DIR, fname))
    print(f"{fname}: {df.shape} | annual median {(df.mean() * 12).median():.1f} mm/yr | "
          f"NaN months {int(df.isna().sum().sum())}")