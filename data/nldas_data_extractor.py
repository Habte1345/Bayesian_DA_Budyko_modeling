# nldas_data_extractor.py
"""
Monthly basin-averaged NLDAS-2 forcing for CAMELS basins.

Data    : NLDAS_FORA0125_M, version 2.0 (NASA GES DISC), Xia et al. (2012)
          Rainf   = total precipitation, monthly accumulation  [kg m-2 = mm/month]
          PotEvap = potential evaporation (modified Penman, Mahrt & Ek 1984),
                    monthly accumulation                       [kg m-2 = mm/month]
Method  : exact area-weighted basin averages over CAMELS basin polygons
          (area-averaged mapping as in Newman et al., 2015)
Basins  : CAMELS attributes v2.0 geofeather with basin polygons (HydroShare 658c359b8c83494aac0f58145b1b04e6)
Period  : 2000-01 to 2014-12 (180 months)
Output  : data/processed/Rainf.feather, data/processed/PotEvap.feather
          (column "Date" + one column per 8-digit gauge_id, mm/month)
Existing files with the same names are copied to data/processed/_backup_<timestamp>/.
"""

import os
import re
import io
import requests
from glob import glob
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import earthaccess
from shapely.geometry import box
from shapely.ops import unary_union
import shapely

# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

T0, T1 = "2000-01-01", "2014-12-31"
N_MONTHS = 180

DL_DIR = os.path.join(PROJECT_ROOT, "data", "input_data", "NLDAS_FORA0125_M_2.0")
BASIN_URL = ("https://www.hydroshare.org/resource/658c359b8c83494aac0f58145b1b04e6/"
             "data/contents/camels_attributes_v2.0.feather")   # CAMELS attributes + basin polygons
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# NLDAS variable -> output file name
OUTPUTS = {
    "Rainf": "Rainf.feather",
    "PotEvap": "PotEvap.feather",
}

EQUAL_AREA_CRS = "EPSG:5070"   # CONUS Albers equal area


# ---------------------------------------------------------------------
# 1. DOWNLOAD NLDAS_FORA0125_M v2.0
# ---------------------------------------------------------------------
def local_files() -> list:
    """Return local NLDAS_FORA0125_M v2.0 files for T0..T1 (file names: NLDAS_FORA0125_M.AYYYYMM.020.nc)."""
    y0, y1 = int(T0[:4]), int(T1[:4])
    files = []
    for f in sorted(glob(os.path.join(DL_DIR, "NLDAS_FORA0125_M.A*.nc"))):
        m = re.search(r"\.A(\d{4})(\d{2})\.", os.path.basename(f))
        if m and y0 <= int(m.group(1)) <= y1:
            files.append(f)
    return files


def download_nldas_fora_monthly() -> list:
    files = local_files()
    if len(files) == N_MONTHS:
        print(f"Using {len(files)} local files in {DL_DIR}")
        return files
    print(f"Found {len(files)} of {N_MONTHS} local files; downloading from GES DISC")
    earthaccess.login()
    res = earthaccess.search_data(
        short_name="NLDAS_FORA0125_M",
        version="2.0",
        temporal=(T0, T1),
    )
    if len(res) != N_MONTHS:
        raise RuntimeError(f"Expected {N_MONTHS} granules, found {len(res)}")
    os.makedirs(DL_DIR, exist_ok=True)
    files = earthaccess.download(res, local_path=DL_DIR)
    return sorted(str(f) for f in files)


# ---------------------------------------------------------------------
# 2. OPEN AND CHECK
# ---------------------------------------------------------------------
def open_forcing(files: list) -> xr.Dataset:
    ds = xr.open_mfdataset(files, combine="by_coords")[list(OUTPUTS)]
    ds = ds.sel(time=slice(T0, T1)).load()

    if ds.sizes["time"] != N_MONTHS:
        raise RuntimeError(f"Expected {N_MONTHS} months, found {ds.sizes['time']}")
    for v in OUTPUTS:
        units = str(ds[v].attrs.get("units", ""))
        print(f"{v}: dims={ds[v].dims}, units='{units}', long_name='{ds[v].attrs.get('long_name')}'")
        if ds[v].dims != ("time", "lat", "lon"):
            raise RuntimeError(f"{v}: unexpected dims {ds[v].dims}")
        if units.replace(" ", "") not in ("kgm-2", "kg/m^2", "kgm^-2"):
            raise RuntimeError(f"{v}: unexpected units '{units}'")
        vmin = float(ds[v].min())
        if vmin <= -9000.0:
            raise RuntimeError(f"{v}: undecoded fill values present (min={vmin})")
        nneg = int((ds[v] < 0).sum())
        print(f"{v}: min={vmin:.3f}, max={float(ds[v].max()):.3f}, "
              f"negative grid values={nneg} of {int(ds[v].notnull().sum())}")
    return ds


# ---------------------------------------------------------------------
# 3. BASIN POLYGONS
# ---------------------------------------------------------------------
def polygonal(geom):
    """Repair an invalid polygon with shapely.make_valid and keep only its polygonal parts."""
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        parts = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        return unary_union(parts) if parts else geom
    return geom


# ---------------------------------------------------------------------
# 3b. LOAD BASINS
# ---------------------------------------------------------------------
def load_basins():
    """CAMELS basin polygons from the CAMELS attributes geofeather on HydroShare."""
    r = requests.get(BASIN_URL, timeout=120)
    r.raise_for_status()
    b = gpd.read_feather(io.BytesIO(r.content))
    if b.crs is None:
        raise RuntimeError("Basin geofeather has no CRS")
    print(f"Basins source: {BASIN_URL}")
    print(f"CRS: {b.crs.to_string()}  rows: {len(b)}  index name: {b.index.name}  first ids: {b.index[:3].tolist()}")

    if "gauge_id" in b.columns:
        ids = b["gauge_id"]
    else:
        ids = pd.Series(b.index, index=b.index)
    b = b[["geometry"]].copy()
    b["gauge_id"] = (ids.astype(str).str.strip()
                     .str.replace(r"\.0$", "", regex=True).str.zfill(8)).values

    n_invalid = int((~b.geometry.is_valid).sum())
    print(f"Raw geometry types: {b.geom_type.value_counts(dropna=False).to_dict()}  invalid: {n_invalid}")
    b["geometry"] = b.geometry.apply(polygonal)          # repair before any union
    if not b["gauge_id"].is_unique:
        b = b.dissolve(by="gauge_id")
        b["geometry"] = b.geometry.apply(polygonal)
    else:
        b = b.set_index("gauge_id")
    b = b.to_crs("EPSG:4326")
    b_ea = b.to_crs(EQUAL_AREA_CRS)
    if not b.index.is_unique:
        raise RuntimeError("Duplicate gauge_id after dissolve")
    gtypes = b.geom_type.value_counts().to_dict()
    area_km2 = b_ea.geometry.area / 1e6
    print(f"Basins: {len(b)}  geometry types: {gtypes}")
    print(f"Basin area (km2): min={area_km2.min():.1f}, median={area_km2.median():.1f}, max={area_km2.max():.1f}")
    bad = b.index[~b.geom_type.isin(["Polygon", "MultiPolygon"]) | (area_km2 <= 0) | b.geometry.is_empty]
    if len(bad):
        raise RuntimeError(f"{len(bad)} basins are not valid polygons (e.g. {list(bad[:5])}). "
                           f"Source: {BASIN_URL}")
    return b, b_ea


# ---------------------------------------------------------------------
# 4. EXACT AREA WEIGHTS
# ---------------------------------------------------------------------
def compute_weights(ds: xr.Dataset, basins, basins_ea) -> dict:
    lat = ds.lat.values.astype("float64")
    lon = ds.lon.values.astype("float64")
    dlat = float(np.diff(lat).mean())
    dlon = float(np.diff(lon).mean())

    W = {}
    for gid in basins.index:
        g = basins.geometry.loc[gid]
        g_ea = basins_ea.geometry.loc[gid]
        minx, miny, maxx, maxy = map(float, g.bounds)
        ii = np.where((lat + dlat / 2 > miny) & (lat - dlat / 2 < maxy))[0]
        jj = np.where((lon + dlon / 2 > minx) & (lon - dlon / 2 < maxx))[0]
        I, J = np.meshgrid(ii, jj, indexing="ij")
        I, J = I.ravel(), J.ravel()
        cells = gpd.GeoSeries(
            [box(lon[j] - dlon / 2, lat[i] - dlat / 2, lon[j] + dlon / 2, lat[i] + dlat / 2)
             for i, j in zip(I, J)],
            crs="EPSG:4326",
        ).to_crs(EQUAL_AREA_CRS)
        a = cells.intersection(g_ea).area.values
        k = a > 0
        W[gid] = (I[k], J[k], a[k], g_ea.area)

    cov = pd.Series({g: w[2].sum() / w[3] for g, w in W.items()})
    print("Grid coverage of basin area:")
    print(cov.describe().round(4))
    return W


# ---------------------------------------------------------------------
# 5. AREA-WEIGHTED BASIN MEANS
# ---------------------------------------------------------------------
def basin_mean(ds: xr.Dataset, var: str, W: dict) -> pd.DataFrame:
    arr = ds[var].values
    out = {}
    for gid, (I, J, a, _) in W.items():
        v = arr[:, I, J]
        ok = np.isfinite(v)
        out[gid] = np.where(ok, v, 0.0).dot(a) / (ok * a).sum(axis=1)
    idx = pd.to_datetime(ds.time.values).to_period("M").to_timestamp()
    df = pd.DataFrame(out, index=idx)
    df.index.name = "Date"
    return df


# ---------------------------------------------------------------------
# 6. CHECKS, BACKUP, SAVE
# ---------------------------------------------------------------------
def check(results: dict) -> None:
    P, PET = results["Rainf"], results["PotEvap"]
    for name, df in results.items():
        if df.shape[0] != N_MONTHS:
            raise RuntimeError(f"{name}: {df.shape[0]} months")
        if df.isna().any().any():
            raise RuntimeError(f"{name}: NaNs in {df.columns[df.isna().any()].tolist()[:10]}")
        neg = df < 0
        if neg.any().any():
            print(f"{name}: {int(neg.sum().sum())} negative basin-months in "
                  f"{int(neg.any().sum())} basins, min={float(df.min().min()):.3f} mm/month (kept as is)")
    ann_P = P.resample("YS").sum().mean()
    ann_PET = PET.resample("YS").sum().mean()
    print("Mean annual P (mm/yr):");   print(ann_P.describe().round(1))
    print("Mean annual PET (mm/yr):"); print(ann_PET.describe().round(1))
    print("Aridity PET/P:");           print((ann_PET / ann_P).describe().round(3))


def save(results: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    bak = os.path.join(OUT_DIR, "_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    for var, fname in OUTPUTS.items():
        src = os.path.join(OUT_DIR, fname)
        if os.path.exists(src):
            os.makedirs(bak, exist_ok=True)
            shutil.copy2(src, os.path.join(bak, fname))
            print(f"Backed up {fname} -> {bak}")
    for var, fname in OUTPUTS.items():
        df = results[var].copy()
        df.columns = df.columns.astype(str)
        df.reset_index().to_feather(os.path.join(OUT_DIR, fname))
        print(f"Saved {var} -> {os.path.join(OUT_DIR, fname)}  shape={df.shape}  units=mm/month")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main() -> None:
    files = download_nldas_fora_monthly()
    ds = open_forcing(files)
    basins, basins_ea = load_basins()
    W = compute_weights(ds, basins, basins_ea)
    results = {v: basin_mean(ds, v, W) for v in OUTPUTS}
    check(results)
    save(results)


if __name__ == "__main__":
    main()
    main()











# # data_processor.py
# import os
# import io
# import numpy as np
# import pandas as pd
# import xarray as xr
# import geopandas as gpd
# import rioxarray
# import requests

# from glob import glob
# from tqdm import tqdm
# from shapely.geometry import mapping
# from rioxarray.exceptions import NoDataInBounds
# from typing import Tuple, List

# # ---------------------------------------------------------------------
# # PROJECT SETUP
# # ---------------------------------------------------------------------
# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# # Paths
# NLDAS_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "input_data", "NLDAS_NOAH0125_M_002_1994_2023")
# BASE_FOLDER_STREAMFLOW = os.path.join(PROJECT_ROOT, "data", "input_data", "usgs_streamflow")
# NDVI_PATH = os.path.join(
#     PROJECT_ROOT,
#     "data", "input_data",
#     "NDVI",
#     "MOD13A2_NDVI_monthly_2000_2018_CAMELS.csv"
# )
# EXTRACTED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")

# # Constants
# TIME_SLICE = slice("2000-01-01", "2014-12-31")
# N_TOP_BASINS = 670
# MISSING_DATA_THRESHOLD = 0.05

# # ---------------------------------------------------------------------
# # STREAMFLOW UTILITIES
# # ---------------------------------------------------------------------
# def read_streamflow_file(file_path):
#     try:
#         df = pd.read_csv(
#             file_path,
#             sep=r"\s+",
#             header=None,
#             names=["gaugeid", "year", "month", "day", "streamflow", "flag"],
#         )
#         df["date"] = pd.to_datetime(df[["year", "month", "day"]])
#         df = df[(df["streamflow"] >= 0) & (df["streamflow"] != -999.00)]
#         return df[["gaugeid", "date", "streamflow"]]
#     except Exception:
#         return None


# def import_streamflow_data(base_folder):
#     if not os.path.exists(base_folder):
#         return pd.DataFrame()

#     all_data = []

#     for folder in range(1, 19):
#         folder_path = os.path.join(base_folder, f"{folder:02}")
#         if not os.path.exists(folder_path):
#             continue

#         file_paths = glob(os.path.join(folder_path, "*_streamflow_qc.txt"))
#         for file_path in file_paths:
#             df = read_streamflow_file(file_path)
#             if df is None:
#                 continue

#             gauge_id = os.path.basename(file_path).split("_")[0]
#             df["gaugeid"] = gauge_id
#             df["month"] = df["date"].dt.to_period("M")

#             monthly = (
#                 df.groupby(["gaugeid", "month"]).streamflow.mean().reset_index()
#             )
#             monthly = monthly.pivot(
#                 index="month", columns="gaugeid", values="streamflow"
#             )
#             all_data.append(monthly)

#     if not all_data:
#         return pd.DataFrame()

#     out = pd.concat(all_data, axis=1)
#     out = out.loc[:, ~out.columns.duplicated()].sort_index()

#     if "month" in out.index.names:
#         out.index = out.index.to_timestamp()

#     return out


# # ---------------------------------------------------------------------
# # NLDAS EXTRACTION WITH CACHING
# # ---------------------------------------------------------------------
# def extract_or_load_nldas_data(
#     attrs_large: gpd.GeoDataFrame,
#     BASIN_IDS: List[str],
#     time_slice: slice,
# ) -> Tuple[pd.DataFrame, ...]:

#     VARS_TO_CACHE = [
#         "Rainf", "Evap", "Qsb", "Q_nldas_mm_monthly",
#         "RootMoist", "SoilM_0_200cm", "PotEvap", "AvgSurfT"
#     ]

#     # ---- Try loading cached ----
#     if os.path.exists(EXTRACTED_DATA_PATH):
#         try:
#             print(f"Loading cached NLDAS data from {EXTRACTED_DATA_PATH}...")
#             cached = pd.read_feather(EXTRACTED_DATA_PATH).set_index("time")
#             dfs = {}

#             for var_name in VARS_TO_CACHE:
#                 cols = [c for c in cached.columns if c.startswith(var_name + "_")]

#                 if not cols:
#                     if var_name == "AvgSurfT":
#                         continue
#                     raise KeyError(f"Missing {var_name} in cached data.")

#                 df_var = cached[cols]
#                 df_var.columns = [c.split("_")[-1] for c in cols]

#                 dfs[var_name] = df_var.loc[
#                     time_slice.start : time_slice.stop, BASIN_IDS
#                 ]

#             return (
#                 dfs["Rainf"], dfs["PotEvap"], dfs["Evap"], dfs["Qsb"],
#                 dfs["Q_nldas_mm_monthly"], dfs["RootMoist"], dfs["SoilM_0_200cm"]
#             )

#         except Exception as e:
#             print(f"Cache error ({e}). Re-extracting...")
#             try: os.remove(EXTRACTED_DATA_PATH)
#             except: pass

#     # ---- Extract from NetCDF ----
#     print(f"Loading NLDAS NetCDF from {NLDAS_DATA_DIR}...")
#     nc_files = glob(os.path.join(NLDAS_DATA_DIR, "*.nc"))
#     if not nc_files:
#         raise FileNotFoundError(f"No .nc files found: {NLDAS_DATA_DIR}")

#     Flux = xr.open_mfdataset(
#         nc_files,
#         concat_dim="time",
#         combine="nested",
#         coords="minimal",
#         compat="override",
#         parallel=True,
#     )
#     Flux = Flux.rio.write_crs("EPSG:4326", inplace=True)

#     vars_to_extract = [
#         "Evap", "Rainf", "PotEvap", "Streamflow",
#         "Qsb", "RootMoist", "SoilM_0_200cm", "AvgSurfT"
#     ]

#     dfs = {}

#     for var_name in vars_to_extract:
#         var_da = Flux[var_name].sel(time=time_slice)
#         data_dict = {}

#         for basin_id, row in tqdm(
#             attrs_large.iterrows(),
#             total=len(attrs_large),
#             desc=f"NLDAS-{var_name}"
#         ):
#             geom = [mapping(row["geometry"])]

#             try:
#                 clipped = var_da.rio.clip(geom, attrs_large.crs, drop=True)
#                 mean_val = clipped.mean(dim=["lat", "lon"], skipna=True)
#                 data_dict[basin_id] = mean_val.to_pandas()
#             except NoDataInBounds:
#                 continue

#         df = pd.DataFrame(data_dict, index=var_da.time.values)
#         dfs[var_name] = df.reindex(BASIN_IDS, axis=1).sort_index()

#     # -----------------------------------------------------------------
#     # POTEVAP W/m² → mm/month (temperature dependent)
#     # -----------------------------------------------------------------
#     print("Converting PotEvap (W/m² → mm/month)...")

#     time_index = dfs["PotEvap"].index
#     seconds_month = time_index.to_series().apply(
#         lambda t: pd.Period(t, freq="M").days_in_month * 86400
#     ).values

#     T_c = dfs["AvgSurfT"] - 273.15
#     Lv = (2.501 - 0.00236 * T_c) * 1e6

#     conversion = pd.DataFrame(
#         seconds_month[:, None] / Lv.values,
#         index=Lv.index,
#         columns=Lv.columns,
#     )

#     PET_mm = dfs["PotEvap"] * conversion
#     PET_mm = PET_mm.clip(lower=0.0)
#     dfs["PotEvap"] = PET_mm

#     # -----------------------------------------------------------------
#     # STREAMFLOW m³/s → mm/month
#     # -----------------------------------------------------------------
#     Q_nldas = dfs["Streamflow"].copy()
#     for basin in Q_nldas.columns:
#         area_m2 = attrs_large.loc[basin, "area_gages2"] * 1e6
#         days = Q_nldas.index.days_in_month.values

#         Q_nldas[basin] = (
#             Q_nldas[basin].values * 86400 * days * 1000 / area_m2
#         )

#     dfs["Q_nldas_mm_monthly"] = Q_nldas

#     # -----------------------------------------------------------------
#     # CACHE OUTPUT
#     # -----------------------------------------------------------------
#     CACHE_DIR = EXTRACTED_DATA_PATH
#     os.makedirs(CACHE_DIR, exist_ok=True)

#     for var_name, df in dfs.items():
#         if var_name not in VARS_TO_CACHE:
#             continue
#         if var_name == "AvgSurfT":
#             continue

#         out_path = os.path.join(CACHE_DIR, f"{var_name}.feather")
#         df.reset_index(names=["time"]).to_feather(out_path)
#         print(f"Saved {var_name} → {out_path}")

#     return (
#         dfs["Rainf"], dfs["PotEvap"], dfs["Evap"], dfs["Qsb"],
#         dfs["Q_nldas_mm_monthly"], dfs["RootMoist"], dfs["SoilM_0_200cm"]
#     )


# # ---------------------------------------------------------------------
# # MAIN LOADER
# # ---------------------------------------------------------------------
# def load_and_prepare_data() -> Tuple[pd.DataFrame, ...]:
#     print("Loading CAMELS attributes and streamflow...")

#     # ---- Load CAMELS Attributes ----
#     try:
#         url = (
#             "https://www.hydroshare.org/resource/"
#             "658c359b8c83494aac0f58145b1b04e6/data/contents/"
#             "camels_attributes_v2.0.feather"
#         )
#         r = requests.get(url)
#         attrs = gpd.read_feather(io.BytesIO(r.content)).reset_index(drop=False)
#         attrs["geometry_points"] = attrs["geometry"].centroid
#         attrs = attrs.set_geometry("geometry_points")
#     except Exception as e:
#         print(f"Error loading CAMELS attributes: {e}")
#         return (None,) * 11

#     # ---- Load USGS Streamflow ----
#     streamflow_data = import_streamflow_data(BASE_FOLDER_STREAMFLOW)
#     if streamflow_data.empty:
#         print("Streamflow data missing.")
#         return (None,) * 11

#     streamflow_data = streamflow_data.loc["1984":"2014"]
#     valid_cols = streamflow_data.columns[
#         streamflow_data.isna().mean() <= MISSING_DATA_THRESHOLD
#     ]
#     streamflow_data = streamflow_data[valid_cols].interpolate().ffill().bfill()

#     attrs["gauge_id"] = attrs["gauge_id"].astype(str).str.zfill(8)
#     attrs.set_index("gauge_id", inplace=True)
#     streamflow_data.columns = streamflow_data.columns.astype(str).str.zfill(8)

#     area_km2 = attrs["area_gages2"].loc[streamflow_data.columns]

#     # ---- Convert USGS ft³/s → mm/month ----
#     Q_USGS = pd.DataFrame(index=streamflow_data.index, columns=streamflow_data.columns)
#     days = streamflow_data.index.days_in_month.values

#     for col in streamflow_data.columns:
#         area_m2 = area_km2[col] * 1e6

#         Q_USGS[col] = (
#             streamflow_data[col].values
#             * 0.028316846 * 86400 * days * 1000 / area_m2
#         )

#     CACHE_DIR = EXTRACTED_DATA_PATH
#     os.makedirs(CACHE_DIR, exist_ok=True)
#     Q_USGS.reset_index(names=["time"]).to_feather(
#         os.path.join(CACHE_DIR, "Q_USGS.feather")
#     )

#     # ---- Load NDVI ----
#     print(f"Loading NDVI from {NDVI_PATH}...")
#     try:
#         NDVI = pd.read_csv(NDVI_PATH).set_index("month")
#     except FileNotFoundError:
#         print("NDVI missing.")
#         return (None,) * 11

#     NDVI.replace(-9999, np.nan, inplace=True)
#     NDVI.drop(
#         columns=[c for c in NDVI.columns if NDVI[c].isna().mean() > MISSING_DATA_THRESHOLD],
#         inplace=True,
#     )
#     NDVI = NDVI.apply(lambda x: x.fillna(x.mean()))
#     NDVI.index = pd.PeriodIndex(NDVI.index, freq="M").to_timestamp()

#     # ---- Select Top Basins ----
#     common = list(set(attrs.index) & set(Q_USGS.columns))
#     attrs_large = (
#         attrs.loc[common].sort_values("area_gages2", ascending=False).head(N_TOP_BASINS)
#     )
#     BASIN_IDS = attrs_large.index.tolist()
#     attrs_large = attrs_large.to_crs("EPSG:4326")

#     print(f"Extracting NLDAS for {len(BASIN_IDS)} basins...")

#     try:
#         Rainf, PotEvap, Evap, Qsb, Q_nldas, RootMoist, SoilM = extract_or_load_nldas_data(
#             attrs_large, BASIN_IDS, TIME_SLICE
#         )
#     except Exception as e:
#         print(f"NLDAS extraction failed: {e}")
#         return (None,) * 11

#     # ---- Align ----
#     Q_USGS = Q_USGS.loc[TIME_SLICE.start:TIME_SLICE.stop, BASIN_IDS]
#     NDVI = NDVI.loc[TIME_SLICE.start:TIME_SLICE.stop, BASIN_IDS]

#     NDVI_norm = (NDVI - NDVI.min()) / (NDVI.max() - NDVI.min())
#     M_df = (NDVI_norm - NDVI_norm.min().min()) / (
#         NDVI_norm.max().max() - NDVI_norm.min().min()
#     )

#     slope = attrs_large["slope_mean"]
#     Slope_df = pd.DataFrame(
#         {b: slope.loc[b] for b in BASIN_IDS}, index=Rainf.index
#     )

#     S_init_df = RootMoist.iloc[[0]]
#     G_init_df = SoilM.iloc[[0]]

#     return (
#         Rainf, PotEvap, Evap, Qsb, M_df, Slope_df,
#         Q_nldas, Q_USGS, S_init_df, G_init_df, SoilM
#     )


# # ---------------------------------------------------------------------
# # MAIN EXECUTION
# # ---------------------------------------------------------------------
# if __name__ == "__main__":
#     print("Starting data loading...")

#     try:
#         results = load_and_prepare_data()

#         if (
#             all(df is not None for df in results)
#             and results[7] is not None
#             and not results[7].empty
#         ):
#             print(f"✔ Data loaded for {len(results[7].columns)} basins.")
#             print(
#                 f"   Time range: {results[7].index.min().strftime('%Y-%m')} "
#                 f"→ {results[7].index.max().strftime('%Y-%m')}"
#             )
#             print("   Ready to run calibration.py.")
#         else:
#             print("✗ Data loading failed.")
#     except Exception as e:
#         print(f"Unexpected error: {e}")

