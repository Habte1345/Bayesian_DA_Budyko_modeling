"""
Figure_4_mechanism.py  — six panels
Row 1: (a) CV ridge plot  (b) Water-balance closure  (c) Budyko KGE vs DA KGE scatter
Row 2: (d)(e)(f) Correlation of basin-mean fluxes — Base, Budyko, DA  + shared colorbar

Current runs (scripts/run_simulation.py), basin-level, mm/month, 2001–2014 (2000 = warm-up):
  BASE_MODEL/results_BASE_<gid>.feather        P, PET, ET_base, Q_obs, Q_base, Qb, S, G, dS, mass_residual
  BUDYKO_MODEL/results_BUDYKO_<gid>.feather    P, PET, ET_budyko, Q_obs, Q_budyko, Qb, S, G, dS, mass_residual
  BUDYKO_DA/results_BUDYKO_DA_<gid>.feather    P, PET, ET_da, Q_obs, Q_da, Qb_da, S_a, G_a, dS_forecast,
                                               mass_residual_forecast (ensemble means)
Seasonal Horton Index lambda: SCE_HI_params/HI_lambda_calibrated_SACSMA_seasonal.json
  {gauge_id: {DJF, MAM, JJA, SON}} (replaces the dynamic and MLR omega of the earlier version).

Panel (c): x = Budyko KGE, y = DA KGE (KGE-2012, 2001–2014)
           marker shape = CAMELS dominant land cover (as in Figure 2)
           marker color = basin-mean seasonal lambda (mean of DJF, MAM, JJA, SON)
"""

import os, io, glob, json
import requests
import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
import matplotlib.cm as cm
import matplotlib.colors as mcolors

font_prop = FontProperties(family="Times New Roman")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"]   = 14

ROOT       = "/bighome/hdagne1/Bayesian_DA_Budyko_modeling"
SIM        = os.path.join(ROOT,"Simulation_results","Simulation_with_BASIN_CALIB_PARAMS")
LAMBDA_PATH = os.path.join(ROOT,"SCE_HI_params","HI_lambda_calibrated_SACSMA_seasonal.json")
ATTR_CSV    = os.path.join(ROOT,"data","attrs_SFET_geo_KGE.csv")      # short land-cover names
CAMELS_ATTR_URL = ("https://www.hydroshare.org/resource/658c359b8c83494aac0f58145b1b04e6/"
                   "data/contents/camels_attributes_v2.0.feather?download=1")
T0, T1 = "2001-01-01", "2014-12-31"                                     # 2000 = warm-up
DIR_BASE   = os.path.join(SIM,"BASE_MODEL")
DIR_BUDYKO = os.path.join(SIM,"BUDYKO_MODEL")
DIR_DA     = os.path.join(SIM,"BUDYKO_DA")

SCEN_COLORS = {"Base":"#1528D8","Budyko":"#f30af3","DA":"darkgreen"}
SCEN_ORDER  = ["Base","Budyko","DA"]

FS       = 18
FS_TITLE = 16
FS_TICK  = 16
FS_ANNOT = 16

# ── Dominant land cover (CAMELS attributes), same classes as Figure 2 ────
VEG_LABELS = ["GL","WS + SL","CL/NVM","MF","DBF","EF"]
VEG_MARKERS= {"GL":"o","WS + SL":"s","CL/NVM":"D","MF":"^","DBF":"P","EF":"*"}
SEASONS    = ["DJF","MAM","JJA","SON"]

def load_land_cover():
    r = requests.get(CAMELS_ATTR_URL, timeout=120); r.raise_for_status()
    camels = gpd.read_feather(io.BytesIO(r.content))
    if "gauge_id" not in camels.columns: camels = camels.reset_index()
    camels["gid"] = camels["gauge_id"].astype(str).str.zfill(8)
    csv = pd.read_csv(ATTR_CSV, usecols=["dom_land_cover","dom_land_cover_short"], dtype=str)
    pairs = csv.dropna().apply(lambda c: c.str.strip()).drop_duplicates()
    short = dict(zip(pairs["dom_land_cover"], pairs["dom_land_cover_short"]))
    return camels.set_index("gid")["dom_land_cover"].astype(str).str.strip().map(short)

def load_seasonal_lambda():
    with open(LAMBDA_PATH) as f: raw = json.load(f)
    return pd.DataFrame({str(k).zfill(8): v for k, v in raw.items()}).T[SEASONS].astype(float)

def read_eval(fp):
    """Result file limited to the evaluation period (2001–2014)."""
    df = pd.read_feather(fp)
    df["time"] = pd.to_datetime(df["time"])
    return df[(df["time"] >= T0) & (df["time"] <= T1)].reset_index(drop=True)

def ls(d, pat):   return sorted(glob.glob(os.path.join(d, pat)))
def bid(fp, pfx): return os.path.basename(fp).replace(".feather","").replace(pfx,"")

def safe_arr(col):
    if isinstance(col, np.ndarray): return col.astype(float)
    return pd.to_numeric(col, errors="coerce").values.astype(float)

def bm(col):
    v = safe_arr(col); v = v[np.isfinite(v)]
    return float(np.nanmean(v)) if v.size > 0 else np.nan

def kge_score(o, s):
    """KGE-2012 (Kling et al., 2012), as in scripts/calibration.py."""
    o = safe_arr(o); s = safe_arr(s)
    mask = np.isfinite(o) & np.isfinite(s)
    if mask.sum() < 24: return np.nan
    o, s = o[mask], s[mask]
    if o.mean() <= 0 or s.mean() <= 0 or o.std() == 0 or s.std() == 0: return np.nan
    r = np.corrcoef(o, s)[0,1]
    g = (s.std()/s.mean())/(o.std()/o.mean())
    b = s.mean()/o.mean()
    return float(1-np.sqrt((r-1)**2+(g-1)**2+(b-1)**2))

def cv_of(col):
    v = safe_arr(col); v = v[np.isfinite(v)]
    if v.size == 0: return np.nan
    m = np.nanmean(v); s = np.nanstd(v, ddof=1)
    return np.nan if (not np.isfinite(m) or m==0) else float(s/abs(m))

# ════════════════════════════════════════════════════════════════════════
# PANEL (b) — Water-balance closure, mean |P - ET - Q - dS| per basin (2001–2014)
#   from the mass-residual columns written by the runs
# ════════════════════════════════════════════════════════════════════════
WB_CFG = {
    "Base":   (DIR_BASE,   "results_BASE_",      "mass_residual"),
    "Budyko": (DIR_BUDYKO, "results_BUDYKO_",    "mass_residual"),
    "DA":     (DIR_DA,     "results_BUDYKO_DA_", "mass_residual_forecast"),
}

def compute_wb():
    out = {}
    for sc,(d,pf,col) in WB_CFG.items():
        res = []
        for fp in ls(d, f"{pf}*.feather"):
            try:
                df = read_eval(fp)
                if col not in df.columns: continue
                r = safe_arr(df[col])
                r = r[np.isfinite(r)]
                if r.size: res.append(float(np.mean(np.abs(r))))
            except: pass
        out[sc] = np.array(res)
        print(f"  WB {sc}: {len(res)} basins, median {np.nanmedian(out[sc]):.2e}, "
              f"max {np.nanmax(out[sc]):.2e} mm/month")
    return out

def plot_wb(ax, wb):
    SCALE = 1e14                       # residuals are rounding error (~1e-14 mm/month)
    bp = ax.boxplot([wb[s] * SCALE for s in SCEN_ORDER],
                    positions=[1,2,3], widths=0.5,
                    patch_artist=True, showfliers=False)
    for patch,s in zip(bp["boxes"],SCEN_ORDER):
        patch.set_facecolor(SCEN_COLORS[s]); patch.set_alpha(0.65)
    for med in bp["medians"]: med.set(color="black", linewidth=2)
    for i,s in enumerate(SCEN_ORDER):
        m = float(np.nanmedian(wb[s])) * SCALE
        ax.text(i+1, m, f"{m:.1f}", ha="center", va="bottom",
                fontsize=FS_ANNOT+1, fontweight="bold")
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(SCEN_ORDER, fontsize=FS_TICK)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel(r"|P − ET − Q − ΔS| [10$^{-14}$ mm/month]", fontsize=16)
    ax.set_title("(b)", loc="left",
                 fontweight="bold", fontsize=FS_TITLE)
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)


# ════════════════════════════════════════════════════════════════════════
# PANEL (b) — Ridge plot CV
# ════════════════════════════════════════════════════════════════════════
# variable key -> (run folder key, column)
CV_SOURCES = {
    "Q_obs":     ("Base",   "Q_obs"),
    "Q_base":    ("Base",   "Q_base"),    "Q_budyko":  ("Budyko", "Q_budyko"),  "Q_da":  ("DA", "Q_da"),
    "ET_base":   ("Base",   "ET_base"),   "ET_budyko": ("Budyko", "ET_budyko"), "ET_da": ("DA", "ET_da"),
    "Qb_base":   ("Base",   "Qb"),        "Qb_budyko": ("Budyko", "Qb"),        "Qb_da": ("DA", "Qb_da"),
    "S_base":    ("Base",   "S"),         "S_budyko":  ("Budyko", "S"),         "S_da":  ("DA", "S_a"),
    "G_base":    ("Base",   "G"),         "G_budyko":  ("Budyko", "G"),         "G_da":  ("DA", "G_a"),
}
VARIABLE_ORDER = ["Q_obs","lam_seasonal",
                  "Q_base","Q_budyko","Q_da",
                  "ET_base","ET_budyko","ET_da",
                  "Qb_base","Qb_budyko","Qb_da",
                  "S_base","S_budyko","S_da",
                  "G_base","G_budyko","G_da"]
TARGET_COLS = VARIABLE_ORDER
VAR_LABEL = {
    "Q_obs": "Q (Obs)", "lam_seasonal": r"$\lambda$ (seasonal)",
    "Q_base": "Q (Base)",   "Q_budyko": "Q (Budyko)",   "Q_da": "Q (DA)",
    "ET_base": "ET (Base)", "ET_budyko": "ET (Budyko)", "ET_da": "ET (DA)",
    "Qb_base": r"Q$_b$ (Base)", "Qb_budyko": r"Q$_b$ (Budyko)", "Qb_da": r"Q$_b$ (DA)",
    "S_base": "S (Base)",   "S_budyko": "S (Budyko)",   "S_da": "S (DA)",
    "G_base": "G (Base)",   "G_budyko": "G (Budyko)",   "G_da": "G (DA)",
}
CV_DIRS = {"Base": (DIR_BASE, "results_BASE_"), "Budyko": (DIR_BUDYKO, "results_BUDYKO_"),
           "DA": (DIR_DA, "results_BUDYKO_DA_")}

def build_cv_data(lam_s):
    cv_list = {}
    for run,(d,pfx) in CV_DIRS.items():
        for fp in ls(d, f"{pfx}*.feather"):
            basin = bid(fp, pfx)
            try: df = read_eval(fp)
            except: continue
            cvs = cv_list.get(basin, {})
            for key,(r,col) in CV_SOURCES.items():
                if r == run and col in df.columns:
                    v = safe_arr(df[col])
                    if col == "Q_obs": v = v[v > -10]
                    cvs[key] = cv_of(v)
            cv_list[basin] = cvs

    # seasonal lambda: CV over the four seasons of each basin
    for basin in cv_list:
        if basin in lam_s.index:
            cv_list[basin]["lam_seasonal"] = cv_of(lam_s.loc[basin].to_numpy())

    cv_df = pd.DataFrame.from_dict(cv_list, orient="index")
    cv_df.index.name = "basin"
    for c in TARGET_COLS:
        if c not in cv_df.columns: cv_df[c] = np.nan
    cv_df = cv_df[TARGET_COLS]

    cv_long = cv_df.reset_index().melt(id_vars="basin",
                var_name="variable", value_name="cv")
    cv_long["cv"] = pd.to_numeric(cv_long["cv"], errors="coerce")
    levels = list(reversed(VARIABLE_ORDER))
    cv_long["variable"] = pd.Categorical(cv_long["variable"],
                           categories=levels, ordered=True)
    return cv_long.sort_values("variable"), levels

def plot_ridge(ax, cv_long, levels):
    stats = (cv_long.groupby("variable", observed=True)["cv"]
             .agg(mean_cv="mean",
                  var_cv=lambda x: np.nanvar(x, ddof=1)).reset_index())
    stats["label"] = stats.apply(
        lambda r: "μ=NA" if pd.isna(r["mean_cv"])
        else f"μ={r['mean_cv']:.2f}, var={r['var_cv']:.2f}", axis=1)

    x_grid = np.linspace(-1, 5, 500)
    rc = plt.get_cmap("jet", len(levels))
    vc = {v: rc(i) for i,v in enumerate(levels)}

    for i,var in enumerate(levels):
        vals = cv_long.loc[cv_long["variable"]==var,"cv"].values
        vals = vals[np.isfinite(vals)]
        dens = np.zeros_like(x_grid)
        if vals.size >= 5:
            kde = gaussian_kde(vals)
            dens = kde(x_grid)
            if dens.max() > 0: dens = dens/dens.max()*0.8
        ax.fill_between(x_grid, i, i+dens, color=vc[var], alpha=0.9)
        ax.plot(x_grid, i+dens, color="black", lw=0.5)

    ax.set_yticks(range(len(levels)))
    ax.set_yticklabels([VAR_LABEL[v] for v in levels],
                       fontproperties=font_prop, fontsize=FS_TICK-3)   # 17 rows
    ax.set_xlabel("CV", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)
    ax.set_title("(a)", loc="left",
                 fontweight="bold", fontsize=FS_TITLE)
    for i,var in enumerate(levels):
        lab = stats.loc[stats["variable"]==var,"label"].values
        ax.text(5, i+0.4, lab[0] if lab.size else "μ=NA",
                ha="right", va="bottom", fontsize=11,
                fontproperties=font_prop)


# ════════════════════════════════════════════════════════════════════════
# PANEL (c) — Budyko KGE vs DA KGE
#   marker shape = CAMELS dominant land cover
#   marker color = basin-mean seasonal lambda (jet)
#   xlim = ylim = (-1, 1)
# ════════════════════════════════════════════════════════════════════════
def build_kge_scatter(lam_s, land_cover):
    budyko_data, da_data = {}, {}
    for fp in ls(DIR_BUDYKO,"results_BUDYKO_*.feather"):
        basin = bid(fp,"results_BUDYKO_")
        try: df = read_eval(fp)
        except: continue
        if all(c in df.columns for c in ("Q_obs","Q_budyko")): budyko_data[basin] = df
    for fp in ls(DIR_DA,"results_BUDYKO_DA_*.feather"):
        basin = bid(fp,"results_BUDYKO_DA_")
        try: df = read_eval(fp)
        except: continue
        if all(c in df.columns for c in ("Q_obs","Q_da")): da_data[basin] = df
    print(f"  Budyko:{len(budyko_data)}  DA:{len(da_data)}")

    recs = {}
    for basin in sorted(set(budyko_data) & set(da_data)):
        kg_bud = kge_score(budyko_data[basin]["Q_obs"], budyko_data[basin]["Q_budyko"])
        kg_da  = kge_score(da_data[basin]["Q_obs"],     da_data[basin]["Q_da"])
        lam    = float(lam_s.loc[basin].mean()) if basin in lam_s.index else np.nan
        veg    = land_cover.get(basin, np.nan)
        if np.isfinite(kg_bud) and np.isfinite(kg_da) and np.isfinite(lam) and veg in VEG_LABELS:
            recs[basin] = {"kge_budyko": kg_bud, "kge_da": kg_da, "lam": lam, "veg": veg}

    df_out = pd.DataFrame.from_dict(recs, orient="index")
    print(f"  Scatter basins: {len(df_out)}")
    if len(df_out) > 0:
        print(f"  Land-cover counts:\n{df_out['veg'].value_counts()}")
        print(f"  DA above Budyko (above 1:1): {100*np.mean(df_out['kge_da'] > df_out['kge_budyko']):.0f}%")
    return df_out

def plot_scatter(ax, sdf):
    if len(sdf) == 0:
        ax.text(0.5,0.5,"No overlapping basins",
                ha="center",va="center",
                transform=ax.transAxes,fontsize=FS,color="red")
        ax.set_title("(c)",
                     loc="left",fontweight="bold",fontsize=FS_TITLE)
        return

    cmap  = plt.cm.jet
    norm  = mcolors.Normalize(vmin=0.1, vmax=1.0)

    sc = None
    for veg in VEG_LABELS:
        grp = sdf[sdf["veg"]==veg]
        if len(grp) == 0: continue
        mk = VEG_MARKERS[veg]
        sc = ax.scatter(grp["kge_budyko"], grp["kge_da"],
                        c=grp["lam"], cmap=cmap, norm=norm,
                        marker=mk, s=55, alpha=0.85,
                        edgecolors="gray", linewidths=0.4, zorder=4)

    # 1:1 line
    ax.plot([-15,1],[-15,1], "k--", lw=1.5, alpha=0.5, zorder=2)

    # # KGE = 0.5 reference lines
    # ax.axhline(0.5, color="gray", lw=0.8, ls=(0,(4,3)), alpha=0.5)
    # ax.axvline(0.5, color="gray", lw=0.8, ls=(0,(4,3)), alpha=0.5)

    # # First quadrant annotation
    # ax.text(0.97, 0.97,
    #         "Both KGE > 0.5",
    #         transform=ax.transAxes, ha="right", va="top",
    #         fontsize=FS_ANNOT, color="#1a6e1a",
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f9ee",
    #                   edgecolor="#1a6e1a", alpha=0.85))

    # Colorbar for lambda
    if sc is not None:
        cb = plt.colorbar(sc,ax=ax,fraction=0.04,pad=0.02,shrink=1.0,aspect=35)
        cb.set_label(r"$\lambda$ (mean of seasons)", fontsize=FS_TICK)
        cb.ax.tick_params(labelsize=FS_TICK-1)

    # Marker legend for vegetation classes
    leg_handles = []
    for veg in VEG_LABELS:
        if veg not in sdf["veg"].values: continue
        leg_handles.append(
            Line2D([0],[0], marker=VEG_MARKERS[veg],
                   color="gray", markerfacecolor="gray",
                   markersize=7, linestyle="None",
                   label=f"{veg}"))
    ax.legend(handles=leg_handles, title="Vegetation types",
              frameon=1, fontsize=12,
              title_fontsize=14,
              loc="upper left", ncol=1)

    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xlabel("Budyko", fontsize=FS)
    ax.set_ylabel("DA",     fontsize=FS)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title("(c)",
                 loc="left", fontweight="bold", fontsize=FS_TITLE)
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)


# ════════════════════════════════════════════════════════════════════════
# PANELS (d)(e)(f) — WB flux heatmaps
# ════════════════════════════════════════════════════════════════════════
FLUX_CFG = {
    "Base":   {"dir":DIR_BASE,   "pat":"results_BASE_*.feather",
               "pfx":"results_BASE_",
               "cols":{"P":"P","PET":"PET","ET":"ET_base","Q_obs":"Q_obs",
                        "Q_sim":"Q_base","Q_b":"Qb","S":"S","G":"G"}},
    "Budyko": {"dir":DIR_BUDYKO, "pat":"results_BUDYKO_*.feather",
               "pfx":"results_BUDYKO_",
               "cols":{"P":"P","PET":"PET","ET":"ET_budyko","Q_obs":"Q_obs",
                        "Q_sim":"Q_budyko","Q_b":"Qb","S":"S","G":"G"}},
    "DA":     {"dir":DIR_DA,     "pat":"results_BUDYKO_DA_*.feather",
               "pfx":"results_BUDYKO_DA_",
               "cols":{"P":"P","PET":"PET","ET":"ET_da","Q_obs":"Q_obs",
                        "Q_sim":"Q_da","Q_b":"Qb_da","S":"S_a","G":"G_a"}},
}

def build_flux_df(cfg):
    recs = {}
    for fp in ls(cfg["dir"], cfg["pat"]):
        basin = bid(fp, cfg["pfx"])
        try: df = read_eval(fp)
        except: continue
        recs[basin] = {lbl: bm(df[src])
                       for lbl,src in cfg["cols"].items()
                       if src in df.columns}
    return pd.DataFrame.from_dict(recs, orient="index")

def plot_heatmap(ax, df, title, border_col, show_ylabel=True):
    corr = df.corr(method="pearson", min_periods=3)
    cmap = plt.cm.RdBu_r.copy(); cmap.set_bad("lightgray")
    im = ax.imshow(np.ma.masked_invalid(corr.values),
                   cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")

    n = len(corr.columns)
    ax.set_xticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45,
                       ha="right", fontsize=FS_TICK)
    if show_ylabel:
        ax.set_yticks(range(n))
        ax.set_yticklabels(corr.columns, fontsize=FS_TICK)
    else:
        ax.set_yticks(range(n))
        ax.set_yticklabels([""] * n)
        ax.tick_params(axis="y", left=False)
    ax.set_xticks(np.arange(-0.5,n,1), minor=True)
    ax.set_yticks(np.arange(-0.5,n,1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(n):
        for j in range(n):
            v = corr.values[i,j]
            if np.isfinite(v):
                tc = "white" if abs(v) > 0.6 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color=tc)
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.6)
    ax.set_title(title, loc="left", fontweight="bold",
                 fontsize=FS_TITLE, color="black")
    return im


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════
def plot_mechanism_figure():
    lam_s = load_seasonal_lambda()
    land_cover = load_land_cover()

    print("Computing WB residuals...")
    wb = compute_wb()

    print("Building CV data for ridge plot...")
    cv_long, levels = build_cv_data(lam_s)

    print("Building KGE scatter data...")
    sdf = build_kge_scatter(lam_s, land_cover)

    print("Building flux DataFrames for heatmaps...")
    flux_dfs = {sc: build_flux_df(FLUX_CFG[sc])
                for sc in ["Base","Budyko","DA"]}

    # ── Layout: 2 rows × 3 cols + colorbar col ───────────────────────
    fig = plt.figure(figsize=(16, 12), dpi=200)
    gs  = gridspec.GridSpec(2, 4,
                             left=0.05, right=0.97,
                             top=0.95, bottom=0.10,
                             hspace=0.21, wspace=0.35,
                             width_ratios=[1,1,1,0.025])

    # ax_a = fig.add_subplot(gs[0,0])
    # ax_b = fig.add_subplot(gs[0,1])
    ax_a = fig.add_subplot(gs[0,1])
    ax_b = fig.add_subplot(gs[0,0])
    ax_c = fig.add_subplot(gs[0,2])
    ax_d = fig.add_subplot(gs[1,0])
    ax_e = fig.add_subplot(gs[1,1])
    ax_f = fig.add_subplot(gs[1,2])
    # cax  = fig.add_subplot(gs[1,3])

    plot_wb(ax_a, wb)
    plot_ridge(ax_b, cv_long, levels)
    plot_scatter(ax_c, sdf)

    last_im = None
    for ax,sc,lbl,bc,sy in [
        (ax_d,"Base",  "(d) Base",   SCEN_COLORS["Base"],   True),
        (ax_e,"Budyko","(e) Budyko", SCEN_COLORS["Budyko"], False),
        (ax_f,"DA",    "(f) DA",     SCEN_COLORS["DA"],     False),
    ]:
        last_im = plot_heatmap(ax, flux_dfs[sc], lbl, bc,
                               show_ylabel=sy)

    # Shared vertical colorbar at right of (f)
    # cb = fig.colorbar(last_im, ax=ax_f, orientation="vertical",
    #                 fraction=0.046, pad=0.02, shrink=1.2, extend="max")
    cb = fig.colorbar(last_im,ax=ax_f,orientation="vertical",fraction=0.046,pad=0.02,shrink=1.0,aspect=35)
    cb.set_label("Pearson r", fontsize=FS)
    cb.ax.tick_params(labelsize=FS_TICK)

    plt.show(fig)
    return fig


fig = plot_mechanism_figure()