# Budyko-Constrained ET Assimilation in a Parsimonious Hydrologic Model

Monthly streamflow prediction for the 671 CAMELS basins (2000–2014) with a two-store
parsimonious hydrologic model (PHM) run under three ET scenarios:

| Scenario | Evapotranspiration |
|---|---|
| `BASE` | PET scaling with soil-moisture control |
| `BUDYKO` | Horton Index (Budyko-type) ET of Abeshu & Li (2021) with a seasonal λ, coupled to the PHM baseflow |
| `BUDYKO_DA` | `BASE` ensemble whose soil and groundwater stores are updated each month by an ensemble Kalman filter (EnKF) that assimilates the `BUDYKO` ET |

All three scenarios use the same PHM, the same forcing and the same PHM parameters. They differ only in
how ET is computed, so differences in streamflow are attributable to the ET formulation.

---

## 1. Model

### 1.1 Two-store water balance

The PHM has a soil store $S$ and a groundwater store $G$ (mm). For month $t$:

$$
\begin{aligned}
S(t+\Delta t) &= S(t) + P(t) - ET(t) - Per(t) - Q_q(t) &\text{(1a)}\\
G(t+\Delta t) &= G(t) + Per(t) - Q_b(t) &\text{(1b)}\\
Q(t) &= Q_q(t) + Q_b(t) &\text{(1c)}
\end{aligned}
$$

Each month is computed in the following order:

| Step | Process | Equation |
|---|---|---|
| 1 | Precipitation enters the soil | $S_1 = S + P$ |
| 2 | Quickflow from saturation excess | $Q_q = C_{qq}\,\max(S_1 - S_{max}, 0)$, $\;S_2 = S_1 - Q_q$ |
| 3 | Evapotranspiration from the soil | $ET$ from the scenario formulation (Section 1.2), $0 \le ET \le S_2$ |
| 4 | Percolation to groundwater | $Per = K_{perc}\,(S_2 - ET)$, $\;S(t+\Delta t) = S_2 - ET - Per$ |
| 5 | Baseflow | $G^{*} = G + Per$, $\;Q_b = K_b\,G^{*}$, $\;G(t+\Delta t) = G^{*} - Q_b$ |
| 6 | Streamflow | $Q = Q_q + Q_b$ |

The water balance $P - ET - Q - \Delta S - \Delta G = 0$ closes exactly in every month.

| Parameter | Meaning | Range |
|---|---|---|
| $S_{max}$ | Soil storage capacity (mm) | 10–1000 |
| $K_{perc}$ | Percolation fraction (month⁻¹) | 0.01–0.99 |
| $K_b$ | Baseflow fraction (month⁻¹) | 0.001–0.99 |
| $C_{qq}$ | Quickflow fraction of saturation excess | 0–1 |
| $k_e$ | PET scaling factor (`BASE`) | 0–1 |
| $\lambda_s$ | Seasonal Horton Index parameter (`BUDYKO`), $s$ = DJF, MAM, JJA, SON | 0.1–1 |

### 1.2 ET formulations

**Base**

$$
ET = \min\!\left(k_e \cdot PET \cdot \min\!\left(1, \frac{S_2}{S_{max}}\right),\; S_2\right)
$$

**Budyko (Horton Index).** Equation 13 of Abeshu & Li (2021), written with $ET + Q_b$, the water
leaving the catchment as ET and baseflow:

$$
ET = HI\,(ET + Q_b), \qquad
Q_b = K_b\left[G + K_{perc}\,(S_2 - ET)\right]
$$

$$
HI = \frac{2\,EAI}{(1+EAI) + \sqrt{(1+EAI)^2 - 4\,\lambda(2-\lambda)\,EAI}}, \qquad
EAI = \frac{PET}{ET + Q_b}, \qquad \lambda = \lambda_{s(t)}
$$

where $\lambda_{s(t)}$ is the λ of the season that contains month $t$. $ET$ appears on both sides,
because $Q_b$ depends on $ET$ within the month. The equation is solved each month with Brent's
method on $[0, \min(S_2, PET)]$. The residual is strictly decreasing in $ET$, so the root is unique.

**Data assimilation.** Described in Section 3.

---

## 2. Parameter estimation

Parameters are estimated in two stages and then held fixed in all scenarios.

### 2.1 Seasonal Horton Index parameter λ

$\lambda_s$ is fitted per basin and per season (DJF, MAM, JJA, SON) to Eq. 13 of Abeshu & Li
(2021), with $HI = E/(E + Q_b)$ and $EAI = E_p/(E + Q_b)$:

- $E$ and $E_p$ are CAMELS SAC-SMA ET and PET.
- $Q_b$ is baseflow separated from daily USGS streamflow with the one-parameter recursive digital
  filter (Lyne & Hollick, 1979; Nathan & McMahon, 1990; α = 0.925, 3 passes, 30-day reflection,
  Ladson et al., 2013), as in Abeshu & Li (2021).
- The objective is KGE (Gupta et al., 2009) between observed and Eq. 13 HI over the months of
  season $s$ in 2001–2009, optimized by SCE-UA on $[0.1, 1]$. A 0.001 grid over the same range is
  also evaluated, and the $\lambda_s$ with the higher KGE is kept.

### 2.2 PHM parameters (Channel 1)

The PHM is run month by month with ET prescribed from CAMELS SAC-SMA ET at Step 3,
$ET = \min(ET_{SAC\text{-}SMA}, S_2)$.

1. **Calibration.** SCE-UA (Duan et al., 1992) calibrates $S_{max}$, $K_{perc}$, $K_b$ and $C_{qq}$
   against SAC-SMA streamflow (MOD_RUN).
   - Objective: $1 - \mathrm{KGE}$ (Kling et al., 2012).
   - Period: 2001–2009.
   - Warm-up: year 2000 cycled five times, from $S = 0.5\,S_{max}$, $G = 0$.
   - Settings: ngs = 5, kstop = 100, pcento = peps = 10⁻⁷, seed 42.
2. **$k_e$.** From the calibrated run, with
   $ET_{SAC\text{-}SMA} = k_e \cdot PET \cdot \min(1, S_2/S_{max})$, solved by least squares over
   2001–2009 and limited to $[0, 1]$.

All calibration targets are SAC-SMA outputs. USGS streamflow is used only for evaluation; USGS
baseflow is used only to fit $\lambda_s$.

### 2.3 Calibration modes

| Mode | Parameters | λ | Evaluated basins |
|---|---|---|---|
| Basin-level | One set per basin | Own seasonal λ | All 671 |
| Global | One common set calibrated on 470 training basins (mean KGE) | Training basins: own seasonal λ; test basins: median of the training basins for each season | 201 test basins |

The 470/201 training/test split is made within 11 ecoregion groups and is stored in
`SCE_global_params/basin_split.json`. No data from a test basin is used to estimate parameters,
$\lambda_s$ or DA settings.

---

## 3. Data assimilation (`BUDYKO_DA`)

A state ensemble Kalman filter (Evensen, 1994; Moradkhani et al., 2005, Section 2) with perturbed
observations (Burgers et al., 1998). The model parameters are fixed (Section 2).

- **Forecast model.** An ensemble of $n$ `BASE` runs. P and PET of each member are perturbed,
  $u_i = u\,(1 + \gamma\,z_i)$.
- **Observation.** $ET_B$, the monthly ET of the deterministic `BUDYKO` run of the same basin,
  with error standard deviation $\rho \cdot ET_B$.
- **Updated states.** $S_2$, the soil water from which ET is computed at Step 3, and $G$, which
  receives the opposite change so that total storage is conserved.

Each month, for member $i$:

1. Steps 1–2 give $S_{2,i}$; the prior Base ET is $ET_{i} = ET_{base}(S_{2,i}, PET_i)$.
2. Perturbed observation: $ET_{B,i} = ET_B + \rho\,ET_B\,v_i$, with $v_i$ centred to zero
   ensemble mean and scaled by $\sqrt{n/(n-1)}$.
3. Gain and increment:
   $$
   K = \frac{\operatorname{cov}(S_2, ET)}{\operatorname{var}(ET) + (\rho\,ET_B)^2}, \qquad
   \delta_i = K\,(ET_{B,i} - ET_{i})
   $$
4. **Water-balance constraint.** The increment is water moved between the soil store and the water
   reaching groundwater in the same month (after Pan & Wood, 2006), so the update creates or removes
   no water:
   $$
   S_{2,i}^{+} = S_{2,i} + \delta_i, \qquad G^{*}_{i} = G_i + Per_i - \delta_i,
   \qquad -S_{2,i} \le \delta_i \le G_i + Per_{i}^{f}
   $$
   where $Per_{i}^{f}$ is the prior percolation. When $ET_B$ is above the Base ET, water stays in
   the soil and evaporates instead of leaving as baseflow.
5. Steps 3–6 are recomputed from $S_{2,i}^{+}$. The ensemble means of $ET$ and $Q$ are the DA
   output for the month.

ET is not replaced by $ET_B$; it changes only through the updated $S_2$.

The **open loop** is the same perturbed ensemble without updates. It is the reference for the DA.

**DA settings.** $\gamma$, $\rho$ and $n$ are chosen on the training basins over 2001–2009 so that
the normalized RMSE ratio of the ET ensemble (NRR; Moradkhani et al., 2005) is closest to 1.

| Mode | $\gamma$ | $\rho$ | $n$ |
|---|---|---|---|
| Basin-level | 0.15 | 0.25 | 40 |
| Global | 0.20 | 0.25 | 20 |

**Switch.** `da.transfer` in `config.yaml` selects the update:
- `true` (default): constrained update, as described above.
- `false`: standard EnKF, with water added to or removed from $S_2$.

---

## 4. Evaluation

Streamflow from each scenario is evaluated against monthly USGS streamflow with KGE (Kling et al.,
2012).

| Mode | Columns in `metrics_*.csv` |
|---|---|
| Basin-level | `KGE_cal` (2001–2009), `KGE_val` (2010–2014) |
| Global test basins (never calibrated) | `KGE_2001_2009`, `KGE_2010_2014` |

For `BUDYKO_DA` the metrics files also report the open-loop KGE, the NRR of the ET ensemble and
the mean absolute update.

---

## 5. Data

`data/input_data/`, `data/processed/` and `Simulation_results/` are not included in this repository
because of their size. They are rebuilt by the workflow (Section 7) from the daily sources below.

Monthly series in `data/processed/` (mm/month, 2000–2014; a `Date` column plus one column per
8-digit gauge ID):

| File | Content | Used for |
|---|---|---|
| `P_SACSMA.feather` | SAC-SMA RAIM (rain + snowmelt) | Forcing |
| `PET_SACSMA.feather` | SAC-SMA PET | Forcing |
| `ET_SACSMA.feather` | SAC-SMA ET | Channel 1, λ |
| `Q_SACSMA.feather` | SAC-SMA MOD_RUN | Channel 1 target (created by step 1) |
| `Qb_SACSMA.feather` | Filtered SAC-SMA baseflow | Reference only (created by step 1) |
| `Q_USGS.feather` | USGS streamflow | Evaluation |

Daily sources:
- **SAC-SMA output:** `data/input_data/CAMELS_SACSMA_daymet/**/*_model_output.txt` (Newman et al.,
  2015). Values are averaged over the calibration runs of each basin.
- **USGS streamflow:** `data/input_data/usgs_streamflow/*_streamflow_qc.txt`, read by
  `data/usgs_streamflow_extractor.py`. Basin areas come from the CAMELS attributes (HydroShare).

---

## 6. Installation

```
conda activate BUDYKO-dev        # Python 3.10
pip install numpy pandas scipy spotpy pyyaml pyarrow geopandas requests matplotlib
```

---

## 7. Running

The whole workflow runs from one command. Each step is switched on (`true`) or off (`false`); a
step set to `false` reuses existing files.

```
python -u run_budyko_da_model.py --baseflow true --lambda true --phm true --tune true --simulate true
```

| Step | Flag | Script | Output |
|---|---|---|---|
| 1 | `--baseflow` | `data/baseflow_extractor.py` | `data/processed/Q_SACSMA.feather`, `Qb_SACSMA.feather` |
| 1b | `--lambda` | `scripts/calibrate_hi_lambda.py` | `SCE_HI_params/HI_lambda_calibrated_SACSMA_seasonal.json`, `HI_lambda_calibrated_SACSMA.csv` |
| 2 | `--phm` | `scripts/calibration.py`, `scripts/calibration_global.py` | `SCE_cal_params/final_calibrated_params_PHM.json`, `SCE_global_params/global_calibrated_params_PHM.json` |
| 3 | `--tune` | DA settings (NRR, training basins) | `Simulation_results/<mode>/DA_TUNING/da_tuned.json` |
| 4 | `--simulate` | `scripts/run_simulation.py`, `scripts/run_simulation_uncalib_global.py` | `Simulation_results/` |

Other options:
- `--param_mode Simulation_with_BASIN_CALIB_PARAMS` or `Simulation_with_GLOBAL_CAL_PARAMS`: run one
  mode only.
- `--dry-run`: print the plan (steps and whether their files exist) without running.

On the cluster, `run_pipeline.sbatch` submits the same workflow as a batch job.

Settings (paths, scenario, global target group, DA options) are in `config.yaml`. Keep
`SCE_global_params/basin_split.json` to reproduce the same training/test split.

---

## 8. Outputs

```
SCE_HI_params/                     seasonal λ per basin
SCE_cal_params/                    basin-level PHM parameters (Smax, Kperc, Kb, Cqq, Ke) and channel-1 KGE
SCE_global_params/                 global parameters, basin split, training-basin metrics
Simulation_results/
  Simulation_with_BASIN_CALIB_PARAMS/
    BASE_MODEL/  BUDYKO_MODEL/  BUDYKO_DA/  DA_TUNING/
  Simulation_with_GLOBAL_CAL_PARAMS/
    BASE_MODEL/TEST/  BUDYKO_MODEL/TEST/  BUDYKO_DA/TEST/  DA_TUNING/
```

- `results_<SCENARIO>_<gauge>.feather`: monthly P, PET, ET, observed and simulated Q, $Q_q$,
  $Q_b$, $Per$, $S$, $G$ and the mass residual.
  - `BUDYKO_DA` also stores the ensemble spread and percentiles, the open loop, $ET_B$, the prior
    ET, the update and the innovation.
- `metrics_<SCENARIO>*.csv`: KGE per basin (Section 4).

---

## 9. Repository layout

```
run_budyko_da_model.py              entry point (workflow steps 1-4)
run_pipeline.sbatch                 batch job for the workflow
run_batch.sh                        batch run helper
config.yaml                         paths, scenario, DA settings
src/model.py                        PHM (Eqs. 1a-1c); Base, Horton Index and prescribed ET
src/enkf.py                         EnKF with water-balance constraint, NRR, tuning
scripts/horton_index.py             Horton Index (Eq. 13) and its solution
scripts/calibrate_hi_lambda.py      seasonal λ fit (Horton Index)
scripts/calibration.py              channel 1, basin-level
scripts/calibration_global.py       channel 1, global
scripts/run_simulation.py           scenarios, basin-level
scripts/run_simulation_uncalib_global.py   scenarios, global test basins
data/baseflow_extractor.py          monthly SAC-SMA streamflow and baseflow
data/usgs_streamflow_extractor.py   monthly USGS streamflow
Figures/                            figure scripts (Figure_2.py, Figure_3.py, ...)
```

---

## References

- Abeshu, G. W., & Li, H.-Y. (2021). Horton Index: Conceptual framework for exploring multi-scale links between catchment water balance and vegetation dynamics. *Water Resources Research*, 57, e2020WR029343.
- Addor, N., Newman, A. J., Mizukami, N., & Clark, M. P. (2017). The CAMELS data set: catchment attributes and meteorology for large-sample studies. *Hydrology and Earth System Sciences*, 21, 5293–5313.
- Burgers, G., van Leeuwen, P. J., & Evensen, G. (1998). Analysis scheme in the ensemble Kalman filter. *Monthly Weather Review*, 126, 1719–1724.
- Duan, Q., Sorooshian, S., & Gupta, V. (1992). Effective and efficient global optimization for conceptual rainfall-runoff models. *Water Resources Research*, 28, 1015–1031.
- Evensen, G. (1994). Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics. *Journal of Geophysical Research*, 99, 10143–10162.
- Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error and NSE performance criteria. *Journal of Hydrology*, 377, 80–91.
- Houska, T., Kraft, P., Chamorro-Chavez, A., & Breuer, L. (2015). SPOTting model parameters using a ready-made Python package. *PLoS ONE*, 10, e0145180.
- Kling, H., Fuchs, M., & Paulin, M. (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. *Journal of Hydrology*, 424–425, 264–277.
- Ladson, A. R., Brown, R., Neal, B., & Nathan, R. (2013). A standard approach to baseflow separation using the Lyne and Hollick filter. *Australasian Journal of Water Resources*, 17, 25–34.
- Lyne, V., & Hollick, M. (1979). Stochastic time-variable rainfall-runoff modelling. *Institute of Engineers Australia National Conference*, 89–93.
- Moradkhani, H., Sorooshian, S., Gupta, H. V., & Houser, P. R. (2005). Dual state–parameter estimation of hydrological models using ensemble Kalman filter. *Advances in Water Resources*, 28, 135–147.
- Nathan, R. J., & McMahon, T. A. (1990). Evaluation of automated techniques for base flow and recession analyses. *Water Resources Research*, 26, 1465–1473.
- Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the contiguous USA. *Hydrology and Earth System Sciences*, 19, 209–223.
- Pan, M., & Wood, E. F. (2006). Data assimilation for estimating the terrestrial water budget using a constrained ensemble Kalman filter. *Journal of Hydrometeorology*, 7, 534–547.
