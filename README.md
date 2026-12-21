# Budyko-Constrained ET Assimilation in a Parsimonious Hydrologic Model

Monthly streamflow prediction for the 671 CAMELS basins (2000–2014) with a two-store parsimonious
hydrologic model (PHM). Three ET scenarios share the same PHM, forcing and parameters, so differences
in streamflow come from the ET formulation alone.

![Framework](Figures/framework.png)

| Scenario | ET |
|---|---|
| `BASE` | PET scaling with soil-moisture control |
| `BUDYKO` | Horton Index ET with seasonal λ |
| `BUDYKO_DA` | `BASE` ensemble updated by a water-conserving EnKF that assimilates the `BUDYKO` ET |

**Two-store PHM**

$$
S(t+\Delta t) = S(t) + P - ET - Per - Q_s
$$

$$
G(t+\Delta t) = G(t) + Per - Q_b
$$

$$
Q = Q_s + Q_b
$$

$$
Q_s = c_{qq}\max(S + P - S_{max}, 0)
$$

$$
Per = k_{perc} (S - ET)
$$

$$
Q_b = k_b (G + Per)
$$

**Base ET**

$$
ET_{ke} = k_e \cdot PET \cdot \min\left(1, \frac{S}{S_{max}}\right)
$$

**Horton Index ET** (Abeshu & Li, 2021), solved each month by Brent's method

$$
ET_B = HI (ET_B + Q_b)
$$

$$
HI = \frac{2 EAI}{(1+EAI) + \sqrt{(1+EAI)^2 - 4\lambda(2-\lambda) EAI}}
$$

$$
EAI = \frac{PET}{ET_B + Q_b}
$$

with λ taken by season (DJF, MAM, JJA, SON).

**Data assimilation (EnKF)**

ET is assimilated as a flux. The EnKF updates the soil water S of the Base PHM and moves the same water to or from G, so no water is created (Moradkhani et al., 2005).

State vector, system and observation equations

$$
X_t = [S_t, G_t]^T
$$

$$
X_{t+1} = f(X_t, u_t, \theta) + \varepsilon_t
$$

$$
ET_{B,t+1} = h(X_{t+1}, \theta) + v_{t+1}
$$

where $f$ is the PHM water balance, $u_t$ is the forcing (P, PET), $\theta$ = ($S_{max}$, $k_e$, $c_{qq}$, $k_{perc}$, $k_b$) is fixed, and $h$ maps the states to ET.

Forecast for member $i$, with P and PET perturbed by a fraction $\gamma$ and $\varepsilon_t$ set to zero

$$
X_{t+1}^{i-} = f(X_t^{i+}, u_t^i, \theta) + \varepsilon_t^i
$$

$$
u_t^i = u_t + \zeta_t^i
$$

$$
ET_{ke,t+1}^i = h(X_{t+1}^{i-}, \theta)
$$

Perturbed observation and Kalman gain

$$
ET_{B,t+1}^i = ET_{B,t+1} + v_{t+1}^i
$$

$$
K_{t+1} = \Sigma_{t+1}^{X,ET} \left[\Sigma_{t+1}^{ET} + R_{t+1}^{ET}\right]^{-1}
$$

$$
R_{t+1}^{ET} = (\rho ET_{B,t+1})^2
$$

where $\Sigma^{X,ET}$ is the covariance between S and the predicted ET and $\Sigma^{ET}$ is the variance of the predicted ET.

Update with water conservation

$$
\delta^i = K_{t+1} (ET_{B,t+1}^i - ET_{ke,t+1}^i)
$$

$$
S_{t+1}^{i+} = S_{t+1}^{i-} + \delta^i
$$

$$
G_{t+1}^{*,i} = G_{t+1}^i + Per_{t+1}^i - \delta^i
$$

$\delta^i$ is limited so that S and $G^*$ stay non-negative. The open loop is the same ensemble without updates. Settings: $\gamma$ = 0.15, $\rho$ = 0.25, $n$ = 40 (basin-level) and $\gamma$ = 0.20, $\rho$ = 0.25, $n$ = 20 (global-level).

**Parameters**

- $S_{max}$, $k_{perc}$, $k_b$, $c_{qq}$ are calibrated by SCE-UA (1 − KGE, 2001–2009) with the PHM
  run on SAC-SMA ET against SAC-SMA streamflow.
- $k_e$ is fitted by least squares to SAC-SMA ET within [0, 1].
- Seasonal λ is fitted to the Horton Index from SAC-SMA ET, PET and USGS baseflow (Lyne–Hollick
  filter).
- Basin-level mode uses one parameter set per basin. Global-level mode uses one set from 470 training
  basins and is evaluated on 201 test basins; the split is made within 11 ecoregion groups.

Streamflow is evaluated against USGS with KGE (Kling et al., 2012) for 2001–2009 and 2010–2014.

**Run**

```
conda activate BUDYKO-dev
pip install numpy pandas scipy spotpy pyyaml pyarrow geopandas matplotlib
python -u run_budyko_da_model.py --baseflow true --lambda true --phm true --tune true --simulate true
```

Each flag switches one step on or off: baseflow and SAC-SMA streamflow, λ fit, PHM calibration, DA
tuning and simulation. Settings are in `config.yaml`. Input data (`data/input_data`, `data/processed`)
and `Simulation_results/` are not included in the repository.

```
run_budyko_da_model.py     workflow entry point
config.yaml                paths and DA settings
src/model.py               PHM and ET formulations
src/enkf.py                water-conserving EnKF
scripts/                   λ fit, calibration, simulation
Figures/                   figure scripts
```

**References**

- Abeshu, G. W., & Li, H.-Y. (2021). Horton Index: Conceptual framework for exploring multi-scale links between catchment water balance and vegetation dynamics. *Water Resources Research*, 57, e2020WR029343.
- Duan, Q., Sorooshian, S., & Gupta, V. (1992). Effective and efficient global optimization for conceptual rainfall-runoff models. *Water Resources Research*, 28, 1015–1031.
- Evensen, G. (1994). Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics. *Journal of Geophysical Research*, 99, 10143–10162.
- Kling, H., Fuchs, M., & Paulin, M. (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. *Journal of Hydrology*, 424–425, 264–277.
- Moradkhani, H., Sorooshian, S., Gupta, H. V., & Houser, P. R. (2005). Dual state–parameter estimation of hydrological models using ensemble Kalman filter. *Advances in Water Resources*, 28, 135–147.
- Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the contiguous USA. *Hydrology and Earth System Sciences*, 19, 209–223.
