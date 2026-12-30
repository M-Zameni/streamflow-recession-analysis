# Technical Report: Streamflow Recession Analysis Pipeline (`v15.8.1`)

**Title:** Automated Streamflow-Only Multi-Scale Hydrological Recession, Master Recession Curve (MRC), Baseflow Separation, and BFAST Structural-Break Framework  
**Author:** Mohammad Zameni (`@M-Zameni`) | **Repository:** `https://github.com/M-Zameni/streamflow-recession-analysis`  
**Version:** `15.8.1` | **Release Date:** December 29, 2026 | **License:** MIT  
**Codebase Footprint:** `15` Python modules (`11,280+` lines of source code), `27`-sheet Excel reporting, `136`-column multi-river synthesis table

---

## 1. Executive Summary

**Streamflow Recession Analysis (`v15.8.1`)** is a self-contained, **100% streamflow-only** hydrological software framework designed for Q1 journal-grade, large-sample characterization of groundwater drainage rates ($\alpha$), aquifer storage–discharge nonlinearity ($-dQ/dt = aQ^b$), baseflow contribution ($\mathrm{BFI}\%$), and long-term hydroclimatic non-stationarity across 50–150+ river gauging stations using only daily discharge records (`Date`, `Streamflow`).

Version `15.8.1` directly resolves four persistent methodological vulnerabilities in classical recession pipelines:
1. **Derivative quantization noise & circularity:** Replaces naive 1-day finite differences with **Exponential Time Stepping (ETS; Roques et al., 2017)** lower-envelope calibration (`P25`, $Q \le Q_{75}$) computed directly on raw daily streamflow.
2. **Artificial Water-Year boundary truncation:** Pairs traditional Water-Year calculations (including dedicated **Annual Water-Year BFAST**) with **boundary-free Continuous Hydrological Recession Cycles** (`Start Peak → Trough → Next Peak`), unified Cycle MRCs, 2,000-iteration **Cycle-Block Bootstrap CIs**, and **Irregular-Time Cycle BFAST**.
3. **Extreme-drought backward-filter pinning:** Isolates drought-safe forward **Eckhardt (2005)** baseflow (calibrated with catchment ETS $k_{\mathrm{GW}}$ and Collischonn–Fan $\mathrm{BFI}_{\max}$) for both Cycle BFAST and Water-Year BFAST, preventing spurious terminal-drought baseflow collapses.
4. **Estimator-consistent cycle-block bootstrapping:** Evaluates the exact binned lower-envelope estimator (`_fit_quantile_envelope`) inside every 2,000-iteration cycle-block resample so both Percentile and Efron Bias-Corrected (BC) confidence intervals strictly match and bracket $\alpha_{\mathrm{GW}}$ even in strongly nonlinear aquifers ($b \neq 1$).

---

## 2. System Architecture & 10-Stage Analytical Workflow

Execution is orchestrated by `main.py` across **10 sequential stages** (`Stages 0–8`, including `1B` and `7B`), governed by centralized immutable dataclasses in `src/recession_curves/config.py`.

| Stage | Module(s) | Hydrological Objective | Primary Deliverables |
| :---: | :--- | :--- | :--- |
| **0** | `data_loader.py`, `data_validation.py` | Ingest `.csv`/`.xlsx`/`.xls`, audit missing/zero/negative flows, resolve Water-Year start month (`auto` or `1–12`). | `data_validation_report.csv` |
| **1** | `peak_selection.py` | Identify hydrograph peaks via 3-day smoothed log-prominence snapped to raw daily maxima. | Candidate peak index |
| **1B** | `regulation_screening.py` | Streamflow-only hydropeaking & dam-regulation classification (`Natural_Reference`, `Moderately_Altered`, `Regulated_Hydropeaked`, `Regulated_FlatFloor`). | `regulation_summary.csv`, `water_year_regulation_metrics.csv`, `Regulation_Hydropower_Diagnostics.png` |
| **2** | `candidate_search.py` | Partition peak-to-peak intervals ($\ge 10\text{ d}$) and generate 4-year hydrograph window strips. | `Hydrograph_Windows/*.png` |
| **3** | `baseflow_detection.py` | Dual-regime extraction: **Stage 3A** physical peak-interval rules + **Stage 3B** Vogel & Kroll (1992) low-flow sweep + regime-discontinuity flags. | Filtered recession windows & joint Deep-Drought flags |
| **4** | `alpha_estimation.py` | Fit per-event exponential $\alpha$, $t_{1/2}$, $R^2$, NSE, and Brutsaert–Nieber $b$; aggregate by Water Year. | `alpha_estimates.csv`, `yearly_alpha_summary.csv`, `Alpha.png` |
| **5** | `mrc_analysis.py` | Enriched Time-Based Matching-Strip MRC, State-Based ETS Lower-Envelope MRC, Percentile-Family MRC (`P10–P90`), 2,000-iter bootstrap CIs, Rolling 2-WY tracking. | `MRC_TimeBased.png`, `MRC_StateBased.png`, `Alpha_MRC_Bootstrap_CI.png`, `Rolling_Recession_Nonstationarity.png` |
| **6** | `baseflow_contribution.py` | Ephemeral-safe ($Q > 0$) 7-method continuous baseflow separation ranked via Xie et al. (2020) Strict-BF KGE & flood-overshoot diagnostics. | `daily_baseflow_separation.csv`, `baseflow_method_summary.csv`, `BF_%.png`, `Baseflow_Separation_Hydrograph.png` |
| **7** | `bfast_and_cycles.py` | Water-Year drawdowns, continuous-hinge within-WY breakpoints, Monthly BFAST, and **Annual Water-Year BFAST**. | `WY_Alpha_BFAST.png`, `WY_Baseflow_BFAST.png`, `water_year_bfast_summary.csv`, `Monthly_BFAST/` |
| **7B** | `cycle_recession_analysis.py` | Boundary-free Continuous Cycles, unified Cycle MRC, 2,000-iter Cycle-Block Bootstrap CIs, and Irregular-Time Cycle BFAST. | `02_Recession_Cycles/01..06*.png`, `Individual_Cycles/`, `recession_cycles_*.csv` |
| **8** | `reporting.py` | Full-record linear hydrograph and consolidated **27-sheet** formatted Excel workbook with embedded Dashboard charts. | `Overall_Hydrograph_Linear.png`, `Recession_All_Results.xlsx` |

---

## 3. Mathematical & Statistical Formulations

### 3.1 Flow-Regulation & Hydropeaking Screening (Stage 1B)
Four independent streamflow-only diagnostics classify operational alteration without external reservoir metadata:
1. **Weekend vs. Weekday Low-Flow Shift ($\Delta_{\mathrm{WE/WK}}$):** Relative median shift for $Q \le Q_{50}$ evaluated via two-sided Mann–Whitney $U$ test ($\alpha = 0.01$; flag threshold $\le -10\%$).
2. **Low-Flow Weekday Peak Concentration:** Fraction of low-flow local maxima occurring Monday–Friday tested against $5/7$ via exact binomial test (flag threshold $\ge 85\%$).
3. **Low-Flow Richards–Baker Flashiness Index ($\mathrm{RBI}_{Q30}$):**
   $$\mathrm{RBI}_{Q30} = \frac{\sum_{t \in \mathcal{L}} |Q_t - Q_{t-1}|}{\sum_{t \in \mathcal{L}} Q_t}, \qquad \mathcal{L} = \{t : Q_t \le Q_{30}\}$$
   with hydropeaking flag threshold $\mathrm{RBI}_{Q30} \ge 0.14$.
4. **Constant-Discharge Flat-Floor Plateaus:** Contiguous runs ($\ge 5\text{ d}$) where $|Q_t - Q_{t-1}|/Q_{t-1} \le 0.001$ (flag threshold $\ge 2.0$ runs/decade).

### 3.2 Non-Circular ETS Calibration, Master Recession Curves & Block Bootstrap (Stages 5 & 7B)
* **Exponential Time Stepping (Roques et al., 2017):** After trimming the first `2` quickflow days from monotonically declining raw streamflow runs ($\ge 4\text{ d}$), adaptive time steps $\Delta t = t_m - t_k$ advance until $(Q_k - Q_m)/Q_k \ge 0.02$:
  $$-\frac{dQ}{dt} \approx \frac{Q_k - Q_m}{\Delta t}, \qquad Q_{\mathrm{mid}} = \frac{Q_k + Q_m}{2}, \qquad \alpha_{\mathrm{pair}} = \frac{-dQ/dt}{Q_{\mathrm{mid}}}$$
* **Equal-Frequency Binned Lower-Envelope Fit ($Q \le Q_{75}$):** Across $12$ equal-frequency discharge bins ($\ge 8$ pairs/bin), the `P25` quantile of $\ln(-dQ/dt)$ versus bin-median $\ln(Q)$ yields the Brutsaert & Nieber (1977) power law $-dQ/dt = aQ^b$ (automatically masked when $R^2 < 0.50$, or $< 0.70$ in cycle plots) and effective groundwater recession rate:
  $$\alpha_{\mathrm{GW}} = \exp\!\Big(\mathrm{median}_j\big[\ln(-dQ/dt)_{j,P25} - \ln(Q_j)\big]\Big), \qquad k_{\mathrm{GW}} = e^{-\alpha_{\mathrm{GW}}}, \qquad t_{1/2} = \frac{\ln 2}{\alpha_{\mathrm{GW}}}$$
* **Probabilistic Percentile-Family MRC (McMahon, Nathan, & George, 2026):** Integrates `P10`, `P25`, `P50`, `P75`, and `P90` exceedance envelopes from $Q_{75}$ down to the observed $Q_{\min}$ floor (formatted to 2 decimal places when $Q_{\min} < 1.0\text{ m}^3/\text{s}$).
* **Enriched Time-Based Matching-Strip MRC:** Iteratively shifts drawdown segments in log-discharge space to maximize alignment $R^2_{\log}$ and NSE, displaying aligned window count $n$, half-life $t_{1/2}$, 90% Efron BC CI bounds, observed $Q_{\min}$ floor, and a dashed **ETS `P25` groundwater reference curve**.
* **Block-Bootstrap Uncertainty ($M = 2{,}000$ iterations):** Resamples entire Water Years (Stage 5) and entire Hydrological Cycles (Stage 7B) with replacement using the exact binned envelope and matching-strip estimators, computing 90% Percentile and Efron Bias-Corrected (BC) intervals:
  $$\mathrm{CI}_{\mathrm{BC}} = \left[\hat{F}^{-1}\!\left(\Phi(2z_0 + z_{\alpha/2})\right),\; \hat{F}^{-1}\!\left(\Phi(2z_0 + z_{1-\alpha/2})\right)\right], \qquad z_0 = \Phi^{-1}\!\left(\frac{\#\{\hat{\alpha}^*_m < \hat{\alpha}\}}{M}\right)$$

![Figure 1: Full-Record Daily Streamflow & Baseflow Hydrograph](figures/01_Overall_Hydrograph.png)
*Figure 1. Full-record daily streamflow and continuous baseflow hydrograph generated on the bundled 18-year synthetic reference river (`sample_synthetic_river`, `6,574` daily rows, `100%` completeness).*

![Figure 2: Enriched Time-Based Matching-Strip MRC](figures/02_MRC_TimeBased.png)
*Figure 2. Enriched Time-Based Matching-Strip MRC displaying aligned recession window count, exponential recession rate $\alpha$ and half-life $t_{1/2}$, 90% event-bootstrap BC confidence band, observed $Q_{\min}$ floor, and dashed ETS `P25` groundwater reference curve.*

![Figure 3: State-Based ETS Lower-Envelope & Probabilistic Percentile-Family MRC](figures/03_MRC_StateBased.png)
*Figure 3. Full-record non-circular ETS Brutsaert–Nieber analysis (left; $b = 2.50, R^2 = 0.99$) paired with McMahon et al. (2026) Probabilistic Percentile-Family MRCs spanning slow drought (`P10`) to fast wet (`P90`) recessions (right).*

### 3.3 Ephemeral-Safe 7-Method Baseflow Separation & Strict-BF Validation (Stage 6)
All seven continuous separation filters run strictly on contiguous $Q > 0$ runs with 30-day mirrored warm-up/cool-down padding ($Q_b = 0$ on $Q = 0$ days): Collischonn & Fan (2013) Linear RecCurve, Wittenberg (1999) Nonlinear, forward **Eckhardt (2005)** calibrated with ETS $k_{\mathrm{GW}}$ and Collischonn–Fan $\mathrm{BFI}_{\max}$, Recession-Calibrated Lyne–Hollick ($\beta^*$), Chapman & Maxwell (1996), UKIH (1980), and 3-pass Lyne & Hollick (1979):
$$Q_{b,t} = \min\!\left(Q_t,\; \frac{(1 - \mathrm{BFI}_{\max}) k_{\mathrm{GW}} Q_{b,t-1} + (1 - k_{\mathrm{GW}})\mathrm{BFI}_{\max} Q_t}{1 - k_{\mathrm{GW}}\mathrm{BFI}_{\max}}\right)$$
Methods are ranked via **Xie et al. (2020) Strict-Baseflow Day KGE** (`KGE = 0.926` for Eckhardt on the 18-year sample river; `0.779–0.859` across the 4-river real cohort). To prevent artificial terminal-drought collapse in backward filters, `v15.8.1` flags backward-filter pinning (`Cycle_BFI_RecCurve_% < Cycle_BFI_Eckhardt_% - 20%`) and routes both Cycle BFAST and Water-Year BFAST through forward Eckhardt baseflow.

### 3.4 Continuous Hydrological Cycles & Multi-Scale BFAST (Stages 7 & 7B)
* **Boundary-Free Cycle Detection:** Detects prominent peaks on 31-day smoothed Eckhardt baseflow (minimum spacing `90 d`, log-prominence $\ge \max(0.20, 0.35\,\mathrm{IQR}_{\ln Q_b})$), snaps peaks and troughs to daily extrema within $\pm 15\text{ d}$, and partitions continuous hydrological cycles (`Start Peak → Trough → Next Peak`).
* **Three Complementary BFAST Engines:**
  1. **Monthly Regular-Grid BFAST (`01_Shared_Figures/Monthly_BFAST/`):** Harmonic seasonal ($K=2$, period 12) + piecewise-linear trend (`min_seg = 2 yr`).
  2. **Irregular-Time Cycle BFAST (`02_Recession_Cycles/`):** Models irregular cycle start dates $t_i$ via $Y_i = T(t_i) + S(\mathrm{DOY}_i) + \varepsilon_i$ on log `Alpha_Cycle_ETS_GW`, log `Alpha_Cycle_Eckhardt`, linear `Cycle_BFI_Eckhardt_%`, and log `Mean_Cycle_Baseflow_Eckhardt`.
  3. **Annual Water-Year BFAST (`03_Water_Year_Analysis/`):** Evaluates annual Water-Year metrics (`WY_ETS_Alpha_GW`, `WY_Event_Median_Alpha`, `Alpha_WY_Drawdown`, `WY_BFI_%`, `WY_Mean_Baseflow`) with zero seasonal overfitting (`min_seg >= 5 WY`).
* **Statistical Confirmation:** Vectorized **AR(1) Sieve-Bootstrap Sup-F** ($B = 399\text{–}499$, $\alpha = 0.05$) + exact **Dynamic-Programming BIC Model Averaging (DP-BIC-MA)** adjusted for $n_{\mathrm{eff}}$ (parallel to BEAST; Zhao et al., 2019) across Slope+Level and Intercept-Only Level-Shift models, backed by Pettitt (1979), Hamed–Rao (1998) Mann–Kendall, and Logit-space Mann–Kendall on bounded `BF%` ratios.

![Figure 4: Continuous Hydrological Recession Cycles](figures/04_Recession_Cycles.png)
*Figure 4. Full-record continuous hydrological recession cycles (`n = 18` cycles, `18 / 18` Good $R^2 \ge 0.70$) showing alternating cycle windows, baseflow peaks/troughs, and drawdown vs. recharge limb durations.*

![Figure 5: Unified Cycle MRC](figures/07_Cycle_MRC.png)
*Figure 5. Unified Cycle-Scale Matching-Strip MRC (`α = 0.0101 /d`, $R^2_{\log} = 0.90$, left) and Non-Circular ETS Groundwater MRC (`α_GW = 0.0234 /d`, $b = 2.50, R^2 = 0.99$, right) without seasonal plot splitting.*

![Figure 6: 2,000-Iteration Cycle-Block Bootstrap CIs](figures/08_Bootstrap_CI.png)
*Figure 6. 2,000-iteration Cycle-Block Bootstrap uncertainty distributions for binned ETS groundwater $\alpha_{\mathrm{GW}}$ (`90% BC CI [0.0215, 0.0265] /d`) and Matching-Strip $\alpha_{\mathrm{MRC}}$ (`90% BC CI [0.0095, 0.0109] /d`).*

![Figure 7: Irregular-Time Cycle Alpha BFAST](figures/05_Cycle_Alpha_BFAST.png)
*Figure 7. High-visibility Irregular-Time Cycle BFAST on non-circular ETS $\alpha_{\mathrm{GW}}$ and Cycle Drawdown $\alpha$, featuring explicit on-panel status badges and BIC-MA changepoint posterior weights.*

![Figure 8: Irregular-Time Cycle Baseflow BFAST](figures/06_Cycle_Baseflow_BFAST.png)
*Figure 8. High-visibility Irregular-Time Cycle BFAST on drought-safe Eckhardt Cycle `BF%` (with Logit-MK robustness check) and Mean Cycle Baseflow Discharge.*

![Figure 9: Annual Water-Year Alpha BFAST](figures/09_WY_Alpha_BFAST.png)
*Figure 9. Dedicated Annual Water-Year BFAST (`03_Water_Year_Analysis/WY_Alpha_BFAST.png`) mirroring the Cycle BFAST framework on `WY_ETS_Alpha_GW` and `WY_Event_Median_Alpha`.*

![Figure 10: Annual Water-Year Baseflow BFAST](figures/10_WY_Baseflow_BFAST.png)
*Figure 10. Dedicated Annual Water-Year BFAST (`03_Water_Year_Analysis/WY_Baseflow_BFAST.png`) on drought-safe Eckhardt `WY_BFI_%` and `WY_Mean_Baseflow`.*

---

## 4. Multi-Regime Benchmark Cohort Verification

![Figure 11: 4-River Multi-Regime Benchmark Cohort Synthesis](figures/00_Benchmark_Cohort_Synthesis.png)
*Figure 11. Cross-catchment synthesis across four 31-year real-world gauging stations (`11,323` daily observations each, `100%` completeness, `n = 170` total continuous cycles) spanning Natural Reference, Regulated Flat-Floor, Moderately Altered, and Regulated Hydropeaked regimes.*

| Benchmark Station | Regulation QA Class | Eckhardt Strict-BF KGE | Good / Total Cycles | Unified MRC $\alpha$ ($R^2_{\log}$) | ETS $\alpha_{\mathrm{GW}}$ ($t_{1/2}$) | ETS 90% BC CI Rel. Width | ETS BN $b$ ($R^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ALABAMA 9`** | `Moderately_Altered` | `0.779` | `32 / 44` (`72.7%`) | `0.0108 /d` (`0.77`) | `0.0579 /d` (`12.0 d`) | `26.1%` | `1.55` (`0.953`) |
| **`ALSTERAEN 17`** | `Regulated_FlatFloor` | `0.840` | `35 / 37` (`94.6%`) | `0.0147 /d` (`0.83`) | `0.0228 /d` (`30.4 d`) | `8.1%` | `0.94` (`0.980`) |
| **`ANDROSCOGGIN 32`** | `Regulated_Hydropeaked` | `0.844` | `40 / 58` (`69.0%`) | `0.0144 /d` (`0.78`) | `0.0392 /d` (`17.7 d`) | `23.0%` | `1.10` (`0.871`) |
| **`CHEHALIS 27`** | `Natural_Reference` | `0.859` | `30 / 31` (`96.8%`) | `0.0148 /d` (`0.91`) | `0.0288 /d` (`24.1 d`) | `7.5%` | `1.51` (`0.996`) |

Key empirical takeaways from the 4-river cohort:
* **Precision separation by regulation class:** Natural/slow-draining basins achieve razor-tight 90% cycle-block BC CI relative widths (`7.5%` on `CHEHALIS 27`, `8.1%` on `ALSTERAEN 17`) and `95%–97%` Good cycles, whereas regulated/altered basins show 3× wider uncertainty (`23.0%–26.1%`) and `69%–73%` Good cycles.
* **Complete elimination of drought-pinning false breaks:** Forward Eckhardt BFAST confirms `ALSTERAEN 17` is cleanly stationary (`p = 0.685–0.931`), eliminating the spurious 2018 backward-filter collapse.
* **Strong regime-shift discrimination:** `ALABAMA 9` exhibits significant acceleration in groundwater drainage (`MK p = 8.0 × 10⁻⁶`, level steps `1994-04; 2008-03`) paired with declining `BF%` (`Logit p = 0.014`), whereas `ANDROSCOGGIN 32` shows slowing drainage (`MK p = 0.0012`, slope break `1997-04`, level step `2002-04`) with stationary `BF%` (`Logit p = 0.830`).

---

## 5. Output Data Dictionary (3 Folders, 27 Excel Sheets, 136 Summary Columns)

### 5.1 Per-River 27-Sheet Excel Workbook (`Tables/Recession_All_Results.xlsx`)
1. `Dashboard` (KPIs + embedded charts) · 2. `Data_Validation` · 3. `Regulation_Diagnostics` · 4. `Water_Year_Regulation` · 5. `Baseflow_Method_Summary` · 6. `Water_Year_Cycles` · 7. `Water_Year_Breakpoints` · 8. `Water_Year_BFAST` · 9. `Yearly_Alpha_Summary` · 10. `Annual_Baseflow` · 11. `Macro_Baseflow_Cycles` · 12. `Cycle_Recession_Analysis` · 13. `Cycle_MRC_Parameters` · 14. `Cycle_BFAST_Summary` · 15. `Monthly_Climatology` · 16. `BFAST_Summary` · 17. `BFAST_Trend_Segments` · 18. `Event_Recessions` · 19. `Alpha_Estimates` · 20. `MRC_Parameters` · 21. `MRC_Percentile_Family` · 22. `Rolling_Nonstationarity` · 23. `MRC_TimeBased_Curve` · 24. `MRC_StateBased_Curve` · 25. `Bootstrap_Distribution` · 26. `Bootstrap_CI` · 27. `Parameters_Config`.

### 5.2 Cohort Synthesis (`results/project_summary.csv`, 136 Columns)
* **Record & Regulation QA (`1–23`):** Completeness, event counts, `Regulation_Status`, `Hydropeaking_Flag`, `WE_LowFlow_Shift_%`, `LowFlow_RBI_Q30`, `Flat_Plateau_Runs`, Water-Year coverage.
* **Event & Full-Record MRC (`24–48`):** `Alpha_GW_LowerEnvelope`, `Recession_Constant_k_GW`, `Half_Life_GW_Days`, `GW_BC_CI_5/95`, `GW_BN_a/b/R2`, `Alpha_MRC_TimeBased`, `Alpha_MRC_StateBased`, `Rolling_Alpha_MK_p`.
* **7-Method Baseflow Ensemble (`49–61`):** `BFI_RecCurve_Linear_%`, `BFI_Eckhardt_%`, `BFI_Wittenberg_Nonlinear_%`, `BFI_LH_RecCal_%`, `BFI_Ensemble_7Method_Mean_%`, `Best_StrictBF_Method`, `Best_StrictBF_KGE`.
* **Water-Year Cycles, Monthly & Water-Year BFAST (`62–97`):** `Water_Year_Start_Month`, `Complete_Water_Years`, `Median_WY_Alpha`, `Median_WY_ETS_Alpha_GW`, `WY_BFAST_Alpha_ETS_*`, `WY_BFAST_BFI_Eck_*`, `WY_BFAST_Baseflow_Eck_*`, Monthly BFAST summaries.
* **Continuous Cycles, Cycle MRC, Bootstrap & Cycle BFAST (`98–132`):** `Hydro_Cycles_Total/Good/CrossWY`, `Cycle_MRC_All_Alpha`, `Cycle_MRC_Boot_BC_CI_5/95`, `Cycle_ETS_P25_Alpha_GW`, `Cycle_ETS_GW_Boot_BC_CI_5/95`, `Cycle_BFAST_*`, `Backward_Pinning_Warning`, `Pinned_Cycles_Count`.
* **Relative Output Paths (`133–136`):** `Workbook_RelPath`, `Shared_Figures_RelPath`, `Recession_Cycles_RelPath`, `Water_Year_Figures_RelPath`, `Output_RelDir`.

---

## 6. Key Peer-Reviewed References

* Brutsaert, W., & Nieber, J. L. (1977). Regionalized drought flow hydrographs from a mature glaciated plateau. *Water Resources Research*, 13(3), 637–643.
* Chapman, T. G., & Maxwell, A. I. (1996). Baseflow separation — comparison of numerical methods with tracer experiments. *Hydrology and Water Resources Symposium*, Hobart.
* Collischonn, W., & Fan, F. M. (2013). Defining parameters for Eckhardt's digital baseflow filter. *Hydrological Processes*, 27(18), 2614–2622.
* Eckhardt, K. (2005). How to construct recursive digital filters for baseflow separation. *Hydrological Processes*, 19(2), 507–515.
* Hamed, K. H., & Rao, A. R. (1998). A modified Mann–Kendall trend test for autocorrelated data. *Journal of Hydrology*, 204(1–4), 182–196.
* Lyne, V., & Hollick, M. (1979). Stochastic time-variable rainfall-runoff modelling. *IEAust National Conference Publication*, 79/10, 89–93.
* McMahon, T. A., Nathan, R. J., & George, R. J. (2026). Probabilistic percentile-family Master Recession Curves. *Hydrology and Earth System Sciences*, 30, 893–903.
* Pettitt, A. N. (1979). A non-parametric approach to the change-point problem. *Applied Statistics*, 28(2), 126–135.
* Roques, C., Rupp, D. E., & Selker, J. S. (2017). Improved streamflow recession parameter estimation with attention to calculation of $-dQ/dt$. *Advances in Water Resources*, 108, 29–43.
* Trotter, L., et al. (2024). Non-stationary streamflow recession tracking across changing hydroclimates. *Journal of Hydrology*, 630, 130707.
* Verbesselt, J., Hyndman, R., Newnham, G., & Culvenor, D. (2010). Detecting trend and seasonal changes in satellite image time series (BFAST). *Remote Sensing of Environment*, 114(1), 106–115.
* Vogel, R. M., & Kroll, C. N. (1992). Regional geohydrologic–geomorphic relationships for the estimation of low-flow statistics. *Water Resources Research*, 28(9), 2451–2458.
* Wittenberg, H. (1999). Baseflow recession and recharge as nonlinear storage processes. *Hydrological Processes*, 13(5), 715–726.
* Xie, J., Liu, X., Wang, K., Yang, T., Liang, K., & Liu, C. (2020). Evaluation of typical methods for baseflow separation in the contiguous United States. *Journal of Hydrology*, 583, 124628.
* Zhao, K., et al. (2019). Detecting change-point, trend, and seasonality in satellite time series data to track abrupt changes and nonlinear dynamics: A Bayesian ensemble algorithm (BEAST). *Remote Sensing of Environment*, 232, 111181.
