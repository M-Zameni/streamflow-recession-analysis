# Streamflow Recession Analysis (`v15.8.1`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1f4e78.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2e8b57.svg)](LICENSE)
[![CI](https://github.com/M-Zameni/streamflow-recession-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Zameni/streamflow-recession-analysis/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-15.8.1-informational.svg)](CHANGELOG.md)
[![VS Code Ready](https://img.shields.io/badge/VS%20Code-Workspace%20Configured-007ACC.svg)](.vscode/launch.json)

A **100% streamflow-only**, multi-scale hydrological analysis pipeline for automated river recession-curve extraction, flow-regulation screening, Master Recession Curve (MRC) estimation, 7-method baseflow separation, continuous recession-cycle analysis, and structural-break detection (**Monthly**, **Water-Year**, and **Irregular-Time Cycle BFAST**).

> **Author:** Mohammad Zameni ([`@M-Zameni`](https://github.com/M-Zameni))  
> **Full Q1 Technical Report:** Read [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) (or download [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf)) for mathematical formulations, algorithmic details, anti-artifact safeguards, multi-regime validation benchmarks, and the full 136-column output dictionary.

---

## Multi-Regime Cohort Synthesis (4 Gauging Stations, 31 Years Daily Streamflow Each)

<p align="center">
  <img src="docs/figures/00_Benchmark_Cohort_Synthesis.png" alt="4-River Multi-Regime Benchmark Cohort Synthesis" width="100%"/>
</p>

| Benchmark Station | Regulation QA Class | Eckhardt Strict-BF KGE | Good / Total Cycles | Unified MRC $\alpha$ ($R^2_{\log}$) | ETS $\alpha_{\mathrm{GW}}$ ($t_{1/2}$) | ETS 90% BC CI Rel. Width | ETS BN $b$ ($R^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ALABAMA 9`** | `Moderately_Altered` | `0.779` | `32 / 44` (`72.7%`) | `0.0108 /d` (`0.77`) | `0.0579 /d` (`12.0 d`) | `26.1%` | `1.55` (`0.953`) |
| **`ALSTERAEN 17`** | `Regulated_FlatFloor` | `0.840` | `35 / 37` (`94.6%`) | `0.0147 /d` (`0.83`) | `0.0228 /d` (`30.4 d`) | `8.1%` | `0.94` (`0.980`) |
| **`ANDROSCOGGIN 32`** | `Regulated_Hydropeaked` | `0.844` | `40 / 58` (`69.0%`) | `0.0144 /d` (`0.78`) | `0.0392 /d` (`17.7 d`) | `23.0%` | `1.10` (`0.871`) |
| **`CHEHALIS 27`** | `Natural_Reference` | `0.859` | `30 / 31` (`96.8%`) | `0.0148 /d` (`0.91`) | `0.0288 /d` (`24.1 d`) | `7.5%` | `1.51` (`0.996`) |

---

## Visual Results Gallery (Generated from Bundled 18-Year Sample River)

### 1. Enriched Time-Based Matching-Strip MRC & Non-Circular ETS State-Based Percentile MRC
| Time-Based Matching-Strip MRC (`01_Shared_Figures/`) | State-Based ETS BN & Percentile-Family MRC (`01_Shared_Figures/`) |
| :---: | :---: |
| ![Time-Based MRC](docs/figures/02_MRC_TimeBased.png) | ![State-Based ETS MRC](docs/figures/03_MRC_StateBased.png) |

### 2. Boundary-Free Continuous Recession Cycles, Cycle MRC & 2,000-Iteration Cycle-Block Bootstrap
| Continuous Hydrological Cycles (`02_Recession_Cycles/`) | Unified Cycle MRC (`02_Recession_Cycles/`) |
| :---: | :---: |
| ![Continuous Recession Cycles](docs/figures/04_Recession_Cycles.png) | ![Unified Cycle MRC](docs/figures/07_Cycle_MRC.png) |

<p align="center">
  <img src="docs/figures/08_Bootstrap_CI.png" alt="2,000-Iteration Cycle-Block Bootstrap Confidence Intervals" width="92%"/>
</p>

### 3. High-Visibility Irregular-Time Cycle BFAST & Dedicated Annual Water-Year BFAST
| Cycle Alpha & Baseflow BFAST (`02_Recession_Cycles/`) | Water-Year Alpha & Baseflow BFAST (`03_Water_Year_Analysis/`) |
| :---: | :---: |
| ![Cycle Alpha BFAST](docs/figures/05_Cycle_Alpha_BFAST.png) | ![Water-Year Alpha BFAST](docs/figures/09_WY_Alpha_BFAST.png) |
| ![Cycle Baseflow BFAST](docs/figures/06_Cycle_Baseflow_BFAST.png) | ![Water-Year Baseflow BFAST](docs/figures/10_WY_Baseflow_BFAST.png) |

---

## Key Capabilities & Scientific Standards

| Stage | Module(s) | Method & Peer-Reviewed Standard |
| :---: | :--- | :--- |
| **0** | `data_loader.py`, `data_validation.py` | Daily date-grid audit, completeness QA, automatic post-minimum scientific Water-Year detection (`Oct 1` or data-driven). |
| **1B** | `regulation_screening.py` | Streamflow-only hydropeaking & dam-regulation QA: Weekend/Weekday low-flow shift (Mann–Whitney), weekday peak bias (binomial), low-flow $\mathrm{RBI}_{Q30}$, flat-floor plateaus. |
| **1–4** | `peak_selection.py`, `candidate_search.py`, `baseflow_detection.py`, `alpha_estimation.py` | Dual-regime event extraction (physical peak-interval + Vogel & Kroll 1992 low-flow sweep), joint Deep-Drought classification, regime-discontinuity flags, per-event $\alpha$, $t_{1/2}$, $R^2$, NSE, and BN $b$. |
| **5** | `mrc_analysis.py` | Enriched Time-Based Matching-Strip MRC + Non-Circular ETS Lower-Envelope Calibration (Roques et al., 2017) + Probabilistic Percentile-Family MRC (`P10–P90`; McMahon et al., 2026) + Rolling 2-WY Non-Stationarity (Trotter et al., 2024). |
| **6** | `baseflow_contribution.py` | Ephemeral-safe ($Q > 0$) 7-method continuous baseflow separation ranked via Xie et al. (2020) Strict-Baseflow KGE and flood-overshoot diagnostics. |
| **7** | `bfast_and_cycles.py` | Interannual Water-Year drawdowns, continuous-hinge within-year breakpoints, regular-grid Monthly BFAST, and **Annual Water-Year BFAST** using AR(1) Sieve-Bootstrap Sup-F, DP-BIC-MA changepoint weights, Pettitt, and Hamed–Rao Mann–Kendall tests. |
| **7B** | `cycle_recession_analysis.py` | Boundary-free Continuous Cycles (`Start Peak → Trough → Next Peak`), unified Cycle MRC, 2,000-iteration **Cycle-Block Bootstrap CIs**, and high-visibility **Irregular-Time Cycle BFAST** on ETS $\alpha_{\mathrm{GW}}$, Drawdown $\alpha$, and drought-safe Eckhardt `BF%` & `Mean_Baseflow`. |
| **8** | `reporting.py` | Per-river **27-sheet** formatted Excel workbook (`Recession_All_Results.xlsx`) with embedded Dashboard charts + cohort-wide **136-column** `project_summary.csv`. |

---

## Quick Start in VS Code (VSC)

1. **Open the folder in VS Code:** `File → Open Folder… → streamflow-recession-analysis`
2. **Create a virtual environment & install dependencies** (in VS Code integrated terminal, ``Ctrl+` ``):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -e ".[dev]"
   ```
3. **Run immediately via `F5` (Debug/Run profiles pre-configured in `.vscode/launch.json`):**
   * *Run Pipeline — Bundled 18-Year Sample River (Fast + Cycle Plots)*
   * *Run Pipeline — Full Production Cohort (`data/input -> results`)*
   * *Run Pipeline — Fast ~100-River Batch (`--fast --keep-cycle-plots`)*
   * *Run Pytest Verification Suite*
4. **Or run from the terminal:**
   ```bash
   # Test on bundled 18-year synthetic river
   python main.py --input-dir data/sample --results-dir results_sample --fast --keep-cycle-plots

   # Run full cohort (place daily .csv / .xlsx files into data/input/)
   python main.py --input-dir data/input --results-dir results

   # Run automated verification suite
   pytest -v
   ```

---

## Clean 3-Folder Output Layout (Per River)

Every river directory contains **only `Figures/` and `Tables/`**, with **zero loose PNGs** inside `Figures/`:

```text
results/
  project_summary.csv                               # 136-column multi-river synthesis table
  <River_Name>/
    Figures/
      01_Shared_Figures/                            # Shared across BOTH Water-Year & Recession Cycles
        Overall_Hydrograph_Linear.png
        Regulation_Hydropower_Diagnostics.png
        Baseflow_Separation_Hydrograph.png
        MRC_TimeBased.png
        MRC_StateBased.png
        Alpha_MRC_Bootstrap_CI.png
        Hydrograph_Windows/
        Monthly_BFAST/
      02_Recession_Cycles/                          # Boundary-free Continuous Recession Cycles
        01_Recession_Cycles.png
        02_Alpha_BFAST.png
        03_Baseflow_BFAST.png
        04_Cycle_MRC.png
        05_Bootstrap_CI.png
        06_Cycles_Gallery_Representative.png
        Individual_Cycles/
      03_Water_Year_Analysis/                       # Strictly Water-Year (Oct 1 / Auto) Calculations
        Alpha.png
        WY_Alpha_BFAST.png
        BF_%.png
        WY_Baseflow_BFAST.png
        Rolling_Recession_Nonstationarity.png
        Water_Year_Baseflow_Drawdowns.png
        Water_Year_Segmented_Breakpoints.png
        Yearly_Baseflow_Cycles_Comparison.png
        Water_Year_Overview/
        Water_Year_Recessions/
    Tables/
      Recession_All_Results.xlsx                    # 27-sheet Excel workbook + Dashboard charts
      water_year_bfast_summary.csv
      recession_cycles_analysis.csv
      recession_cycles_mrc_parameters.csv
      recession_cycles_bfast_summary.csv
      ...
```

---

## Publishing to GitHub from VS Code

1. Create an empty repository named **`streamflow-recession-analysis`** on GitHub (do **not** initialize with README or license—they are already included).
2. In VS Code's integrated terminal inside the unzipped folder:
   ```bash
   git init -b main
   git add .
   git commit -m "Release v15.8.1: multi-scale streamflow recession, MRC, baseflow, and BFAST suite"
   git remote add origin https://github.com/M-Zameni/streamflow-recession-analysis.git
   git push -u origin main
   ```
   *(Or use VS Code's **Source Control** sidebar → **Initialize Repository** → **Commit** → **Publish Branch**.)*
3. GitHub Actions (`.github/workflows/ci.yml`) will automatically run syntax checks and `pytest -v` across Python `3.10`, `3.11`, and `3.12`.

---

## Citation & License

If you use this software in academic work, please cite it via [`CITATION.cff`](CITATION.cff) (or GitHub's **"Cite this repository"** sidebar):

```bibtex
@software{zameni_2026_streamflow_recession,
  author  = {Zameni, Mohammad},
  title   = {Streamflow Recession Analysis: Streamflow-Only Multi-Scale Hydrological Recession, MRC, Baseflow, and BFAST Pipeline},
  version = {15.8.1},
  year    = {2026},
  url     = {https://github.com/M-Zameni/streamflow-recession-analysis}
}
```

Released under the [MIT License](LICENSE) — Copyright © 2026 Mohammad Zameni.
