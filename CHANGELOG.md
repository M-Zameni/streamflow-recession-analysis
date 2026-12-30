# Changelog

All notable changes to **streamflow-recession-analysis (`Recession Curves`)** are documented here.

## [15.8.1] - 2026-12-29
### Fixed
- **Cycle-Block ETS Bootstrap Consistency:** Updated `_bootstrap_ets_cycle_blocks()` in `src/recession_curves/cycle_recession_analysis.py` to resample `(Q_Mid, Neg_dQ_dt)` cycle blocks and evaluate the exact binned `_fit_quantile_envelope()` estimator on every iteration, eliminating any point-estimate vs. unbinned-quantile offset when $b \neq 1$.

### Added
- **Publication-Grade Visual Gallery (`docs/figures/`):** Added 11 crisp 300-DPI Q1 figures embedded inline across `README.md` and `docs/TECHNICAL_REPORT.md`, including a 4-river multi-regime cohort synthesis (`00_Benchmark_Cohort_Synthesis.png`) and reproducible script (`scripts/plot_cohort_synthesis.py`).
- **VS Code Workspace Suite (`.vscode/`):** Added `settings.json`, `launch.json` (4 one-click debug/run configurations), `tasks.json`, `extensions.json`, `Makefile`, and GitHub issue/PR templates.

## [15.8.0] - 2026-12-29
### Added
- **Dedicated Water-Year BFAST (`03_Water_Year_Analysis/`):** Annual Water-Year BFAST producing `WY_Alpha_BFAST.png`, `WY_Baseflow_BFAST.png`, `Tables/water_year_bfast_summary.csv`, `Water_Year_BFAST` Excel sheet (27 sheets total), and 6 `WY_BFAST_*` columns in `project_summary.csv` (136 columns).
- **High-Visibility BFAST Plotting & Badges:** Bold dark-slate stationary trend lines (`#34495e`, `lw=2.1–2.2`), bold crimson significant trends/breaks (`lw=2.3–2.4`), and explicit top-left status badges on every Cycle and Water-Year BFAST panel.
- **Enriched `MRC_TimeBased.png`:** Displays aligned window count `n`, recession half-life ($t_{1/2}$), 90% event-bootstrap BC CI bounds, observed $Q_{\min}$ floor, and a dashed ETS P25 groundwater reference curve.

### Fixed
- Decimal precision for low observed $Q_{\min} < 1.0\,\mathrm{m}^3/\mathrm{s}$ on `MRC_StateBased.png`.

## [15.7.0]
### Changed
- Reorganized per-river figures into a strict **3-folder layout** (`01_Shared_Figures/`, `02_Recession_Cycles/`, `03_Water_Year_Analysis/`) with zero loose PNGs in `Figures/`.
- Unified Cycle MRC and Cycle BFAST without seasonal plot splits; added 2,000-iteration Cycle-Block Bootstrap CIs (`05_Bootstrap_CI.png`).
