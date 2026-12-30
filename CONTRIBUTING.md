# Contributing to Recession Curves

Contributions that improve hydrological accuracy, numerical robustness, test coverage, or documentation are welcome.

## Development Setup
```bash
git clone https://github.com/M-Zameni/streamflow-recession-analysis.git
cd streamflow-recession-analysis
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Tests & Verification
```bash
# Run automated unit and smoke tests
pytest -v

# Run pipeline on the bundled 18-year synthetic sample river
python main.py --input-dir data/sample --results-dir results_sample --fast --keep-cycle-plots
```

## Pull Request Guidelines
1. Keep the pipeline **100% streamflow-only** (requiring only daily `Date` and `Streamflow` inputs).
2. Preserve the strict **3-folder `Figures/` hierarchy** (`01_Shared_Figures/`, `02_Recession_Cycles/`, `03_Water_Year_Analysis/`) with zero loose files inside `Figures/`.
3. Ensure `pytest` passes cleanly across supported Python versions (`>=3.10`).
4. Document any new configurable threshold in `src/recession_curves/config.py` and update `docs/TECHNICAL_REPORT.md`.
