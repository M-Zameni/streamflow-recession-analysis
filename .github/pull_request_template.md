## Summary
Describe the hydrological or engineering changes introduced in this pull request.

## Verification Checklist
- [ ] Pipeline remains 100% streamflow-only (`Date`, `Streamflow`).
- [ ] Preserves the strict 3-folder `Figures/` hierarchy (`01_Shared_Figures/`, `02_Recession_Cycles/`, `03_Water_Year_Analysis/`).
- [ ] `pytest -v` passes locally with zero failures.
- [ ] Updated `docs/TECHNICAL_REPORT.md` / `CHANGELOG.md` if parameters or outputs changed.
