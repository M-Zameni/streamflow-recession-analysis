"""End-to-end smoke test, bootstrap CI audit, and 3-folder verification for v15.8.1."""

from __future__ import annotations

from pathlib import Path
import sys

import openpyxl
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import recession_curves
from main import process_river
from recession_curves.data_loader import load_river_workbook


def test_package_version() -> None:
    assert recession_curves.__version__ == "15.8.1"


def test_end_to_end_sample_river(tmp_path: Path) -> None:
    sample_csv = REPO_ROOT / "data" / "sample" / "sample_synthetic_river.csv"
    assert sample_csv.exists(), "Bundled synthetic sample river is missing."

    raw_df = load_river_workbook(sample_csv)
    summary = process_river(
        river_name="SAMPLE_RIVER",
        raw_data=raw_df,
        results_root=tmp_path,
        fast_plots=True,
        keep_cycle_plots=False,
        export_pdf=False,
    )

    assert summary["River"] == "SAMPLE_RIVER"
    assert summary["Completeness_%"] == 100.0
    assert summary["Complete_Water_Years"] >= 16
    assert summary["Hydro_Cycles_Total"] >= 16
    assert summary["Alpha_GW_LowerEnvelope"] > 0

    # Verify Cycle-Block Bootstrap BC CIs strictly bracket their point estimates
    assert summary["Cycle_MRC_Boot_BC_CI_5"] <= summary["Cycle_MRC_All_Alpha"] <= summary["Cycle_MRC_Boot_BC_CI_95"]
    assert summary["Cycle_ETS_GW_Boot_BC_CI_5"] <= summary["Cycle_ETS_P25_Alpha_GW"] <= summary["Cycle_ETS_GW_Boot_BC_CI_95"]

    river_out = tmp_path / "SAMPLE_RIVER"
    fig_dir = river_out / "Figures"
    tab_dir = river_out / "Tables"

    # Strict 3-folder figure architecture (zero loose PNGs in Figures/)
    assert sorted(p.name for p in river_out.iterdir()) == ["Figures", "Tables"]
    assert [p.name for p in fig_dir.iterdir() if p.is_file()] == []
    assert sorted(p.name for p in fig_dir.iterdir() if p.is_dir()) == [
        "01_Shared_Figures",
        "02_Recession_Cycles",
        "03_Water_Year_Analysis",
    ]

    # Verify core v15.8.1 figures in all 3 folders
    assert (fig_dir / "01_Shared_Figures" / "MRC_TimeBased.png").exists()
    assert (fig_dir / "01_Shared_Figures" / "MRC_StateBased.png").exists()
    assert (fig_dir / "02_Recession_Cycles" / "01_Recession_Cycles.png").exists()
    assert (fig_dir / "02_Recession_Cycles" / "02_Alpha_BFAST.png").exists()
    assert (fig_dir / "02_Recession_Cycles" / "03_Baseflow_BFAST.png").exists()
    assert (fig_dir / "02_Recession_Cycles" / "04_Cycle_MRC.png").exists()
    assert (fig_dir / "02_Recession_Cycles" / "05_Bootstrap_CI.png").exists()
    assert (fig_dir / "03_Water_Year_Analysis" / "WY_Alpha_BFAST.png").exists()
    assert (fig_dir / "03_Water_Year_Analysis" / "WY_Baseflow_BFAST.png").exists()

    # Verify Water-Year BFAST CSV and 27-sheet Excel workbook
    wy_bf = pd.read_csv(tab_dir / "water_year_bfast_summary.csv")
    assert not wy_bf.empty
    assert "WY_ETS_Alpha_GW" in set(wy_bf["Series"])

    wb = openpyxl.load_workbook(tab_dir / "Recession_All_Results.xlsx", read_only=True)
    assert len(wb.sheetnames) == 27
    assert "Water_Year_BFAST" in wb.sheetnames
    wb.close()
