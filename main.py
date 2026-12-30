"""
End-to-end execution entry point for Recession Curves, Yearly Water-Year Cycles,
Combined Water-Year Linear Recession Figures, Within-Year Breakpoints,
Multi-Year BFAST, and Baseflow Separation (v15.8).
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))


from recession_curves.config import CYCLE_BFAST_CONFIG, INPUT_DIR, PLOTTING_CONFIG, RESULTS_DIR
from recession_curves.data_loader import iter_river_files, load_river_workbook
from recession_curves.data_validation import (
    prepare_validated_data,
    print_validation_report,
    save_validation_report,
)
from recession_curves.peak_selection import identify_dynamic_peaks
from recession_curves.regulation_screening import process_regulation_screening
from recession_curves.candidate_search import (
    plot_complete_hydrograph,
    process_recession_intervals,
    safe_filename,
)
from recession_curves.baseflow_detection import process_baseflow_windows
from recession_curves.alpha_estimation import process_alpha_estimates
from recession_curves.mrc_analysis import process_mrc_analysis
from recession_curves.baseflow_contribution import process_baseflow_contribution
from recession_curves.bfast_and_cycles import determine_water_year_start_month, process_bfast_and_cycles
from recession_curves.cycle_recession_analysis import process_cycle_recession_analysis
from recession_curves.reporting import process_river_reporting


def process_river(
    river_name: str,
    raw_data: pd.DataFrame,
    results_root: Path = RESULTS_DIR,
    fast_plots: bool = False,
    keep_cycle_plots: bool = False,
    individual_event_plots: bool = False,
    export_pdf: bool = PLOTTING_CONFIG.export_vector_pdf,
    max_event_plots: int | None = PLOTTING_CONFIG.max_event_plots_per_river,
    bfast_min_years: int = CYCLE_BFAST_CONFIG.bfast_min_segment_years,
    water_year_start: int | str = CYCLE_BFAST_CONFIG.water_year_start_month,
) -> dict:
    """Run all 8 production analysis stages for a single river station."""
    print("\n" + "=" * 74)
    print(f"PROCESSING RIVER: {river_name}")
    print("=" * 74)

    river_folder_name = safe_filename(Path(str(river_name)).stem)
    river_output_directory = Path(results_root) / river_folder_name
    tables_directory = river_output_directory / "Tables"
    figures_directory = river_output_directory / "Figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    # STAGE 0: DATA VALIDATION, SAFE PREPARATION & WATER-YEAR DEFINITION
    print("\nSTAGE 0: DATA VALIDATION & PREPARATION")
    data, validation_report = prepare_validated_data(raw_data)
    print_validation_report(river_name, validation_report)
    save_validation_report(river_name, validation_report, tables_directory)
    valid_pos_df = data.dropna(subset=["Date", "Streamflow"])
    wy_start_month, wy_source = determine_water_year_start_month(valid_pos_df, configured=water_year_start)
    print(f"✔ Scientific Water Year: starts month {wy_start_month} [{wy_source}] (applied uniformly across all stages)")

    # STAGE 1: DYNAMIC PEAK IDENTIFICATION
    print("\nSTAGE 1: DYNAMIC PEAK IDENTIFICATION")
    peaks = identify_dynamic_peaks(data)
    print(f"✔ Identified {len(peaks)} candidate hydrograph peaks")

    # STAGE 1B: AUTOMATED FLOW-REGULATION & HYDROPOWER-PEAKING SCREENING
    print("\nSTAGE 1B: FLOW-REGULATION & HYDROPOWER-PEAKING SCREENING")
    regulation_summary = process_regulation_screening(
        river_name=river_name,
        data=data,
        peaks=peaks,
        results_directory=river_output_directory,
        wy_start_month=wy_start_month,
    )

    # STAGE 2: EVENT-SCALE RECESSION INTERVAL IDENTIFICATION
    print("\nSTAGE 2: EVENT-SCALE RECESSION INTERVAL IDENTIFICATION")
    interval_summary = process_recession_intervals(
        river_name=river_name,
        data=data,
        peaks=peaks,
        river_output_directory=river_output_directory,
        plot_four_year=False,  # Plotted right after Stage 3 with screened recession windows overlaid
        plot_individual=(individual_event_plots and not fast_plots),
        max_event_plots=max_event_plots,
    )
    intervals = interval_summary["Intervals"]
    print(
        f"✔ Intervals built: {interval_summary['Total_Intervals']} total, "
        f"{interval_summary['Selected_Intervals']} >= minimum duration"
    )

    # STAGE 3: EVENT-SCALE BASEFLOW WINDOW DETECTION
    print("\nSTAGE 3: EVENT-SCALE BASEFLOW WINDOW DETECTION")
    baseflow_summary = process_baseflow_windows(
        river_name=river_name,
        data=data,
        intervals=intervals,
        results_directory=river_output_directory,
        plot_windows=(individual_event_plots and not fast_plots),
        max_event_plots=max_event_plots,
    )
    if PLOTTING_CONFIG.plot_four_year_hydrographs:
        bw_path = Path(baseflow_summary["table_path"])
        bw_df_plot = pd.read_csv(bw_path) if bw_path.exists() else pd.DataFrame()
        hydro_qa_dir = figures_directory / "01_Shared_Figures" / "Hydrograph_Windows"
        hydro_qa_dir.mkdir(parents=True, exist_ok=True)
        plot_complete_hydrograph(
            data=data,
            peaks=peaks,
            intervals=intervals,
            output_directory=hydro_qa_dir,
            river_name=river_name,
            accepted_windows=bw_df_plot,
        )

    # STAGE 4: ALPHA ESTIMATION & YEARLY ALPHA SUMMARY
    print("\nSTAGE 4: ALPHA ESTIMATION & YEARLY SUMMARY")
    alpha_summary = process_alpha_estimates(
        river_name=river_name,
        data=data,
        results_directory=river_output_directory,
        wy_start_month=wy_start_month,
    )

    # STAGE 5: MASTER RECESSION CURVE & EVENT-LEVEL BOOTSTRAP CI
    print("\nSTAGE 5: MASTER RECESSION CURVE (MRC) & EVENT BOOTSTRAP CI")
    mrc_summary = process_mrc_analysis(
        river_name=river_name,
        data=data,
        results_directory=river_output_directory,
        wy_start_month=wy_start_month,
    )

    # STAGE 6: CONTINUOUS BASEFLOW SEPARATION & UNCERTAINTY
    print("\nSTAGE 6: CONTINUOUS BASEFLOW SEPARATION & CONTRIBUTION ANALYSIS")
    contribution_summary = process_baseflow_contribution(
        river_name=river_name,
        data=data,
        results_directory=river_output_directory,
        mrc_summary=mrc_summary,
        wy_start_month=wy_start_month,
        plot_recessions=(individual_event_plots and not fast_plots),
        max_event_plots=max_event_plots,
    )

    # STAGE 7: WATER-YEAR CYCLES, COMBINED LINEAR WY RECESSION PLOTS & BFAST
    print("\nSTAGE 7: WATER-YEAR CYCLES, COMBINED LINEAR RECESSIONS & BFAST")
    bfast_cycle_summary = process_bfast_and_cycles(
        river_name=river_name,
        results_directory=river_output_directory,
        bfast_min_years=bfast_min_years,
        water_year_start=wy_start_month,
        plot_wy_recessions=False if fast_plots else PLOTTING_CONFIG.plot_water_year_recessions,
        export_pdf=export_pdf,
    )

    # STAGE 7B: CONTINUOUS HYDROLOGICAL CYCLE RECESSIONS, CYCLE MRC & IRREGULAR-TIME CYCLE BFAST
    print("\nSTAGE 7B: CONTINUOUS CYCLE RECESSIONS, CYCLE MRC & IRREGULAR-TIME CYCLE BFAST")
    cycle_rec_summary = process_cycle_recession_analysis(
        river_name=river_name,
        results_directory=river_output_directory,
        wy_start_month=wy_start_month,
        generate_plots=True,
        plot_individual_cycles=(not fast_plots) or keep_cycle_plots,
        export_pdf=export_pdf,
    )

    # STAGE 8: OVERALL LINEAR HYDROGRAPH & CONSOLIDATED EXCEL WORKBOOK
    print("\nSTAGE 8: REPORTING & EXCEL DASHBOARD EXPORT")
    report_summary = process_river_reporting(
        river_name=river_name,
        data=data,
        results_directory=river_output_directory,
    )

    wy_cycles_csv = river_output_directory / "Tables" / "water_year_baseflow_cycles.csv"
    alpha_csv = river_output_directory / "Tables" / "alpha_estimates.csv"
    ann_csv = river_output_directory / "Tables" / "annual_recession_summary.csv"
    comp_wys_set = set(pd.read_csv(wy_cycles_csv)["Water_Year"].dropna().astype(int).tolist()) if wy_cycles_csv.exists() else set()
    tot_wys_cnt = int(pd.read_csv(ann_csv)["Water_Year"].nunique()) if ann_csv.exists() else len(comp_wys_set)
    ev_wys_set = set()
    if alpha_csv.exists():
        _ae_tmp = pd.read_csv(alpha_csv)
        if not _ae_tmp.empty and "Status" in _ae_tmp.columns and "Water_Year" in _ae_tmp.columns:
            ev_wys_set = set(_ae_tmp[_ae_tmp["Status"].eq("Success")]["Water_Year"].dropna().astype(int).tolist())
    complete_wy_cov_str = f"{len(ev_wys_set.intersection(comp_wys_set))}/{len(comp_wys_set)}" if comp_wys_set else "0/0"
    total_wy_cov_str = f"{len(ev_wys_set)}/{tot_wys_cnt}" if tot_wys_cnt else "0/0"

    return {
        "River": river_name,
        "Days": validation_report["cleaned_observations"],
        "Completeness_%": round(validation_report["completeness_percent"], 2),
        "Peaks": len(peaks),
        "Event_Windows_Total": baseflow_summary["detected_count"],
        "Slow_Recessions": contribution_summary["Slow_Recessions"],
        "Intermediate_Recessions": contribution_summary["Intermediate_Recessions"],
        "Fast_Recessions": contribution_summary["Fast_Recessions"],
        "LowQ_Slow_Recessions": contribution_summary["LowQ_Slow_Recessions"],
        "Discontinuity_Flagged_Events": alpha_summary["Discontinuity_Flagged_Events"],
        "VogelKroll_LowFlow_Windows": baseflow_summary["lowflow_vk_count"],
        "Regulation_Status": regulation_summary.get("Regulation_Status"),
        "Hydropeaking_Flag": regulation_summary.get("Hydropeaking_Flag"),
        "WE_LowFlow_Shift_%": regulation_summary.get("WE_LowFlow_Shift_%"),
        "WE_WK_MW_p": regulation_summary.get("WE_WK_MW_p"),
        "LowFlow_Peak_Weekday_Frac_%": regulation_summary.get("LowFlow_Peak_Weekday_Frac_%"),
        "LowFlow_Peak_Binom_p": regulation_summary.get("LowFlow_Peak_Binom_p"),
        "LowFlow_RBI_Q30": regulation_summary.get("LowFlow_RBI_Q30"),
        "Flat_Plateau_Runs": regulation_summary.get("Flat_Plateau_Runs"),
        "Deep_Drought_Windows": baseflow_summary["deep_drought_count"],
        "Prolonged_HighFlow_Windows": baseflow_summary.get("prolonged_highflow_count", 0),
        "Complete_WYs_With_Events": complete_wy_cov_str,
        "Total_WYs_With_Events": total_wy_cov_str,
        "Median_Event_Alpha": alpha_summary["Median_Alpha"],
        "Deep_Drought_Median_Alpha": alpha_summary["Deep_Drought_Median_Alpha"],
        "Event_Median_BN_b": alpha_summary.get("Event_Median_BN_b"),
        "Alpha_GW_LowerEnvelope": mrc_summary.get("Alpha_GW_LowerEnvelope"),
        "Recession_Constant_k_GW": mrc_summary.get("Recession_Constant_k_GW"),
        "Half_Life_GW_Days": mrc_summary.get("Half_Life_GW_Days"),
        "GW_CI_5": mrc_summary.get("GW_CI_5_percent"),
        "GW_CI_95": mrc_summary.get("GW_CI_95_percent"),
        "GW_BC_CI_5": mrc_summary.get("GW_BC_CI_5_percent"),
        "GW_BC_CI_95": mrc_summary.get("GW_BC_CI_95_percent"),
        "GW_BN_a": mrc_summary.get("GW_BN_a"),
        "GW_BN_b": mrc_summary.get("GW_BN_b"),
        "GW_BN_R2": mrc_summary.get("GW_BN_R2"),
        "MRC_Source": mrc_summary.get("MRC_Source"),
        "Alpha_MRC_TimeBased": mrc_summary["Alpha_MRC_TimeBased"],
        "Alpha_MRC_StateBased": mrc_summary["Alpha_MRC_StateBased"],
        "MRC_BN_a": mrc_summary.get("MRC_BN_a"),
        "MRC_BN_b": mrc_summary.get("MRC_BN_b"),
        "MRC_BN_R2": mrc_summary.get("MRC_BN_R2"),
        "Alpha_MRC_CI_5": mrc_summary["CI_5_percent"],
        "Alpha_MRC_CI_95": mrc_summary["CI_95_percent"],
        "Rolling_Alpha_MK_p": mrc_summary.get("Rolling_Alpha_MK_p"),
        "Rolling_Alpha_Trend": mrc_summary.get("Rolling_Alpha_Trend"),
        "Rolling_NonOverlap_MK_p_Max": mrc_summary.get("Rolling_NonOverlap_MK_p_Max"),
        "Rolling_Partial_Trend_p_CtrlPairs": mrc_summary.get("Rolling_Partial_Trend_p_CtrlPairs"),
        "BFI_RecCurve_Linear_%": contribution_summary["BFI_RecCurve_Linear_%"],
        "BFI_RecCurve_Linear_CI_Low_%": contribution_summary["BFI_RecCurve_Linear_CI_Low_%"],
        "BFI_RecCurve_Linear_CI_High_%": contribution_summary["BFI_RecCurve_Linear_CI_High_%"],
        "BFI_Wittenberg_Nonlinear_%": contribution_summary["BFI_Wittenberg_Nonlinear_%"],
        "BFI_Eckhardt_%": contribution_summary["BFI_Eckhardt_%"],
        "BFI_Eckhardt_CI_Low_%": contribution_summary["BFI_Eckhardt_CI_Low_%"],
        "BFI_Eckhardt_CI_High_%": contribution_summary["BFI_Eckhardt_CI_High_%"],
        "BFI_LH_RecCal_%": contribution_summary["BFI_LH_RecCal_%"],
        "LH_RecCal_Beta_Star": contribution_summary["LH_RecCal_Beta_Star"],
        "BFI_Ensemble_7Method_Mean_%": contribution_summary["BFI_Ensemble_Mean_%"],
        "BFI_Ensemble_7Method_Std_%": contribution_summary["BFI_Ensemble_Std_%"],
        "Best_StrictBF_Method": contribution_summary["Best_StrictBF_Method"],
        "Best_StrictBF_KGE": contribution_summary["Best_StrictBF_KGE"],
        "Water_Year_Start_Month": bfast_cycle_summary["Water_Year_Start_Month"],
        "Complete_Water_Years": bfast_cycle_summary["Complete_Water_Years"],
        "Water_Year_Recession_Figures": bfast_cycle_summary["Water_Year_Recession_Figures"],
        "Water_Year_Curves_Plotted": bfast_cycle_summary["Water_Year_Curves_Plotted"],
        "Median_WY_Drawdown_Days": bfast_cycle_summary["Median_WY_Drawdown_Days"],
        "Median_WY_Alpha": bfast_cycle_summary["Median_WY_Alpha"],
        "Median_WY_R2": bfast_cycle_summary["Median_WY_R2"],
        "Median_WY_RawEnv_Alpha": bfast_cycle_summary["Median_WY_RawEnv_Alpha"],
        "Median_WY_RawEnv_R2": bfast_cycle_summary["Median_WY_RawEnv_R2"],
        "BFAST_Min_Years": bfast_cycle_summary["BFAST_Min_Segment_Years"],
        "Median_WY_BFI_RecCurve_%": bfast_cycle_summary["Median_WY_BFI_RecCurve_%"],
        "BFAST_RecCurve_Breakpoints": bfast_cycle_summary["BFAST_RecCurve_Breakpoints"],
        "BFAST_RecCurve_BIC_MA_Wt": bfast_cycle_summary["BFAST_RecCurve_BIC_MA_Wt"],
        "BFAST_Baseflow_Breakpoints": bfast_cycle_summary["BFAST_Baseflow_Breakpoints"],
        "BFAST_Baseflow_BIC_MA_Wt": bfast_cycle_summary["BFAST_Baseflow_BIC_MA_Wt"],
        "BFAST_BFI_Breakpoints": bfast_cycle_summary["BFAST_BFI_Breakpoints"],
        "Median_WY_R2_Nonlinear": bfast_cycle_summary.get("Median_WY_R2_Nonlinear"),
        "Median_WY_Wittenberg_b": bfast_cycle_summary.get("Median_WY_Wittenberg_b"),
        "BFAST_Streamflow_Breakpoints": bfast_cycle_summary.get("BFAST_Streamflow_Breakpoints"),
        "BFAST_BFI_RecCurve_MK_Trend": bfast_cycle_summary.get("BFAST_BFI_RecCurve_MK_Trend"),
        "BFAST_BFI_RecCurve_Logit_MK_p": bfast_cycle_summary.get("BFAST_BFI_RecCurve_Logit_MK_p"),
        "BFAST_Alpha_GW_Breakpoints": bfast_cycle_summary["BFAST_Alpha_Breakpoints"],
        "BFAST_Alpha_GW_Status": bfast_cycle_summary["BFAST_Alpha_Status"],
        "BFAST_Alpha_GW_BIC_MA_Wt": bfast_cycle_summary["BFAST_Alpha_BIC_MA_Wt"],
        "BFAST_Alpha_GW_MK_Trend": bfast_cycle_summary["BFAST_Alpha_MK_Trend"],
        "BFAST_Alpha_Median_Breakpoints": bfast_cycle_summary.get("BFAST_Alpha_Median_Breakpoints"),
        "BFAST_Alpha_Median_Status": bfast_cycle_summary.get("BFAST_Alpha_Median_Status"),
        "BFAST_Alpha_Median_BIC_MA_Wt": bfast_cycle_summary.get("BFAST_Alpha_Median_BIC_MA_Wt"),
        "BFAST_Alpha_Median_MK_Trend": bfast_cycle_summary.get("BFAST_Alpha_Median_MK_Trend"),
        "Median_WY_ETS_Alpha_GW": bfast_cycle_summary["Median_WY_ETS_Alpha_GW"],
        "WY_BFAST_Alpha_ETS_Breaks": bfast_cycle_summary.get("WY_BFAST_Alpha_ETS_Breaks", ""),
        "WY_BFAST_Alpha_ETS_LvlStep": bfast_cycle_summary.get("WY_BFAST_Alpha_ETS_LvlStep", ""),
        "WY_BFAST_Alpha_ETS_MK_Trend": bfast_cycle_summary.get("WY_BFAST_Alpha_ETS_MK_Trend", ""),
        "WY_BFAST_BFI_Eck_Breaks": bfast_cycle_summary.get("WY_BFAST_BFI_Eck_Breaks", ""),
        "WY_BFAST_BFI_Eck_MK_Trend": bfast_cycle_summary.get("WY_BFAST_BFI_Eck_MK_Trend", ""),
        "WY_BFAST_Baseflow_Eck_MK_Trend": bfast_cycle_summary.get("WY_BFAST_Baseflow_Eck_MK_Trend", ""),
        "Hydro_Cycles_Total": cycle_rec_summary.get("Cycles_Analyzed", 0),
        "Hydro_Cycles_Good": cycle_rec_summary.get("Cycles_Good", 0),
        "Hydro_Cycles_CrossWY": cycle_rec_summary.get("Cycles_Crossing_WY_Boundary", 0),
        "Median_Cycle_Alpha_Eckhardt": cycle_rec_summary.get("Median_Cycle_Alpha_Eckhardt"),
        "Median_Cycle_Alpha_RawEnv": cycle_rec_summary.get("Median_Cycle_Alpha_RawEnv"),
        "Median_Cycle_BFI_RecCurve_%": cycle_rec_summary.get("Median_Cycle_BFI_RecCurve_%"),
        "Cycle_MRC_All_Alpha": cycle_rec_summary.get("Cycle_MRC_All_Alpha"),
        "Cycle_MRC_Boot_BC_CI_5": cycle_rec_summary.get("Cycle_MRC_Boot_BC_CI_5"),
        "Cycle_MRC_Boot_BC_CI_95": cycle_rec_summary.get("Cycle_MRC_Boot_BC_CI_95"),
        "Cycle_ETS_GW_Boot_BC_CI_5": cycle_rec_summary.get("Cycle_ETS_GW_Boot_BC_CI_5"),
        "Cycle_ETS_GW_Boot_BC_CI_95": cycle_rec_summary.get("Cycle_ETS_GW_Boot_BC_CI_95"),
        "Cycle_MRC_All_R2_Log": cycle_rec_summary.get("Cycle_MRC_All_R2_Log"),
        "Cycle_MRC_All_NSE": cycle_rec_summary.get("Cycle_MRC_All_NSE"),
        "Cycle_MRC_Spring_Alpha": cycle_rec_summary.get("Cycle_MRC_Spring_Alpha"),
        "Cycle_MRC_Spring_NSE": cycle_rec_summary.get("Cycle_MRC_Spring_NSE"),
        "Cycle_MRC_Autumn_Alpha": cycle_rec_summary.get("Cycle_MRC_Autumn_Alpha"),
        "Cycle_MRC_Autumn_NSE": cycle_rec_summary.get("Cycle_MRC_Autumn_NSE"),
        "Cycle_ETS_P25_Alpha_GW": cycle_rec_summary.get("Cycle_ETS_P25_Alpha_GW"),
        "Cycle_ETS_P25_BN_b": cycle_rec_summary.get("Cycle_ETS_P25_BN_b"),
        "Cycle_ETS_P25_BN_R2": cycle_rec_summary.get("Cycle_ETS_P25_BN_R2"),
        "Cycle_ETS_P25_BN_Reliability": cycle_rec_summary.get("Cycle_ETS_P25_BN_Reliability"),
        "Cycle_BFAST_ETS_GW_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_ETS_GW_MK_Trend"),
        "Cycle_BFAST_ETS_GW_MK_p": cycle_rec_summary.get("Cycle_BFAST_ETS_GW_MK_p"),
        "Cycle_BFAST_Macro_Eck_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_Macro_Eck_MK_Trend"),
        "Cycle_BFAST_ETS_GW_LvlStep": cycle_rec_summary.get("Cycle_BFAST_ETS_GW_LvlStep"),
        "Cycle_BFAST_ETS_Med_LvlStep": cycle_rec_summary.get("Cycle_BFAST_ETS_Med_LvlStep"),
        "Backward_Pinning_Warning": cycle_rec_summary.get("Backward_Pinning_Warning", False),
        "Pinned_Cycles_Count": cycle_rec_summary.get("Pinned_Cycles_Count", 0),
        "Cycle_BFAST_Baseflow_Eckhardt_LvlStep": cycle_rec_summary.get("Cycle_BFAST_Baseflow_Eckhardt_LvlStep"),
        "Cycle_BFAST_Baseflow_Eckhardt_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_Baseflow_Eckhardt_MK_Trend"),
        "Cycle_BFAST_BFI_Eckhardt_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_BFI_Eckhardt_MK_Trend"),
        "Cycle_BFAST_Baseflow_RecCurve_LvlStep": cycle_rec_summary.get("Cycle_BFAST_Baseflow_RecCurve_LvlStep"),
        "Cycle_BFAST_Baseflow_RecCurve_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_Baseflow_RecCurve_MK_Trend"),
        "Cycle_BFAST_BFI_RecCurve_MK_Trend": cycle_rec_summary.get("Cycle_BFAST_BFI_RecCurve_MK_Trend"),
        "Workbook_RelPath": str(Path(report_summary["Workbook_Path"]).relative_to(Path(results_root).resolve())),
        "Shared_Figures_RelPath": str((figures_directory / "01_Shared_Figures").resolve().relative_to(Path(results_root).resolve())),
        "Recession_Cycles_RelPath": str((figures_directory / "02_Recession_Cycles").resolve().relative_to(Path(results_root).resolve())),
        "Water_Year_Figures_RelPath": str((figures_directory / "03_Water_Year_Analysis").resolve().relative_to(Path(results_root).resolve())),
        "Output_RelDir": str(river_output_directory.resolve().relative_to(Path(results_root).resolve())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated River Streamflow Recession Curve, Water-Year Combined Linear Plots & BFAST Analysis (v15.8)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
        help="Directory containing input Excel/CSV streamflow files.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory where river results and project_summary.csv are written.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip Water-Year composites, per-event plots, and per-cycle plots (keeps all 3 summary figure folders and Tables/).",
    )
    parser.add_argument(
        "--keep-cycle-plots",
        action="store_true",
        help="When using --fast, still save individual per-cycle PNGs into Figures/02_Recession_Cycles/Individual_Cycles/.",
    )
    parser.add_argument(
        "--export-pdf",
        action="store_true",
        help="Also export publication-ready 300-DPI vector PDFs for Water-Year Overview & Recession figures.",
    )
    parser.add_argument(
        "--individual-event-plots",
        action="store_true",
        help="Also generate standalone linear PNGs for every single recession curve & interval (no cap by default).",
    )
    parser.add_argument(
        "--max-event-plots",
        type=int,
        default=PLOTTING_CONFIG.max_event_plots_per_river,
        help="Optional cap on standalone per-event PNGs when --individual-event-plots is used (default: None = all).",
    )
    parser.add_argument(
        "--bfast-min-years",
        type=int,
        default=CYCLE_BFAST_CONFIG.bfast_min_segment_years,
        help="Minimum spacing (in years) between consecutive BFAST breakpoints (default: 2; use 1 for 1-year spacing).",
    )
    parser.add_argument(
        "--water-year-start",
        default=str(CYCLE_BFAST_CONFIG.water_year_start_month),
        help="Water-Year start month ('auto' or integer 1-12, e.g., 10 for Oct 1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    river_summaries = []
    failed_rivers = []

    print("\n" + "=" * 74)
    print("GROUNDWATER, WATER-YEAR RECESSION & BFAST ANALYSIS PIPELINE (v15.8)")
    print("=" * 74)

    for river_name, file_path in iter_river_files(args.input_dir):
        try:
            raw_data = load_river_workbook(file_path)
            summary = process_river(
                river_name=river_name,
                raw_data=raw_data,
                results_root=results_dir,
                fast_plots=args.fast,
                keep_cycle_plots=args.keep_cycle_plots,
                individual_event_plots=args.individual_event_plots,
                export_pdf=args.export_pdf,
                max_event_plots=args.max_event_plots,
                bfast_min_years=args.bfast_min_years,
                water_year_start=args.water_year_start,
            )
            river_summaries.append(summary)
        except Exception as error:
            print("\n" + "!" * 74)
            print(f"PROCESSING FAILED: {river_name} ({file_path.name})")
            print(f"Reason: {error}")
            traceback.print_exc()
            print("!" * 74)
            failed_rivers.append({
                "River": river_name,
                "File": str(file_path),
                "Error": str(error),
            })

    print("\n" + "=" * 74)
    print("PROJECT PROCESSING SUMMARY")
    print("=" * 74)
    print(f"Successfully processed rivers: {len(river_summaries)}")
    print(f"Failed rivers:                 {len(failed_rivers)}")

    if river_summaries:
        summary_table = pd.DataFrame(river_summaries)
        summary_file = results_dir / "project_summary.csv"
        summary_table.to_csv(summary_file, index=False, encoding="utf-8-sig")
        print(f"\nProject summary saved to: {summary_file}")
        print("\nPROCESSED & SUCCESSFUL RIVERS:")
        for idx_r, s in enumerate(river_summaries, start=1):
            print(
                f"  {idx_r:3d}. {s['River']} — OK "
                f"({s.get('Hydro_Cycles_Total', 0)} cycles, {s.get('Event_Windows_Total', 0)} events, {s.get('Regulation_Status', 'N/A')})"
            )

    failed_file = results_dir / "failed_rivers.csv"
    if failed_rivers:
        failed_table = pd.DataFrame(failed_rivers)
        failed_table.to_csv(failed_file, index=False, encoding="utf-8-sig")
        print(f"\nFAILED RIVERS (report saved to {failed_file}):")
        for idx_f, f_item in enumerate(failed_rivers, start=1):
            print(f"  {idx_f:3d}. {f_item['River']} — FAILED ({f_item['Error']})")
    elif failed_file.exists():
        failed_file.unlink()


if __name__ == "__main__":
    main()
