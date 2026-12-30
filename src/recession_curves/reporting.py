"""
Stage 8: Overall linear hydrographs and consolidated, self-documenting 26-sheet
Excel reporting workbook (v15.8 — Publication-Grade Report Edition).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .config import (
    ANALYSIS_CONFIG,
    BASEFLOW_CONFIG,
    CYCLE_BFAST_CONFIG,
    CYCLE_RECESSION_CONFIG,
    INPUT_CONFIG,
    PEAK_CONFIG,
    PLOTTING_CONFIG,
    REGULATION_CONFIG,
    RECESSION_CONFIG,
    SEPARATION_CONFIG,
)


FIGURE_DPI = PLOTTING_CONFIG.figure_dpi


def plot_overall_hydrographs(
    river_name: str,
    data: pd.DataFrame,
    figures_directory: Path,
    tables_directory: Path,
) -> None:
    """Save full-record linear hydrograph overlaying streamflow and separated baseflow."""
    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)

    working = data.copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")
    working = working.dropna(subset=["Date", "Streamflow"]).sort_values("Date")
    if working.empty:
        return

    sep_path = Path(tables_directory) / "daily_baseflow_separation.csv"
    sep_df = None
    if sep_path.exists():
        sep_df = pd.read_csv(sep_path)
        sep_df["Date"] = pd.to_datetime(sep_df["Date"], errors="coerce")

    scales = ("linear", "log") if PLOTTING_CONFIG.include_log_plots else ("linear",)
    for scale in scales:
        fig, ax = plt.subplots(figsize=(14, 5.2))
        if scale == "log":
            sub = working[working["Streamflow"] > 0]
            ax.plot(sub["Date"], sub["Streamflow"], color="steelblue", lw=0.75, label="Total streamflow")
            if sep_df is not None and "Q_Base_RecCurve_Linear" in sep_df.columns:
                sb = sep_df[sep_df["Q_Base_RecCurve_Linear"] > 0]
                ax.plot(sb["Date"], sb["Q_Base_RecCurve_Linear"], color="navy", lw=0.95, alpha=0.85, label="Linear RecCurve baseflow (Collischonn–Fan 2013)")
            if sep_df is not None and "Q_Base_Eckhardt" in sep_df.columns:
                sb = sep_df[sep_df["Q_Base_Eckhardt"] > 0]
                ax.plot(sb["Date"], sb["Q_Base_Eckhardt"], color="darkgreen", ls="--", lw=0.85, alpha=0.80, label="Eckhardt baseflow")
            ax.set_yscale("log")
            ax.set_ylabel("Discharge (log scale)")
            out_name = "Overall_Hydrograph_Log.png"
        else:
            ax.plot(working["Date"], working["Streamflow"], color="steelblue", lw=0.75, label="Total streamflow")
            if sep_df is not None and "Q_Base_RecCurve_Linear" in sep_df.columns:
                ax.fill_between(sep_df["Date"], 0, sep_df["Q_Base_RecCurve_Linear"], color="steelblue", alpha=0.18, label="Linear RecCurve baseflow (Collischonn–Fan 2013)")
                ax.plot(sep_df["Date"], sep_df["Q_Base_RecCurve_Linear"], color="navy", lw=0.95, alpha=0.85)
            if sep_df is not None and "Q_Base_Eckhardt" in sep_df.columns:
                ax.plot(sep_df["Date"], sep_df["Q_Base_Eckhardt"], color="darkgreen", ls="--", lw=0.85, alpha=0.80, label="Eckhardt baseflow")
            ax.set_ylabel("Discharge (m³/s)")
            out_name = "Overall_Hydrograph_Linear.png"

        ax.set_xlim(working["Date"].min(), working["Date"].max())
        ax.set_xlabel("Date")
        ax.set_title(f"{river_name} – Full-Record Daily Hydrograph ({scale.capitalize()} Scale)")
        ax.grid(True, which="both", alpha=0.3)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(figures_directory / out_name, dpi=FIGURE_DPI)
        plt.close(fig)


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _style_worksheet(ws, is_dashboard: bool = False) -> None:
    """Apply clean header styling, freeze panes, auto-filter, and auto column widths."""
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    zebra_fill = PatternFill(start_color="F5F8FC", end_color="F5F8FC", fill_type="solid")

    max_row = ws.max_row
    max_col = ws.max_column
    if max_row == 0 or max_col == 0:
        return

    for col in range(1, max_col + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in range(2, max_row + 1):
        if row % 2 == 1:
            for col in range(1, max_col + 1):
                ws.cell(row=row, column=col).fill = zebra_fill

    if is_dashboard and max_col >= 2:
        for row in range(2, max_row + 1):
            label = str(ws.cell(row=row, column=1).value or "")
            val_cell = ws.cell(row=row, column=2)
            v = val_cell.value
            if isinstance(v, (int, np.integer)):
                val_cell.number_format = "#,##0"
            elif isinstance(v, (float, np.floating)):
                if any(k in label for k in ("%", "Days", "days", "Half-Life", "Duration")):
                    val_cell.number_format = "0.00"
                elif any(k in label for k in ("R²", "Exponent b", "CV")):
                    val_cell.number_format = "0.000"
                elif any(k in label for k in ("α", "Alpha", "k_GW", "Constant", "Tau")):
                    val_cell.number_format = "0.0000"
                else:
                    val_cell.number_format = "0.000"

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(max_col)}{max_row}"

    for col in range(1, max_col + 1):
        col_letter = get_column_letter(col)
        best_len = 10
        for row in range(1, min(max_row, 80) + 1):
            val = ws.cell(row=row, column=col).value
            if val is not None:
                best_len = max(best_len, min(len(str(val)) + 3, 56))
        ws.column_dimensions[col_letter].width = best_len


def _add_dashboard_charts(wb) -> None:
    """Embed native Excel charts on the Dashboard sheet referencing Water_Year_Cycles."""
    if "Dashboard" not in wb.sheetnames:
        return
    ws_dash = wb["Dashboard"]

    if "Water_Year_Cycles" in wb.sheetnames:
        ws_wy = wb["Water_Year_Cycles"]
        if ws_wy.max_row >= 3:
            headers = {ws_wy.cell(row=1, column=c).value: c for c in range(1, ws_wy.max_column + 1)}
            wy_col = headers.get("Water_Year")
            reclin_bfi_col = headers.get("WY_BFI_RecCurve_Linear_%")
            eck_bfi_col = headers.get("WY_BFI_%")
            alpha_eck_col = headers.get("Alpha_WY_Drawdown")
            alpha_raw_col = headers.get("Alpha_WY_RawEnvelope")
            alpha_ets_col = headers.get("WY_ETS_Alpha_GW")

            if wy_col and (reclin_bfi_col or eck_bfi_col):
                chart1 = LineChart()
                chart1.title = "Water-Year Estimated Baseflow Contribution (Recession Curve vs. Eckhardt BFI %)"
                chart1.y_axis.title = "Estimated BFI (%)"
                chart1.x_axis.title = "Water Year"
                chart1.style = 10
                chart1.width = 17.5
                chart1.height = 9.0
                cats_ref = Reference(ws_wy, min_col=wy_col, min_row=2, max_row=ws_wy.max_row)
                if reclin_bfi_col:
                    chart1.add_data(Reference(ws_wy, min_col=reclin_bfi_col, min_row=1, max_row=ws_wy.max_row), titles_from_data=True)
                if eck_bfi_col:
                    chart1.add_data(Reference(ws_wy, min_col=eck_bfi_col, min_row=1, max_row=ws_wy.max_row), titles_from_data=True)
                chart1.set_categories(cats_ref)
                ws_dash.add_chart(chart1, "D2")

            if wy_col and any(c is not None for c in (alpha_eck_col, alpha_raw_col, alpha_ets_col)):
                chart2 = LineChart()
                chart2.title = "Water-Year Recession Rates (Seasonal Eckhardt vs. Raw Envelope vs. ETS P25)"
                chart2.y_axis.title = "Recession Rate α (1/day)"
                chart2.x_axis.title = "Water Year"
                chart2.style = 12
                chart2.width = 17.5
                chart2.height = 9.5
                cats_ref2 = Reference(ws_wy, min_col=wy_col, min_row=2, max_row=ws_wy.max_row)
                for col_i in (alpha_eck_col, alpha_raw_col, alpha_ets_col):
                    if col_i:
                        chart2.add_data(Reference(ws_wy, min_col=col_i, min_row=1, max_row=ws_wy.max_row), titles_from_data=True)
                chart2.set_categories(cats_ref2)
                ws_dash.add_chart(chart2, "D22")


def _build_parameters_config_df(wy_start_month: int | None = None) -> pd.DataFrame:
    """Serialize all active dataclass configurations into a reproducible audit table."""
    cfg_groups = [
        ("InputConfig", INPUT_CONFIG),
        ("PeakDetectionConfig", PEAK_CONFIG),
        ("RegulationScreeningConfig", REGULATION_CONFIG),
        ("RecessionDetectionConfig", RECESSION_CONFIG),
        ("BaseflowDetectionConfig", BASEFLOW_CONFIG),
        ("BaseflowSeparationConfig", SEPARATION_CONFIG),
        ("CycleAndBfastConfig", CYCLE_BFAST_CONFIG),
        ("CycleRecessionConfig", CYCLE_RECESSION_CONFIG),
        ("AnalysisConfig", ANALYSIS_CONFIG),
        ("PlottingConfig", PLOTTING_CONFIG),
    ]
    rows = [{"Section": "Pipeline", "Parameter": "Version", "Value": "v15.8"}]
    if wy_start_month is not None:
        rows.append({"Section": "Runtime", "Parameter": "Resolved_Water_Year_Start_Month", "Value": str(wy_start_month)})
    for section_name, cfg_obj in cfg_groups:
        for k, v in asdict(cfg_obj).items():
            rows.append({"Section": section_name, "Parameter": k, "Value": str(v)})
    return pd.DataFrame(rows)


def export_river_workbook(river_name: str, results_directory: Path) -> str:
    """Assemble Tables/Recession_All_Results.xlsx with Dashboard + 19 data sheets + Parameters_Config."""
    tables_directory = Path(results_directory) / "Tables"
    tables_directory.mkdir(parents=True, exist_ok=True)

    validation_df = _read_csv_if_exists(tables_directory / "data_validation_report.csv")
    reg_sum_df = _read_csv_if_exists(tables_directory / "regulation_summary.csv")
    wy_reg_df = _read_csv_if_exists(tables_directory / "water_year_regulation_metrics.csv")
    method_df = _read_csv_if_exists(tables_directory / "baseflow_method_summary.csv")
    annual_df = _read_csv_if_exists(tables_directory / "annual_recession_summary.csv")
    wy_df = _read_csv_if_exists(tables_directory / "water_year_baseflow_cycles.csv")
    wy_bp_df = _read_csv_if_exists(tables_directory / "water_year_breakpoints.csv")
    wy_bfast_df = _read_csv_if_exists(tables_directory / "water_year_bfast_summary.csv")
    yearly_alpha_df = _read_csv_if_exists(tables_directory / "yearly_alpha_summary.csv")
    macro_cycles_df = _read_csv_if_exists(tables_directory / "macro_baseflow_cycles.csv")
    cyc_rec_df = _read_csv_if_exists(tables_directory / "recession_cycles_analysis.csv")
    cyc_mrc_df = _read_csv_if_exists(tables_directory / "recession_cycles_mrc_parameters.csv")
    cyc_bfast_df = _read_csv_if_exists(tables_directory / "recession_cycles_bfast_summary.csv")
    clim_df = _read_csv_if_exists(tables_directory / "monthly_baseflow_climatology.csv")
    bfast_sum_df = _read_csv_if_exists(tables_directory / "bfast_summary.csv")
    bfast_seg_df = _read_csv_if_exists(tables_directory / "bfast_trend_segments.csv")
    interval_df = _read_csv_if_exists(tables_directory / "baseflow_contributions.csv")
    alpha_df = _read_csv_if_exists(tables_directory / "alpha_estimates.csv")
    mrc_params_df = _read_csv_if_exists(tables_directory / "mrc_parameters.csv")
    mrc_pct_df = _read_csv_if_exists(tables_directory / "mrc_percentile_family.csv")
    rolling_df = _read_csv_if_exists(tables_directory / "rolling_recession_nonstationarity.csv")
    mrc_time_df = _read_csv_if_exists(tables_directory / "mrc_time_based_curve.csv")
    mrc_state_df = _read_csv_if_exists(tables_directory / "mrc_state_based_curve.csv")
    boot_dist_df = _read_csv_if_exists(tables_directory / "mrc_bootstrap_distribution.csv")

    resolved_wy_start = None
    if not annual_df.empty and "WY_Start_Month" in annual_df.columns:
        resolved_wy_start = int(annual_df["WY_Start_Month"].iloc[0])

    kpi_rows: list[tuple[str, object]] = [("River Station", river_name)]
    if not validation_df.empty:
        v = validation_df.iloc[0]
        kpi_rows.extend([
            ("Record Period", f"{v.get('start_date', '')} to {v.get('end_date', '')}"),
            ("Daily Observations", int(v.get("cleaned_observations", 0))),
            ("Data Completeness (%)", float(v.get("completeness_percent", np.nan))),
            ("Zero-Flow Days / Negative Masked", f"{int(v.get('zero_streamflow_values', 0))} / {int(v.get('negative_flows_masked_to_nan', 0))}"),
        ])
    if not reg_sum_df.empty:
        rg = reg_sum_df.iloc[0]
        kpi_rows.extend([
            ("Flow-Regulation Classification (v15.8)", str(rg.get("Regulation_Status", ""))),
            ("Weekend vs. Weekday Low-Flow Shift (Q<=Q50, %)", f"{rg.get('WE_LowFlow_Shift_%', np.nan):+.1f}% (p={rg.get('WE_WK_MW_p', np.nan):.2e})"),
            ("Low-Flow Weekday Peak Concentration (%)", f"{rg.get('LowFlow_Peak_Weekday_Frac_%', np.nan):.1f}% (p={rg.get('LowFlow_Peak_Binom_p', np.nan):.2e})"),
            ("Low-Flow Flashiness RBI (Q<=Q30)", float(rg.get("LowFlow_RBI_Q30", np.nan))),
            ("Low-Flow Flat Clamps (Q<=Q30, >=5 d, |dQ|/Q < 0.1%)", f"{int(rg.get('Flat_Plateau_Runs', 0))} runs ({int(rg.get('Flat_Plateau_Total_Days', 0))} d)"),
        ])

    complete_wy_set = set(wy_df["Water_Year"].dropna().astype(int).tolist()) if (not wy_df.empty and "Water_Year" in wy_df.columns) else set()
    total_wy_count = int(annual_df["Water_Year"].nunique()) if (not annual_df.empty and "Water_Year" in annual_df.columns) else len(complete_wy_set)

    if not alpha_df.empty and "Status" in alpha_df.columns:
        ok = alpha_df[alpha_df["Status"].eq("Success")]
        ev_wys = set(ok["Water_Year"].dropna().astype(int).tolist()) if ("Water_Year" in ok.columns and not ok.empty) else set()
        comp_ev_cnt = len(ev_wys.intersection(complete_wy_set))
        wy_cov_str = f"{comp_ev_cnt}/{len(complete_wy_set)} complete WYs ({len(ev_wys)}/{total_wy_count} total)" if complete_wy_set else str(len(ev_wys))
        kpi_rows.extend([
            ("Hydrologically Screened Recessions (v15.8)", int(len(ok))),
            ("Slow Recessions (t½ ≥ 20 d)", int(ok["Recession_Dynamics"].eq("Slow").sum()) if "Recession_Dynamics" in ok.columns else None),
            ("Intermediate Recessions (10–20 d)", int(ok["Recession_Dynamics"].eq("Intermediate").sum()) if "Recession_Dynamics" in ok.columns else None),
            ("Fast Recessions (t½ < 10 d)", int(ok["Recession_Dynamics"].eq("Fast").sum()) if "Recession_Dynamics" in ok.columns else None),
            ("Fit Quality (Good / Moderate / Low)", f"{int(ok['Quality'].eq('Good').sum())} / {int(ok['Quality'].eq('Moderate').sum())} / {int(ok['Quality'].eq('Low').sum())}" if "Quality" in ok.columns else None),
            ("Discontinuity-Flagged Recessions", int(ok["Regime_Discontinuity_Flag"].astype(bool).sum()) if "Regime_Discontinuity_Flag" in ok.columns else None),
            ("Complete Water Years with Screened Events", wy_cov_str),
            ("Median Event Recession Rate α (1/day)", float(ok["Alpha"].median()) if not ok.empty else None),
        ])

    if not mrc_params_df.empty:
        m = mrc_params_df.iloc[0]
        kpi_rows.extend([
            ("Lower-Quantile (P25) ETS Method", m.get("GW_Envelope_Method", "")),
            ("Delayed-Flow Recession Rate α_GW (P25, 1/day)", float(m.get("Alpha_GW_LowerEnvelope", np.nan))),
            ("Recession Constant k_GW (exp(-α_GW))", float(m.get("Recession_Constant_k_GW", np.nan))),
            ("Exponential Half-Life t½ (ln 2 / α_GW, days)", float(m.get("Half_Life_GW_Days", np.nan))),
            ("α_GW 90% WY-Block Bootstrap CI (Percentile)", f"[{m.get('GW_CI_5_percent', 0):.5f}, {m.get('GW_CI_95_percent', 0):.5f}]"),
            ("α_GW 90% WY-Block Bootstrap CI (Bias-Corrected)", f"[{m.get('GW_BC_CI_5_percent', 0):.5f}, {m.get('GW_BC_CI_95_percent', 0):.5f}]"),
            ("Full-Record ETS Lower-Envelope BN Exponent b (GW_BN_b)", float(m.get("GW_BN_b", np.nan))),
            ("Full-Record ETS Lower-Envelope BN R²", float(m.get("GW_BN_R2", np.nan))),
            ("Percentile-Family MRC α (P10 / P25 / P50 / P75 / P90)", f"{m.get('MRC_P10_Alpha', np.nan):.4f} / {m.get('MRC_P25_Alpha', np.nan):.4f} / {m.get('MRC_P50_Alpha', np.nan):.4f} / {m.get('MRC_P75_Alpha', np.nan):.4f} / {m.get('MRC_P90_Alpha', np.nan):.4f}"),
            ("Rolling 2-WY Non-Stationarity (Complete WYs)", f"{int(m.get('Rolling_2yr_Windows', 0))} windows | CV={m.get('Rolling_Alpha_CV', np.nan):.2f} | MK τ={m.get('Rolling_Alpha_MK_Tau', np.nan):+.2f} (p={m.get('Rolling_Alpha_MK_p', np.nan):.3f})"),
            ("Event MRC Source Tier", m.get("MRC_Source", "")),
            ("Event Matching-Strip α_MRC Time-Based (1/day)", float(m.get("Alpha_MRC_TimeBased", np.nan))),
            ("Event α_MRC 90% Event-Bootstrap CI", f"[{m.get('CI_5_percent', 0):.5f}, {m.get('CI_95_percent', 0):.5f}]"),
            ("Event ETS α_MRC State-Based (1/day)", float(m.get("Alpha_MRC_StateBased", np.nan))),
            ("Event-Scale MRC BN Exponent b (MRC_BN_b)", float(m.get("MRC_BN_b", np.nan))),
        ])

    if not method_df.empty:
        reclin = method_df[method_df["Method"].eq("RecCurve_Linear")]
        if not reclin.empty:
            w = reclin.iloc[0]
            kpi_rows.extend([
                ("Linear RecCurve BFI — Collischonn–Fan (2013) (%)", float(w.get("BFI_%", np.nan))),
                ("Linear RecCurve 90% k_GW CI (%)", f"[{w.get('Parametric_CI_Low_%', 0):.2f}%, {w.get('Parametric_CI_High_%', 0):.2f}%]"),
            ])
        wnl = method_df[method_df["Method"].eq("Wittenberg_Nonlinear")]
        if not wnl.empty:
            kpi_rows.append(("Nonlinear Wittenberg (1999) BFI (%)", float(wnl.iloc[0].get("BFI_%", np.nan))))
        avl = method_df[method_df["Method"].eq("LyneHollick_RecCal")]
        if not avl.empty:
            kpi_rows.append(("LH-Cal Recession-Calibrated BFI (%)", float(avl.iloc[0].get("BFI_%", np.nan))))
        eck = method_df[method_df["Method"].eq("Eckhardt")]
        if not eck.empty:
            e = eck.iloc[0]
            kpi_rows.extend([
                ("Eckhardt (2005) BFI (%)", float(e.get("BFI_%", np.nan))),
                ("Eckhardt Parametric CI (%)", f"[{e.get('Parametric_CI_Low_%', 0):.2f}%, {e.get('Parametric_CI_High_%', 0):.2f}%]"),
            ])

        prim_mask = method_df["Included_In_7Method_Summary"].astype(bool) if "Included_In_7Method_Summary" in method_df.columns else ~method_df["Method"].eq("Eckhardt_Fixed_BFImax080")
        prim_bfis = pd.to_numeric(method_df.loc[prim_mask, "BFI_%"], errors="coerce").dropna()
        if not prim_bfis.empty:
            kpi_rows.extend([
                ("7-Method Inter-Methodological Mean BFI (%)", float(prim_bfis.mean())),
                ("7-Method Inter-Methodological Spread SD (%)", float(prim_bfis.std(ddof=1)) if len(prim_bfis) > 1 else np.nan),
            ])
        if "Strict_BF_KGE_Rank" in method_df.columns:
            top1 = method_df[method_df["Strict_BF_KGE_Rank"] == 1]
            if not top1.empty:
                kpi_rows.append(("Top Recession-Tail Consistency (Strict-BF KGE)", f"{top1.iloc[0]['Method']} (KGE={top1.iloc[0]['Strict_BF_KGE']:.3f})"))

    if not wy_df.empty:
        kpi_rows.extend([
            ("Complete Water Years Analyzed", int(len(wy_df))),
            ("Median WY Drawdown Duration (days)", float(wy_df["Drawdown_Days"].median())),
            ("Median WY Drawdown α_WY Eckhardt (1/day)", float(wy_df["Alpha_WY_Drawdown"].median())),
            ("Median WY Drawdown R² (Eckhardt Linear)", float(wy_df["R2_WY_Drawdown"].median())),
            ("Median WY Drawdown R² (Nonlinear Wittenberg)", float(wy_df["R2_WY_Nonlinear"].median()) if "R2_WY_Nonlinear" in wy_df.columns else None),
            ("Median WY Drawdown α_RawEnv (non-circular, 1/day)", float(wy_df["Alpha_WY_RawEnvelope"].median()) if "Alpha_WY_RawEnvelope" in wy_df.columns else None),
            ("Median WY Drawdown R² (Raw Envelope)", float(wy_df["R2_WY_RawEnvelope"].median()) if "R2_WY_RawEnvelope" in wy_df.columns else None),
            ("Median WY ETS Lower-Quantile α_GW (1/day)", float(wy_df["WY_ETS_Alpha_GW"].median()) if "WY_ETS_Alpha_GW" in wy_df.columns else None),
        ])

    if not bfast_sum_df.empty:
        for _, br in bfast_sum_df.iterrows():
            bps_val = br.get("Trend_Breakpoints", "")
            bps_str = str(bps_val) if (pd.notna(bps_val) and str(bps_val).strip()) else "None"
            st_val = str(br.get("Break_Decision_Status", ""))
            kpi_rows.append((f"BFAST {br['Series']} Breakpoints", f"{bps_str} [{st_val}]" if st_val else bps_str))

    if not cyc_mrc_df.empty:
        cm = cyc_mrc_df.iloc[0]
        kpi_rows.extend([
            ("Continuous Hydrological Cycles (Total / Good / Cross-WY)", f"{int(cm.get('Cycles_Total', 0))} / {int(cm.get('Cycles_Good_R2ge070', 0))} / {int(cm.get('Cycles_Crossing_WY_Boundary', 0))}"),
            ("Cycle Matching-Strip MRC α — All Good (1/day)", float(cm.get("Cycle_MRC_All_Alpha", np.nan))),
            ("Cycle MRC α — Spring–Summer vs. Autumn–Winter (1/day)", f"{cm.get('Cycle_MRC_Spring_Alpha', np.nan):.4f} vs. {cm.get('Cycle_MRC_Autumn_Alpha', np.nan):.4f}"),
            ("Cycle-Drawdown ETS P25 α_GW (non-circular, 1/day)", float(cm.get("Cycle_ETS_P25_Alpha_GW", np.nan))),
            ("Cycle-Drawdown ETS P25 BN Exponent b", float(cm.get("Cycle_ETS_P25_BN_b", np.nan))),
        ])
    if not cyc_bfast_df.empty:
        for s_key in ("Alpha_Cycle_ETS_GW", "Alpha_Cycle_ETS_Med", "Mean_Cycle_Baseflow_Eckhardt", "Cycle_BFI_Eckhardt_%", "Mean_Cycle_Baseflow_RecCurve", "Cycle_BFI_RecCurve_%"):
            sub_cb = cyc_bfast_df[cyc_bfast_df["Series"].eq(s_key)]
            if not sub_cb.empty:
                cbr = sub_cb.iloc[0]
                kpi_rows.append((
                    f"Cycle BFAST {s_key} (MK / Pettitt)",
                    f"{cbr.get('MK_Trend_Direction', '')} (MK p={cbr.get('MK_p_Deseas', np.nan):.4f}, Pettitt p={cbr.get('Pettitt_p_value', np.nan):.4f})",
                ))

    dashboard_df = pd.DataFrame(kpi_rows, columns=["Metric", "Value"])

    ci_cols = [
        "GW_Envelope_Method", "Alpha_GW_LowerEnvelope", "Recession_Constant_k_GW",
        "GW_CI_5_percent", "GW_CI_95_percent", "GW_CI_2_5_percent", "GW_CI_97_5_percent", "GW_BC_CI_5_percent", "GW_BC_CI_95_percent",
        "GW_BN_a", "GW_BN_b", "GW_BN_R2",
        "MRC_Source", "Alpha_MRC_TimeBased", "Alpha_MRC_mean", "Alpha_MRC_std",
        "CI_5_percent", "CI_95_percent", "CI_2_5_percent", "CI_97_5_percent",
        "Alpha_MRC_StateBased", "StateBased_CI_5_percent", "StateBased_CI_95_percent",
    ]
    boot_ci_df = mrc_params_df[[c for c in ci_cols if c in mrc_params_df.columns]].copy() if not mrc_params_df.empty else pd.DataFrame(columns=ci_cols)
    params_cfg_df = _build_parameters_config_df(wy_start_month=resolved_wy_start)

    workbook_path = tables_directory / "Recession_All_Results.xlsx"
    sheets = [
        ("Dashboard", dashboard_df),
        ("Data_Validation", validation_df),
        ("Regulation_Diagnostics", reg_sum_df),
        ("Water_Year_Regulation", wy_reg_df),
        ("Baseflow_Method_Summary", method_df),
        ("Water_Year_Cycles", wy_df),
        ("Water_Year_Breakpoints", wy_bp_df),
        ("Water_Year_BFAST", wy_bfast_df),
        ("Yearly_Alpha_Summary", yearly_alpha_df),
        ("Annual_Baseflow", annual_df),
        ("Macro_Baseflow_Cycles", macro_cycles_df),
        ("Cycle_Recession_Analysis", cyc_rec_df),
        ("Cycle_MRC_Parameters", cyc_mrc_df),
        ("Cycle_BFAST_Summary", cyc_bfast_df),
        ("Monthly_Climatology", clim_df),
        ("BFAST_Summary", bfast_sum_df),
        ("BFAST_Trend_Segments", bfast_seg_df),
        ("Event_Recessions", interval_df),
        ("Alpha_Estimates", alpha_df),
        ("MRC_Parameters", mrc_params_df),
        ("MRC_Percentile_Family", mrc_pct_df),
        ("Rolling_Nonstationarity", rolling_df),
        ("MRC_TimeBased_Curve", mrc_time_df),
        ("MRC_StateBased_Curve", mrc_state_df),
        ("Bootstrap_Distribution", boot_dist_df),
        ("Bootstrap_CI", boot_ci_df),
        ("Parameters_Config", params_cfg_df),
    ]

    with pd.ExcelWriter(workbook_path, engine="openpyxl", mode="w") as writer:
        for sheet_name, df in sheets:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            _style_worksheet(writer.sheets[sheet_name], is_dashboard=(sheet_name == "Dashboard"))
        _add_dashboard_charts(writer.book)

    print(f"✔ River Excel workbook saved (27 sheets): {workbook_path}")
    return str(workbook_path)


def process_river_reporting(
    river_name: str,
    data: pd.DataFrame,
    results_directory: Path,
) -> dict:
    """Run overall hydrograph plotting and consolidated Excel workbook export."""
    results_directory = Path(results_directory)
    figures_directory = results_directory / "Figures" / "01_Shared_Figures"
    tables_directory = results_directory / "Tables"

    plot_overall_hydrographs(
        river_name=river_name,
        data=data,
        figures_directory=figures_directory,
        tables_directory=tables_directory,
    )
    workbook_path = export_river_workbook(
        river_name=river_name,
        results_directory=results_directory,
    )
    return {"River": river_name, "Workbook_Path": workbook_path}
