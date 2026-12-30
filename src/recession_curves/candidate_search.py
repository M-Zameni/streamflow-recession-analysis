"""
Peak-to-peak candidate recession interval construction and hydrograph plotting.

Fixes over v1:
- Centralized parameters from config.RECESSION_CONFIG and config.PLOTTING_CONFIG.
- Fixes the invisible-peaks bug in plot_complete_hydrograph (renders Peak_Type == "Hydrograph"
  as well as legacy "Quarterly" / "Intermediate" types).
- Consistent river_output_directory contract across all pipeline stages.
- Respects plotting toggles for scalable multi-river execution.
"""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from .config import INPUT_CONFIG, PLOTTING_CONFIG, RECESSION_CONFIG

DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


MINIMUM_INTERVAL_DAYS = RECESSION_CONFIG.minimum_interval_days
CONTEXT_DAYS = RECESSION_CONFIG.context_days
HYDROGRAPH_WINDOW_YEARS = RECESSION_CONFIG.hydrograph_window_years
FIGURE_DPI = PLOTTING_CONFIG.figure_dpi


def safe_filename(value) -> str:
    """Convert a name into a safe folder or filename."""
    value = str(value).strip()
    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    value = re.sub(r"\s+", " ", value)
    return value.rstrip(". ")


def format_date(value) -> str:
    """Format dates consistently for figure annotations."""
    return pd.to_datetime(value).strftime("%d %b %Y")


def build_recession_intervals(data: pd.DataFrame, peaks: pd.DataFrame) -> pd.DataFrame:
    """Build consecutive recession intervals between candidate peaks."""
    columns = [
        "Interval_ID",
        "Start_Peak_ID",
        "End_Peak_ID",
        "Start_Date",
        "End_Date",
        "Start_Streamflow",
        "End_Streamflow",
        "Start_Index",
        "End_Index",
        "Duration_Days",
        "Meets_Minimum_Duration",
        "Status",
    ]
    if peaks is None or peaks.empty or len(peaks) < 2:
        return pd.DataFrame(columns=columns)

    ordered_peaks = peaks.sort_values("Index").reset_index(drop=True)
    intervals = []

    for i in range(len(ordered_peaks) - 1):
        start_peak = ordered_peaks.iloc[i]
        end_peak = ordered_peaks.iloc[i + 1]

        start_index = int(start_peak["Index"])
        end_index = int(end_peak["Index"])
        if end_index <= start_index:
            continue

        start_date = pd.to_datetime(start_peak["Date"])
        end_date = pd.to_datetime(end_peak["Date"])
        duration_days = int((end_date - start_date).days)
        meets_minimum = duration_days >= MINIMUM_INTERVAL_DAYS

        intervals.append({
            "Interval_ID": f"Interval_{len(intervals) + 1:03d}",
            "Start_Peak_ID": start_peak["Peak_ID"],
            "End_Peak_ID": end_peak["Peak_ID"],
            "Start_Date": start_date,
            "End_Date": end_date,
            "Start_Streamflow": float(start_peak["Streamflow"]),
            "End_Streamflow": float(end_peak["Streamflow"]),
            "Start_Index": start_index,
            "End_Index": end_index,
            "Duration_Days": duration_days,
            "Meets_Minimum_Duration": meets_minimum,
            "Status": "Selected" if meets_minimum else "Excluded_Short_Duration",
        })

    return pd.DataFrame(intervals, columns=columns)


def plot_complete_hydrograph(
    data: pd.DataFrame,
    peaks: pd.DataFrame,
    intervals: pd.DataFrame,
    output_directory: Path,
    river_name: str,
    accepted_windows: pd.DataFrame | None = None,
) -> None:
    """
    Generate consecutive multi-year hydrograph figures showing observed streamflow,
    detected hydrograph peaks, and (when provided) ONLY the Stage 3 screened recession
    windows — avoiding misleading peak-to-peak blue shading across rising limbs.
    """
    dates = pd.to_datetime(data["Date"], errors="coerce")
    flow = pd.to_numeric(data["Streamflow"], errors="coerce")
    valid_dates = dates.dropna()
    if valid_dates.empty:
        return

    acc_df = pd.DataFrame()
    if accepted_windows is not None and not accepted_windows.empty and "Status" in accepted_windows.columns:
        acc_df = accepted_windows[accepted_windows["Status"].eq("Detected")].copy()
        if not acc_df.empty:
            acc_df["Baseflow_Start_Date"] = pd.to_datetime(acc_df["Baseflow_Start_Date"], errors="coerce")
            acc_df["Baseflow_End_Date"] = pd.to_datetime(acc_df["Baseflow_End_Date"], errors="coerce")

    first_date = valid_dates.min()
    last_date = valid_dates.max()
    first_year = int(first_date.year)
    last_year = int(last_date.year)
    window_start = first_year

    while window_start <= last_year:
        window_end = window_start + HYDROGRAPH_WINDOW_YEARS
        start_date = max(pd.Timestamp(year=window_start, month=1, day=1), first_date)
        raw_end_date = pd.Timestamp(year=window_end, month=1, day=1)
        end_date = min(raw_end_date, last_date + pd.Timedelta(days=1))

        mask = (dates >= start_date) & (dates < end_date)
        if not mask.any():
            window_start = window_end
            continue
        display_end_year = int(dates[mask].max().year)

        fig, ax = plt.subplots(figsize=(17, 6.2))
        ax.plot(
            dates[mask],
            flow[mask],
            color="0.22",
            linewidth=0.80,
            label="Observed streamflow",
            zorder=2,
        )

        # Highlight ONLY Stage 3 screened recession windows (clean vertical band + bold navy limb)
        n_acc_win = 0
        span_labeled = False
        limb_labeled = False
        if not acc_df.empty:
            for _, wrow in acc_df.iterrows():
                w_start = wrow["Baseflow_Start_Date"]
                w_end = wrow["Baseflow_End_Date"]
                if pd.isna(w_start) or pd.isna(w_end):
                    continue
                if w_end >= start_date and w_start < end_date:
                    n_acc_win += 1
                    ax.axvspan(
                        max(w_start, start_date),
                        min(w_end, end_date),
                        color="#80cdc1",
                        alpha=0.45,
                        label="Screened recession window (Stage 3)" if not span_labeled else None,
                        zorder=1,
                    )
                    span_labeled = True
                    w_mask = (dates >= max(w_start, start_date)) & (dates <= min(w_end, end_date))
                    if w_mask.any():
                        ax.plot(
                            dates[w_mask],
                            flow[w_mask],
                            color="navy",
                            linewidth=2.0,
                            label="Accepted recession limb" if not limb_labeled else None,
                            zorder=3,
                        )
                        limb_labeled = True

        n_pk_win = 0
        if peaks is not None and not peaks.empty:
            peak_dates = pd.to_datetime(peaks["Date"])
            in_win = (peak_dates >= start_date) & (peak_dates < end_date)
            win_peaks = peaks[in_win]
            n_pk_win = int(len(win_peaks))

            if not win_peaks.empty:
                peak_types = set(win_peaks["Peak_Type"].astype(str).unique())
                if "Hydrograph" in peak_types:
                    hp = win_peaks[win_peaks["Peak_Type"] == "Hydrograph"]
                    ax.scatter(
                        pd.to_datetime(hp["Date"]),
                        hp["Streamflow"],
                        color="crimson",
                        marker="^",
                        s=38,
                        alpha=0.88,
                        label="Detected hydrograph peaks",
                        zorder=4,
                    )
                if "Quarterly" in peak_types:
                    qp = win_peaks[win_peaks["Peak_Type"] == "Quarterly"]
                    ax.scatter(
                        pd.to_datetime(qp["Date"]),
                        qp["Streamflow"],
                        color="red",
                        marker="^",
                        s=45,
                        label="Quarterly reference peaks",
                        zorder=4,
                    )
                if "Intermediate" in peak_types:
                    ip = win_peaks[win_peaks["Peak_Type"] == "Intermediate"]
                    ax.scatter(
                        pd.to_datetime(ip["Date"]),
                        ip["Streamflow"],
                        color="blue",
                        marker="o",
                        s=35,
                        label="Intermediate peaks",
                        zorder=5,
                    )

        if accepted_windows is not None:
            title_txt = (
                f"{river_name} – Dynamic Peaks & Screened Recession Windows ({window_start}–{display_end_year}) "
                f"[{n_pk_win} peaks | {n_acc_win} screened recessions]"
            )
        else:
            title_txt = f"{river_name} – Dynamic Peak Identification ({window_start}–{display_end_year}) [{n_pk_win} peaks]"

        ax.set_title(title_txt, fontsize=12.6, fontweight="bold", pad=38)
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Streamflow ({DISCHARGE_UNIT})")
        ax.set_xlim(start_date, end_date)
        y_top = float(flow[mask].max()) if flow[mask].notna().any() else 1.0
        ax.set_ylim(0.0, y_top * 1.08)
        ax.grid(True, alpha=0.3)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=min(4, len(handles)),
                fontsize=9.0,
                frameon=True,
                framealpha=0.95,
            )
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

        fig.tight_layout()
        output_path = Path(output_directory) / f"Complete_Hydrograph_{window_start}_{display_end_year}.png"
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        window_start = window_end

def plot_recession_interval(
    data: pd.DataFrame,
    interval: pd.Series,
    output_path: Path,
    river_name: str,
) -> None:
    """Plot an individual candidate recession interval with surrounding context."""
    start_index = int(interval["Start_Index"])
    end_index = int(interval["End_Index"])

    context_start = max(0, start_index - CONTEXT_DAYS)
    context_end = min(len(data) - 1, end_index + CONTEXT_DAYS)

    display_data = data.iloc[context_start:context_end + 1]
    recession_data = data.iloc[start_index:end_index + 1]

    start_date = pd.to_datetime(interval["Start_Date"])
    end_date = pd.to_datetime(interval["End_Date"])
    start_flow = float(interval["Start_Streamflow"])
    end_flow = float(interval["End_Streamflow"])
    duration = int(interval["Duration_Days"])

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(
        pd.to_datetime(display_data["Date"]),
        pd.to_numeric(display_data["Streamflow"], errors="coerce"),
        color="0.70",
        linewidth=1.1,
        label="Surrounding hydrograph",
        zorder=1,
    )
    ax.plot(
        pd.to_datetime(recession_data["Date"]),
        pd.to_numeric(recession_data["Streamflow"], errors="coerce"),
        color="darkblue",
        linewidth=2.2,
        label="Selected recession interval",
        zorder=3,
    )
    ax.scatter(start_date, start_flow, color="green", edgecolor="black", s=90, label="Starting peak", zorder=5)
    ax.scatter(end_date, end_flow, color="red", edgecolor="black", s=90, label="Ending peak", zorder=5)
    ax.axvline(start_date, color="green", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.axvline(end_date, color="red", linestyle="--", linewidth=1.1, alpha=0.8)

    ax.annotate(
        f"START: {interval['Start_Peak_ID']}\n{format_date(start_date)}\nQ = {start_flow:.2f}",
        xy=(start_date, start_flow),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="darkgreen",
        arrowprops={"arrowstyle": "->", "color": "darkgreen", "lw": 1},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "darkgreen", "alpha": 0.9},
    )
    ax.annotate(
        f"END: {interval['End_Peak_ID']}\n{format_date(end_date)}\nQ = {end_flow:.2f}",
        xy=(end_date, end_flow),
        xytext=(-85, 12),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="darkred",
        arrowprops={"arrowstyle": "->", "color": "darkred", "lw": 1},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "darkred", "alpha": 0.9},
    )

    info = (
        f"START DATE: {format_date(start_date)}\n"
        f"END DATE:   {format_date(end_date)}\n"
        f"DURATION:   {duration} days"
    )
    ax.text(
        0.02, 0.97, info,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=9.5, fontweight="bold", family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "0.5", "alpha": 0.95},
        zorder=10,
    )

    ax.set_title(
        f"{river_name} – {interval['Interval_ID']} ({interval['Start_Peak_ID']} to {interval['End_Peak_ID']})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Streamflow ({DISCHARGE_UNIT})")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(loc="best", fontsize=9, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def process_recession_intervals(
    river_name: str,
    data: pd.DataFrame,
    peaks: pd.DataFrame,
    river_output_directory: Path,
    plot_four_year: bool = PLOTTING_CONFIG.plot_four_year_hydrographs,
    plot_individual: bool = PLOTTING_CONFIG.plot_individual_intervals,
    max_event_plots: int | None = PLOTTING_CONFIG.max_event_plots_per_river,
) -> dict:
    """
    Build peak-to-peak recession intervals, save tables, and generate hydrograph figures
    inside river_output_directory/{Tables,Figures}.
    """
    river_directory = Path(river_output_directory)
    tables_directory = river_directory / "Tables"
    figures_directory = river_directory / "Figures" / "01_Shared_Figures" / "Hydrograph_Windows"
    individual_figures_directory = river_directory / "Figures" / "01_Shared_Figures" / "Individual_Events" / "Intervals"

    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    if peaks is None:
        peaks = pd.DataFrame()

    peaks.to_csv(tables_directory / "dynamic_peaks.csv", index=False, encoding="utf-8-sig")

    intervals = build_recession_intervals(data, peaks)
    intervals.to_csv(tables_directory / "recession_intervals.csv", index=False, encoding="utf-8-sig")

    if plot_four_year:
        plot_complete_hydrograph(
            data=data,
            peaks=peaks,
            intervals=intervals,
            output_directory=figures_directory,
            river_name=river_name,
        )

    if plot_individual and not intervals.empty:
        individual_figures_directory.mkdir(parents=True, exist_ok=True)
        selected_intervals = intervals[intervals["Meets_Minimum_Duration"]]
        if max_event_plots is not None:
            selected_intervals = selected_intervals.head(max_event_plots)
        for _, interval in selected_intervals.iterrows():
            plot_recession_interval(
                data=data,
                interval=interval,
                output_path=individual_figures_directory / f"{interval['Interval_ID']}.png",
                river_name=river_name,
            )

    total_intervals = len(intervals)
    selected_count = int(intervals["Meets_Minimum_Duration"].sum()) if not intervals.empty else 0

    return {
        "River": river_name,
        "Total_Peaks": len(peaks),
        "Total_Intervals": total_intervals,
        "Selected_Intervals": selected_count,
        "Excluded_Intervals": total_intervals - selected_count,
        "Intervals": intervals,
        "Output_Directory": str(river_directory),
    }
