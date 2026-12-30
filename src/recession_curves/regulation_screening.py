"""
Stage 1B (NEW in v15): Automated Flow-Regulation & Hydropower-Peaking Screening.

Purely streamflow-based diagnostics to distinguish natural/reference catchments from
hydropeaked or reservoir-regulated rivers prior to interpreting recession-rate trends
and BFAST structural breakpoints:

1. Day-of-Week Low-Flow Drawdown Signature (Q <= Q50):
   - Weekend vs. Weekday median ratio & shift (%)
   - Two-sided Mann–Whitney U test (Weekday vs. Weekend) and 7-day Kruskal–Wallis H test
2. Low-Flow Weekday Peak Concentration (Q <= Q50 peaks from Stage 1):
   - Fraction of detected low-flow peaks occurring Monday–Friday vs. Saturday–Sunday
   - Exact one-sided binomial test against random expectation (2/7 = 28.6% weekend)
3. Low-Flow Flashiness (Richards–Baker Index & median daily |dQ|/Q):
   - Evaluated separately at Q <= Q50 and Q <= Q30
4. Constant-Discharge Flat-Line Plateau Detection:
   - Counts contiguous runs >= 5 days with daily |dQ|/Q < 1%
5. Per-Water-Year Regulation Evolution:
   - Enables direct temporal attribution of BFAST breakpoints
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from .config import INPUT_CONFIG, PLOTTING_CONFIG, REGULATION_CONFIG


FIGURE_DPI = PLOTTING_CONFIG.figure_dpi
DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


def _assign_wy(dates: pd.Series, wy_start_month: int) -> pd.Series:
    dt = pd.to_datetime(dates, errors="coerce")
    if wy_start_month == 1:
        return dt.dt.year
    return pd.Series(
        np.where(dt.dt.month >= wy_start_month, dt.dt.year + 1, dt.dt.year),
        index=dates.index,
        dtype=int,
    )


def _detect_flat_plateaus(
    dates: pd.Series,
    q: np.ndarray,
    rel_dQ: np.ndarray,
    q_upper: float = np.inf,
    tol: float = REGULATION_CONFIG.flat_step_relative_tolerance,
    min_days: int = REGULATION_CONFIG.flat_plateau_min_days,
) -> pd.DataFrame:
    """Identify contiguous low-flow (Q <= q_upper) runs of >= min_days with |dQ|/Q < tol."""
    n = len(q)
    d_arr = pd.to_datetime(dates, errors="coerce").to_numpy()
    valid_step = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if (
            pd.notna(d_arr[i])
            and pd.notna(d_arr[i - 1])
            and (pd.Timestamp(d_arr[i]).date() - pd.Timestamp(d_arr[i - 1]).date()).days == 1
            and np.isfinite(q[i])
            and np.isfinite(q[i - 1])
            and 0.0 < q[i] <= q_upper
            and np.isfinite(rel_dQ[i])
            and rel_dQ[i] < tol
        ):
            valid_step[i] = True

    runs = []
    start = None
    for i, flag in enumerate(valid_step):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            length = i - start
            if length >= min_days:
                runs.append({
                    "Start_Date": pd.Timestamp(d_arr[start]),
                    "End_Date": pd.Timestamp(d_arr[i - 1]),
                    "Length_Days": int(length),
                    "Mean_Q": float(np.nanmean(q[start:i])),
                })
            start = None
    if start is not None and (n - start) >= min_days:
        runs.append({
            "Start_Date": pd.Timestamp(d_arr[start]),
            "End_Date": pd.Timestamp(d_arr[n - 1]),
            "Length_Days": int(n - start),
            "Mean_Q": float(np.nanmean(q[start:n])),
        })
    return pd.DataFrame(runs, columns=["Start_Date", "End_Date", "Length_Days", "Mean_Q"])


def plot_regulation_diagnostics(
    wy_reg_df: pd.DataFrame,
    summary: dict,
    river_name: str,
    figures_directory: Path,
) -> None:
    """3-panel diagnostic summarizing weekend drawdown, low-flow flashiness, and plateau runs."""
    if wy_reg_df.empty:
        return
    plot_df = wy_reg_df[wy_reg_df["Complete_Water_Year"]].copy()
    if plot_df.empty:
        plot_df = wy_reg_df.copy()

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.6), sharex=True)
    status = summary.get("Regulation_Status", "Unknown")
    fig.suptitle(
        f"{river_name} – Flow-Regulation & Hydropower-Peaking Diagnostics [{status}]",
        fontsize=12.2, fontweight="bold", y=0.985,
    )

    # Panel A: Weekend vs Weekday Low-Flow Shift (%)
    ax0 = axes[0]
    vals_a = plot_df["WE_Drop_%"].to_numpy(dtype=float)
    thr_we = REGULATION_CONFIG.peaking_weekend_drop_threshold_pct
    cols_a = ["#c0392b" if (np.isfinite(v) and v <= thr_we) else "#2980b9" for v in vals_a]
    ax0.bar(plot_df["Water_Year"], vals_a, color=cols_a, alpha=0.85, edgecolor="black", linewidth=0.45)
    ax0.axhline(0.0, color="black", lw=0.8)
    ax0.axhline(thr_we, color="#c0392b", ls=":", lw=1.0, alpha=0.8, label=f"Peaking screen ({thr_we:.0f}%)")
    ax0.set_ylabel("Weekend vs. Weekday\nLow-Flow Shift (%)")
    we_all = summary.get("WE_LowFlow_Shift_%", np.nan)
    mw_p = summary.get("WE_WK_MW_p", np.nan)
    ax0.set_title(
        f"A. Weekend Low-Flow Drawdown at Q ≤ Q₅₀ (Full-Record Shift = {we_all:+.1f}%, Mann–Whitney p = {mw_p:.2e})",
        fontsize=9.6, loc="left", fontweight="bold",
    )
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8.2)

    # Panel B: Low-Flow Flashiness (Median |dQ|/Q & Low-Flow RBI)
    ax1 = axes[1]
    ax1.plot(plot_df["Water_Year"], plot_df["LowFlow_Med_Rel_dQ_%"], "o-", color="#d35400", lw=1.8, ms=4.5, label="Median |ΔQ|/Q at Q ≤ Q₅₀ (%)")
    ax1.set_ylabel("Median |ΔQ|/Q (%)", color="#d35400")
    ax1.tick_params(axis="y", labelcolor="#d35400")
    ax1.grid(True, alpha=0.3)
    ax1_r = ax1.twinx()
    ax1_r.plot(plot_df["Water_Year"], plot_df["LowFlow_RBI_Q50"], "s--", color="#16a085", lw=1.4, ms=4.2, alpha=0.88, label="Low-Flow RBI (Q ≤ Q₅₀)")
    ax1_r.set_ylabel("Low-Flow RBI", color="#16a085")
    ax1_r.tick_params(axis="y", labelcolor="#16a085")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2)
    rbi30 = summary.get("LowFlow_RBI_Q30", np.nan)
    ax1.set_title(
        f"B. Low-Flow Day-to-Day Flashiness (Full-Record Q ≤ Q₃₀ RBI = {rbi30:.3f})",
        fontsize=9.6, loc="left", fontweight="bold",
    )

    # Panel C: Low-Flow Weekday Peak Fraction & Flat-Line Days
    ax2 = axes[2]
    ax2.bar(plot_df["Water_Year"], plot_df["LowQ_Peaks_Count"], color="#5d6d7e", alpha=0.65, label="Low-Q peaks (Q ≤ Q₅₀)")
    ax2.bar(plot_df["Water_Year"], plot_df["LowQ_Weekday_Peaks"], color="#8e44ad", alpha=0.80, label="Weekday low-Q peaks (Mon–Fri)")
    ax2.set_ylabel("Low-Q Peaks / WY")
    ax2.set_xlabel("Water Year")
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(plot_df["Water_Year"], plot_df["Flat_Days_Pct"], "^--", color="#2c3e50", lw=1.3, ms=4.2, label="Flat-clamp days (Q≤Q₃₀, |ΔQ|/Q < 0.1%, %)")
    ax2_r.set_ylabel("Flat-Step Days (%)", color="#2c3e50")
    l3, lb3 = ax2.get_legend_handles_labels()
    l4, lb4 = ax2_r.get_legend_handles_labels()
    ax2.legend(l3 + l4, lb3 + lb4, loc="lower center", bbox_to_anchor=(0.5, 1.015), fontsize=7.9, ncol=3, frameon=True, framealpha=0.95)
    wk_pk_f = summary.get("LowFlow_Peak_Weekday_Frac_%", np.nan)
    wk_pk_p = summary.get("LowFlow_Peak_Binom_p", np.nan)
    ax2.set_title(
        f"C. Low-Flow Peak Weekday Concentration ({wk_pk_f:.1f}% Mon–Fri, binom p = {wk_pk_p:.2e}) & Flat-Clamp Days",
        fontsize=9.6, loc="left", fontweight="bold", pad=24,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(Path(figures_directory) / "Regulation_Hydropower_Diagnostics.png", dpi=FIGURE_DPI)
    plt.close(fig)


def process_regulation_screening(
    river_name: str,
    data: pd.DataFrame,
    peaks: pd.DataFrame,
    results_directory: Path,
    wy_start_month: int = 10,
) -> dict:
    """Run full-record and per-Water-Year flow-regulation & hydropower-peaking screening."""
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures" / "01_Shared_Figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    df = data[["Date", "Streamflow"]].copy().reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Streamflow"] = pd.to_numeric(df["Streamflow"], errors="coerce")
    df = df.dropna(subset=["Date", "Streamflow"]).sort_values("Date").reset_index(drop=True)
    df["Water_Year"] = _assign_wy(df["Date"], wy_start_month)
    df["DOW"] = df["Date"].dt.dayofweek
    df["Is_Weekend"] = df["DOW"].isin([5, 6])

    q = df["Streamflow"].to_numpy(dtype=float)
    pos_q = q[np.isfinite(q) & (q > 0)]
    if len(pos_q) < 30:
        empty = {
            "River": river_name,
            "Regulation_Status": "Insufficient_Data",
            "Hydropeaking_Flag": False,
            "FlatFlow_Regulation_Flag": False,
            "WE_WK_LowFlow_Ratio": np.nan,
            "WE_LowFlow_Shift_%": np.nan,
            "WE_WK_MW_p": np.nan,
            "DOW_KW_H": np.nan,
            "DOW_KW_p": np.nan,
            "LowFlow_Peaks_Total": 0,
            "LowFlow_Peak_Weekday_Frac_%": np.nan,
            "LowFlow_Peak_Binom_p": np.nan,
            "LowFlow_RBI_Q50": np.nan,
            "LowFlow_RBI_Q30": np.nan,
            "LowFlow_Med_Rel_dQ_Q50_%": np.nan,
            "LowFlow_Med_Rel_dQ_Q30_%": np.nan,
            "Flat_Plateau_Runs": 0,
            "Flat_Plateau_Total_Days": 0,
            "Flat_Plateau_Runs_Per_Decade": 0.0,
        }
        pd.DataFrame([empty]).to_csv(tables_directory / "regulation_summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(tables_directory / "water_year_regulation_metrics.csv", index=False, encoding="utf-8-sig")
        return empty

    day_diff = df["Date"].diff().dt.days.to_numpy(dtype=float)
    dQ = np.where(day_diff == 1.0, np.diff(q, prepend=np.nan), np.nan)
    q_prev = np.roll(q, 1)
    q_prev[0] = np.nan
    rel_dQ = np.where((day_diff == 1.0) & (q_prev > 0), np.abs(dQ) / np.maximum(q_prev, 1e-9), np.nan)
    df["dQ"] = dQ
    df["rel_dQ"] = rel_dQ

    q50 = float(np.percentile(pos_q, 100.0 * REGULATION_CONFIG.low_flow_quantile))
    q30 = float(np.percentile(pos_q, 100.0 * REGULATION_CONFIG.very_low_flow_quantile))

    low50 = df[(df["Streamflow"] > 0) & (df["Streamflow"] <= q50)]
    low30 = df[(df["Streamflow"] > 0) & (df["Streamflow"] <= q30)]

    # 1. Day-of-week low-flow drawdown
    wk50 = low50.loc[~low50["Is_Weekend"], "Streamflow"].to_numpy(dtype=float)
    we50 = low50.loc[low50["Is_Weekend"], "Streamflow"].to_numpy(dtype=float)
    if len(wk50) >= 10 and len(we50) >= 10:
        wk_med = float(np.median(wk50))
        we_med = float(np.median(we50))
        we_wk_ratio = float(we_med / wk_med) if wk_med > 0 else np.nan
        we_shift_pct = float((we_wk_ratio - 1.0) * 100.0) if np.isfinite(we_wk_ratio) else np.nan
        try:
            mw_p = float(stats.mannwhitneyu(wk50, we50, alternative="two-sided").pvalue)
        except ValueError:
            mw_p = 1.0
        dow_groups = [low50.loc[low50["DOW"] == d, "Streamflow"].to_numpy(dtype=float) for d in range(7)]
        if all(len(g) >= 5 for g in dow_groups):
            try:
                kw_h, kw_p = (float(v) for v in stats.kruskal(*dow_groups))
            except ValueError:
                kw_h, kw_p = 0.0, 1.0
        else:
            kw_h, kw_p = np.nan, np.nan
    else:
        we_wk_ratio = we_shift_pct = mw_p = kw_h = kw_p = np.nan

    # 2. Low-flow weekday peak concentration
    low_pk_total = low_pk_wk = 0
    low_pk_wk_pct = low_pk_binom_p = np.nan
    low_pk_df = pd.DataFrame()
    if peaks is not None and not peaks.empty and {"Date", "Streamflow"}.issubset(peaks.columns):
        pk = peaks.copy()
        pk["Date"] = pd.to_datetime(pk["Date"], errors="coerce")
        pk["Streamflow"] = pd.to_numeric(pk["Streamflow"], errors="coerce")
        pk = pk.dropna(subset=["Date", "Streamflow"])
        pk["Water_Year"] = _assign_wy(pk["Date"], wy_start_month)
        pk["Is_Weekend"] = pk["Date"].dt.dayofweek.isin([5, 6])
        low_pk_df = pk[(pk["Streamflow"] > 0) & (pk["Streamflow"] <= q50)].copy()
        low_pk_total = int(len(low_pk_df))
        if low_pk_total >= 10:
            low_pk_we = int(low_pk_df["Is_Weekend"].sum())
            low_pk_wk = low_pk_total - low_pk_we
            low_pk_wk_pct = float(100.0 * low_pk_wk / low_pk_total)
            low_pk_binom_p = float(stats.binomtest(low_pk_we, n=low_pk_total, p=2.0 / 7.0, alternative="less").pvalue)

    # 3. Low-flow flashiness (RBI & median |dQ|/Q)
    rbi_q50 = float(np.nansum(np.abs(low50["dQ"])) / np.nansum(low50["Streamflow"])) if len(low50) > 5 and np.nansum(low50["Streamflow"]) > 0 else np.nan
    rbi_q30 = float(np.nansum(np.abs(low30["dQ"])) / np.nansum(low30["Streamflow"])) if len(low30) > 5 and np.nansum(low30["Streamflow"]) > 0 else np.nan
    med_rdq_q50 = float(100.0 * np.nanmedian(low50["rel_dQ"])) if low50["rel_dQ"].notna().any() else np.nan
    med_rdq_q30 = float(100.0 * np.nanmedian(low30["rel_dQ"])) if low30["rel_dQ"].notna().any() else np.nan

    # 4. Flat-line plateaus
    plateaus_df = _detect_flat_plateaus(df["Date"], q, rel_dQ, q_upper=q30)
    n_plateaus = int(len(plateaus_df))
    flat_days_total = int(plateaus_df["Length_Days"].sum()) if not plateaus_df.empty else 0
    span_years = max((df["Date"].iloc[-1] - df["Date"].iloc[0]).days / 365.25, 0.1)
    plateaus_per_decade = float(10.0 * n_plateaus / span_years)

    # 5. Objective Classification
    sig_alpha = REGULATION_CONFIG.alpha_significance
    we_peaking = bool(
        np.isfinite(we_shift_pct)
        and we_shift_pct <= REGULATION_CONFIG.peaking_weekend_drop_threshold_pct
        and np.isfinite(mw_p)
        and mw_p < sig_alpha
    )
    pk_peaking = bool(
        np.isfinite(low_pk_wk_pct)
        and (low_pk_wk_pct / 100.0) >= REGULATION_CONFIG.peaking_weekday_peak_frac_threshold
        and np.isfinite(low_pk_binom_p)
        and low_pk_binom_p < sig_alpha
    )
    flash_peaking = bool(np.isfinite(rbi_q30) and rbi_q30 >= REGULATION_CONFIG.peaking_low_rbi_threshold)
    hydropeaking_flag = bool(we_peaking or pk_peaking)
    flat_reg_flag = bool(plateaus_per_decade >= REGULATION_CONFIG.flat_plateau_runs_per_decade_threshold and n_plateaus >= 3)

    if hydropeaking_flag and flat_reg_flag:
        reg_status = "Regulated_Hydropeaked_and_FlatFloor"
    elif hydropeaking_flag:
        reg_status = "Regulated_Hydropeaked"
    elif flat_reg_flag:
        reg_status = "Regulated_FlatFloor"
    elif flash_peaking or (np.isfinite(mw_p) and mw_p < 0.05 and np.isfinite(we_shift_pct) and we_shift_pct <= -5.0):
        reg_status = "Moderately_Altered"
    else:
        reg_status = "Natural_Reference"

    # 6. Per-Water-Year Regulation Time Series
    wy_rows = []
    for wy, grp in df.groupby("Water_Year", sort=True):
        n_obs = int(len(grp))
        g_low50 = grp[(grp["Streamflow"] > 0) & (grp["Streamflow"] <= q50)]
        g_low30 = grp[(grp["Streamflow"] > 0) & (grp["Streamflow"] <= q30)]
        g_wk = g_low50.loc[~g_low50["Is_Weekend"], "Streamflow"].to_numpy(dtype=float)
        g_we = g_low50.loc[g_low50["Is_Weekend"], "Streamflow"].to_numpy(dtype=float)
        if len(g_wk) >= 5 and len(g_we) >= 5:
            ratio_y = float(np.median(g_we) / np.median(g_wk)) if np.median(g_wk) > 0 else np.nan
            drop_y = float((ratio_y - 1.0) * 100.0) if np.isfinite(ratio_y) else np.nan
            try:
                p_y = float(stats.mannwhitneyu(g_wk, g_we, alternative="two-sided").pvalue)
            except ValueError:
                p_y = 1.0
        else:
            ratio_y = drop_y = p_y = np.nan

        rbi50_y = float(np.nansum(np.abs(g_low50["dQ"])) / np.nansum(g_low50["Streamflow"])) if len(g_low50) >= 5 and np.nansum(g_low50["Streamflow"]) > 0 else np.nan
        rbi30_y = float(np.nansum(np.abs(g_low30["dQ"])) / np.nansum(g_low30["Streamflow"])) if len(g_low30) >= 5 and np.nansum(g_low30["Streamflow"]) > 0 else np.nan
        mdq50_y = float(100.0 * np.nanmedian(g_low50["rel_dQ"])) if g_low50["rel_dQ"].notna().any() else np.nan
        flat_pct_y = float(100.0 * np.nanmean(g_low30["rel_dQ"] < REGULATION_CONFIG.flat_step_relative_tolerance)) if g_low30["rel_dQ"].notna().any() else np.nan

        if not low_pk_df.empty:
            pk_y = low_pk_df[low_pk_df["Water_Year"] == wy]
            n_pk_y = int(len(pk_y))
            n_wk_pk_y = int((~pk_y["Is_Weekend"]).sum())
        else:
            n_pk_y = n_wk_pk_y = 0

        wy_rows.append({
            "Water_Year": int(wy),
            "Observed_Days": n_obs,
            "Complete_Water_Year": bool(n_obs >= 300),
            "LowFlow_Days_Q50": int(len(g_low50)),
            "WE_WK_Ratio": ratio_y,
            "WE_Drop_%": drop_y,
            "WE_WK_MW_p": p_y,
            "LowFlow_RBI_Q50": rbi50_y,
            "LowFlow_RBI_Q30": rbi30_y,
            "LowFlow_Med_Rel_dQ_%": mdq50_y,
            "Flat_Days_Pct": flat_pct_y,
            "LowQ_Peaks_Count": n_pk_y,
            "LowQ_Weekday_Peaks": n_wk_pk_y,
        })

    wy_reg_df = pd.DataFrame(wy_rows)
    wy_reg_df.to_csv(tables_directory / "water_year_regulation_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "River": river_name,
        "Regulation_Status": reg_status,
        "Hydropeaking_Flag": hydropeaking_flag,
        "FlatFlow_Regulation_Flag": flat_reg_flag,
        "Q50_Threshold": q50,
        "Q30_Threshold": q30,
        "WE_WK_LowFlow_Ratio": we_wk_ratio,
        "WE_LowFlow_Shift_%": we_shift_pct,
        "WE_WK_MW_p": mw_p,
        "DOW_KW_H": kw_h,
        "DOW_KW_p": kw_p,
        "LowFlow_Peaks_Total": low_pk_total,
        "LowFlow_Peak_Weekday_Frac_%": low_pk_wk_pct,
        "LowFlow_Peak_Binom_p": low_pk_binom_p,
        "LowFlow_RBI_Q50": rbi_q50,
        "LowFlow_RBI_Q30": rbi_q30,
        "LowFlow_Med_Rel_dQ_Q50_%": med_rdq_q50,
        "LowFlow_Med_Rel_dQ_Q30_%": med_rdq_q30,
        "Flat_Plateau_Runs": n_plateaus,
        "Flat_Plateau_Total_Days": flat_days_total,
        "Flat_Plateau_Runs_Per_Decade": plateaus_per_decade,
    }
    pd.DataFrame([summary]).to_csv(tables_directory / "regulation_summary.csv", index=False, encoding="utf-8-sig")
    plot_regulation_diagnostics(wy_reg_df, summary, river_name, figures_directory)

    print(
        f"✔ Regulation screen [{reg_status}]: WE/WK low-flow shift={we_shift_pct:+.1f}% (p={mw_p:.2e}), "
        f"weekday low-Q peaks={low_pk_wk_pct:.1f}% ({low_pk_wk}/{low_pk_total}, p={low_pk_binom_p:.2e}), "
        f"Q<=Q30 RBI={rbi_q30:.3f}, flat plateaus={n_plateaus} ({flat_days_total} d)"
    )
    return summary
