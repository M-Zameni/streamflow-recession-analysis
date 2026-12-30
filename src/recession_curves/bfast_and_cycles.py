"""
Stage 7: Water-Year Baseflow Cycle Detection, Within-Year Segmented Breakpoints,
Continuous Macro Baseflow Cycles, and Multi-Year BFAST Decomposition.

Four scientifically grounded hydrological components:
1. Water-Year (Annual) Baseflow Cycles & Seasonal Peak-to-Trough Drawdown:
   - Auto-detects each river's Water-Year start month (month after climatological
     lowest median flow; e.g., Oct 1 for Northern Hemisphere snowmelt/temperate
     rivers) or uses a fixed user-specified month (1-12).
   - For every complete Water Year (>= 300 days), extracts the full annual baseflow
     cycle and its primary seasonal Peak-to-Trough Baseflow Drawdown Curve
     (typically 55-340 days), fitting seasonal alpha_WY, R2, RMSE, NSE, drawdown
     vs. recharge duration, Water-Year BFI%, and Wet/Dry Season Ratio (SR).
2. Within-Year Segmented Baseflow Breakpoints (Bai & Perron 2003; Miller et al. 2015):
   - Runs exact dynamic-programming piecewise-linear regression on 5-day binned
     log(Q_base) INSIDE each Water Year (1-3 breakpoints per year) to identify
     within-year regime transitions (Recharge, Recession, Stable).
3. Continuous Macro Baseflow Cycles (<1 yr, ~1 yr, >1 yr):
   - Tracks continuous peak -> trough -> next peak baseflow cycles across Water-Year
     boundaries to capture multi-year (>1 yr) droughts as well as sub-annual cycles.
4. Multi-Year BFAST (Breaks For Additive Season and Trend; Verbesselt et al., 2010):
   - Iteratively decomposes monthly Streamflow, Baseflow, and BFI% into piecewise-
     linear trend T_t + piecewise-harmonic seasonal S_t + remainder e_t.
   - Minimum inter-break spacing is configurable (default 2 years; supports 1 year
     via --bfast-min-years 1), paired with Andrews (1993) Sup-F tests and Hamed &
     Rao (1998) autocorrelation-adjusted Mann-Kendall + Theil-Sen decade slopes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, lfilter
from scipy.special import logsumexp

from .alpha_estimation import compute_error_metrics
from .mrc_analysis import extract_full_record_ets_pairs_dated, _fit_quantile_envelope
from .config import BASEFLOW_CONFIG, CYCLE_BFAST_CONFIG, INPUT_CONFIG, PLOTTING_CONFIG

DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


FIGURE_DPI = PLOTTING_CONFIG.figure_dpi
EPSILON = BASEFLOW_CONFIG.discharge_epsilon

def _safe_legend(ax, *args, **kwargs) -> None:
    if args:
        if len(args[0]) > 0:
            ax.legend(*args, **kwargs)
    else:
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(**kwargs)

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ============================================================
# 1. WATER-YEAR DEFINITION & SEASONAL DRAWDOWN DETECTION
# ============================================================

def determine_water_year_start_month(
    valid_daily: pd.DataFrame,
    configured: int | str = CYCLE_BFAST_CONFIG.water_year_start_month,
) -> tuple[int, str]:
    """
    Resolve Water-Year start month (1..12).
    If 'auto', starts in the month immediately following the climatological
    lowest median-flow month (e.g., Sep min -> Oct 1 = USGS Water Year).
    """
    if isinstance(configured, int) and 1 <= configured <= 12:
        return configured, f"Configured ({MONTH_NAMES[configured - 1]})"
    if isinstance(configured, str) and configured.strip().isdigit():
        m = int(configured.strip())
        if 1 <= m <= 12:
            return m, f"Configured ({MONTH_NAMES[m - 1]})"

    monthly_med = valid_daily.groupby(valid_daily["Date"].dt.month)["Streamflow"].median()
    if monthly_med.empty:
        return 10, "Fallback (Oct)"
    lowest_month = int(monthly_med.idxmin())
    wy_start = (lowest_month % 12) + 1
    return wy_start, f"Auto (post-{MONTH_NAMES[lowest_month - 1]} low -> {MONTH_NAMES[wy_start - 1]})"


def assign_water_year(dates: pd.Series, wy_start_month: int) -> pd.Series:
    """Assign each date to its Water Year (named by the calendar year in which it ends)."""
    if wy_start_month == 1:
        return dates.dt.year
    return pd.Series(
        np.where(dates.dt.month >= wy_start_month, dates.dt.year + 1, dates.dt.year),
        index=dates.index,
        dtype=int,
    )


def _water_year_day(dates: pd.Series, wy_start_month: int) -> np.ndarray:
    """Return 1-based day index within the Water Year (1..366)."""
    wy = assign_water_year(dates, wy_start_month)
    start_year = np.where(wy_start_month == 1, wy, wy - 1)
    wy_starts = pd.to_datetime(
        {"year": start_year, "month": np.full(len(dates), wy_start_month), "day": np.ones(len(dates), dtype=int)}
    )
    return (dates.reset_index(drop=True) - wy_starts.reset_index(drop=True)).dt.days.to_numpy(dtype=int) + 1


def analyze_water_year_cycles(
    valid_daily: pd.DataFrame,
    wy_start_month: int,
    wet_months: set[int],
    dry_months: set[int],
    baseflow_col: str = "Q_Base_Eckhardt",
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Analyze every complete Water Year (>= water_year_min_observed_days):
    extracts full annual baseflow cycle metrics and primary seasonal Peak-to-Trough
    baseflow drawdown curve (alpha_WY, R2, RMSE, NSE).
    """
    min_days = CYCLE_BFAST_CONFIG.water_year_min_observed_days
    smooth_w = CYCLE_BFAST_CONFIG.water_year_smoothing_days
    min_dd_days = CYCLE_BFAST_CONFIG.water_year_min_drawdown_days

    df = valid_daily.copy()
    df["Water_Year"] = assign_water_year(df["Date"], wy_start_month)
    df["Month"] = df["Date"].dt.month

    rows = []
    drawdown_series = []

    for wy, grp in df.groupby("Water_Year", sort=True):
        grp = grp.sort_values("Date").reset_index(drop=True)
        if len(grp) < min_days:
            continue

        qb = grp[baseflow_col].to_numpy(dtype=float)
        qt = grp["Streamflow"].to_numpy(dtype=float)
        dates_wy = grp["Date"]
        qb_sm = pd.Series(qb).rolling(window=smooth_w, center=True, min_periods=1).mean().to_numpy(dtype=float)

        # Primary annual baseflow peak (exclude final min_dd_days so a drawdown limb can follow)
        search_end = max(1, len(qb_sm) - min_dd_days)
        pk_sm = int(np.argmax(qb_sm[:search_end]))
        lo_p = max(0, pk_sm - smooth_w // 2)
        hi_p = min(search_end - 1, pk_sm + smooth_w // 2)
        pk_idx = lo_p + int(np.argmax(qb[lo_p:hi_p + 1]))

        # Subsequent seasonal baseflow trough (extends up to 30 d past WY end if still falling at boundary)
        tr_sm = pk_idx + int(np.argmin(qb_sm[pk_idx:]))
        lo_t = max(pk_idx + 1, tr_sm - smooth_w // 2)
        hi_t = min(len(qb) - 1, tr_sm + smooth_w // 2)
        tr_idx = lo_t + int(np.argmin(qb[lo_t:hi_t + 1])) if hi_t >= lo_t else min(len(qb) - 1, pk_idx + 1)

        d_start = dates_wy.iloc[0]
        d_end = dates_wy.iloc[-1]
        d_peak = dates_wy.iloc[pk_idx]
        d_trough = dates_wy.iloc[tr_idx]
        trough_extended = False

        dd_dates_series = dates_wy.iloc[pk_idx:tr_idx + 1]
        seg_qb = qb[pk_idx:tr_idx + 1]
        seg_qt = qt[pk_idx:tr_idx + 1]
        qb_tr_val = float(qb[tr_idx])
        if (d_end - d_trough).days <= 10:
            ext_sub = df[(df["Date"] > d_end) & (df["Date"] <= d_end + pd.Timedelta(days=30))].sort_values("Date")
            if not ext_sub.empty:
                ext_qb = ext_sub[baseflow_col].to_numpy(dtype=float)
                if np.any(np.isfinite(ext_qb)) and float(np.nanmin(ext_qb)) < qb_tr_val * 0.99:
                    ext_min_pos = int(np.nanargmin(ext_qb))
                    d_trough_ext = ext_sub["Date"].iloc[ext_min_pos]
                    ext_slice = df[(df["Date"] >= d_peak) & (df["Date"] <= d_trough_ext)].sort_values("Date")
                    if len(ext_slice) >= 10:
                        d_trough = d_trough_ext
                        dd_dates_series = ext_slice["Date"].reset_index(drop=True)
                        seg_qb = ext_slice[baseflow_col].to_numpy(dtype=float)
                        seg_qt = ext_slice["Streamflow"].to_numpy(dtype=float)
                        qb_tr_val = float(seg_qb[-1])
                        trough_extended = True

        dd_days = int((d_trough - d_peak).days) + 1
        pre_peak_recharge_days = int((d_peak - d_start).days)
        post_trough_days = max(0, int((d_end - d_trough).days))
        span_days = int((d_end - d_start).days) + 1

        # Fit seasonal exponential drawdown Q_b(t) = Q0 * exp(-alpha_WY * t)
        t_dd = (dd_dates_series - d_peak).dt.days.to_numpy(dtype=float)
        valid_dd = np.isfinite(seg_qb) & (seg_qb > 0)

        if dd_days >= min_dd_days and int(valid_dd.sum()) >= 10 and np.std(t_dd[valid_dd]) > 0:
            lq_dd = np.log(np.clip(seg_qb[valid_dd], EPSILON, None))
            slope, log_q0 = np.polyfit(t_dd[valid_dd], lq_dd, 1)
            alpha_wy = float(-slope)
            log_fit = log_q0 + slope * t_dd[valid_dd]
            ss_tot = float(np.sum((lq_dd - np.mean(lq_dd)) ** 2))
            r2_wy = float(1.0 - np.sum((lq_dd - log_fit) ** 2) / ss_tot) if ss_tot > 0 else np.nan
            q_sim = np.exp(log_fit)
            err = compute_error_metrics(seg_qb[valid_dd], q_sim)

            witt_a_wy = witt_b_wy = r2_nl_wy = rmse_nl_wy = delta_rmse_nl = np.nan
            q_fit_nl_dd = None
            try:
                t_v = t_dd[valid_dd]
                q_v = seg_qb[valid_dd]
                a_exp_v = max(float(alpha_wy), 1e-6)
                best_sse_nl = float(np.sum((lq_dd - log_fit) ** 2))
                best_p_nl = (float(log_q0), float(np.log(a_exp_v)), 1.0)

                def _log_witt_wy(t_arr, lq0_p, log_a_p, b_p):
                    a_p = np.exp(log_a_p)
                    if abs(b_p - 1.0) < 1e-4:
                        return lq0_p - a_p * t_arr
                    u0 = np.exp(np.clip((1.0 - b_p) * lq0_p, -60.0, 60.0))
                    inner = np.maximum(u0 + (b_p - 1.0) * a_p * t_arr, 1e-30)
                    return np.log(inner) / (1.0 - b_p)

                q_med_v = float(np.median(q_v))
                for b0_v in (0.95, 1.05, 1.35, 1.70):
                    a0_v = max(a_exp_v / max(q_med_v ** (b0_v - 1.0), 1e-9), 1e-8)
                    lo_v = [float(log_q0) - 1.5, -22.0, 0.50]
                    hi_v = [float(log_q0) + 1.5, 4.0, 2.50]
                    p0_v = [float(log_q0), float(np.clip(np.log(a0_v), lo_v[1] + 0.1, hi_v[1] - 0.1)), b0_v]
                    try:
                        popt_nl, _ = curve_fit(_log_witt_wy, t_v, lq_dd, p0=p0_v, bounds=(lo_v, hi_v), maxfev=3000)
                        lq_hat_v = _log_witt_wy(t_v, *popt_nl)
                        if np.all(np.isfinite(lq_hat_v)):
                            sse_c = float(np.sum((lq_dd - lq_hat_v) ** 2))
                            if sse_c < best_sse_nl - 1e-12:
                                best_sse_nl = sse_c
                                best_p_nl = (float(popt_nl[0]), float(popt_nl[1]), float(popt_nl[2]))
                    except Exception:
                        pass

                q_sim_nl = np.exp(np.clip(_log_witt_wy(t_v, *best_p_nl), -20.0, 25.0))
                if np.all(np.isfinite(q_sim_nl)) and np.all(q_sim_nl > 0):
                    witt_a_wy = float(np.exp(best_p_nl[1]))
                    witt_b_wy = float(best_p_nl[2])
                    err_nl = compute_error_metrics(q_v, q_sim_nl)
                    rmse_nl_wy = err_nl["RMSE"]
                    r2_nl_wy = float(1.0 - best_sse_nl / ss_tot) if ss_tot > 0 else np.nan
                    delta_rmse_nl = float(rmse_nl_wy - err["RMSE"]) if (np.isfinite(rmse_nl_wy) and np.isfinite(err["RMSE"])) else np.nan
                    q_fit_nl_dd = np.exp(np.clip(_log_witt_wy(t_dd, *best_p_nl), -20.0, 25.0))
            except Exception:
                pass

            drawdown_series.append({
                "Water_Year": int(wy),
                "Dates_Full": dates_wy,
                "Q_Base_Full": qb,
                "Dates_DD": dd_dates_series,
                "Q_Base_DD": seg_qb,
                "Q_Fit_DD": np.exp(log_q0 - alpha_wy * t_dd),
                "Q_Fit_NL_DD": q_fit_nl_dd,
                "Alpha_WY": alpha_wy,
                "R2_WY": r2_wy,
                "Wittenberg_b_WY": witt_b_wy,
                "R2_NL_WY": r2_nl_wy,
                "Peak_Date": d_peak,
                "Trough_Date": d_trough,
            })
        else:
            alpha_wy = r2_wy = witt_a_wy = witt_b_wy = r2_nl_wy = rmse_nl_wy = delta_rmse_nl = np.nan
            err = {"RMSE": np.nan, "MAE": np.nan, "NRMSE_%": np.nan, "PBIAS_%": np.nan, "NSE": np.nan, "KGE": np.nan}

        wet_q = grp[grp["Month"].isin(wet_months)][baseflow_col]
        dry_q = grp[grp["Month"].isin(dry_months)][baseflow_col]
        wet_p50 = float(wet_q.median()) if len(wet_q) else np.nan
        dry_p50 = float(dry_q.median()) if len(dry_q) else np.nan
        sr = float(wet_p50 / dry_p50) if (np.isfinite(wet_p50) and np.isfinite(dry_p50) and dry_p50 > 0) else np.nan
        q_tot_sum = float(np.sum(qt))
        wy_bfi = float(100.0 * np.sum(qb) / q_tot_sum) if q_tot_sum > 0 else np.nan
        dd_bfi = (
            float(100.0 * np.sum(seg_qb) / np.sum(seg_qt))
            if np.sum(seg_qt) > 0
            else np.nan
        )

        if "Q_Base_RecCurve_Linear" in grp.columns and q_tot_sum > 0:
            qw = pd.to_numeric(grp["Q_Base_RecCurve_Linear"], errors="coerce").to_numpy(dtype=float)
            qw_lo = pd.to_numeric(grp.get("Q_Base_RecCurve_Linear_Low", grp["Q_Base_RecCurve_Linear"]), errors="coerce").to_numpy(dtype=float)
            qw_hi = pd.to_numeric(grp.get("Q_Base_RecCurve_Linear_High", grp["Q_Base_RecCurve_Linear"]), errors="coerce").to_numpy(dtype=float)
            wy_bfi_reclin = float(100.0 * np.nansum(qw) / q_tot_sum)
            wy_bfi_reclin_lo = float(100.0 * np.nansum(qw_lo) / q_tot_sum)
            wy_bfi_reclin_hi = float(100.0 * np.nansum(qw_hi) / q_tot_sum)
            wy_reclin_mean_qb = float(np.nanmean(qw))
            wy_reclin_rec_days = int(np.sum((qt > 0) & np.isclose(qw, qt, rtol=1e-6, atol=1e-9)))
        else:
            wy_bfi_reclin = wy_bfi_reclin_lo = wy_bfi_reclin_hi = wy_reclin_mean_qb = np.nan
            wy_reclin_rec_days = 0

        wy_bfi_witt_nl = float(100.0 * pd.to_numeric(grp["Q_Base_Wittenberg_Nonlinear"], errors="coerce").sum() / q_tot_sum) if ("Q_Base_Wittenberg_Nonlinear" in grp.columns and q_tot_sum > 0) else np.nan
        wy_bfi_lh_reccal = float(100.0 * pd.to_numeric(grp["Q_Base_LH_RecCal"], errors="coerce").sum() / q_tot_sum) if ("Q_Base_LH_RecCal" in grp.columns and q_tot_sum > 0) else np.nan
        wy_bfi_cm = float(100.0 * pd.to_numeric(grp["Q_Base_ChapmanMaxwell"], errors="coerce").sum() / q_tot_sum) if ("Q_Base_ChapmanMaxwell" in grp.columns and q_tot_sum > 0) else np.nan
        wy_bfi_ukih = float(100.0 * pd.to_numeric(grp["Q_Base_UKIH"], errors="coerce").sum() / q_tot_sum) if ("Q_Base_UKIH" in grp.columns and q_tot_sum > 0) else np.nan
        wy_bfi_lh = float(100.0 * pd.to_numeric(grp["Q_Base_LyneHollick"], errors="coerce").sum() / q_tot_sum) if ("Q_Base_LyneHollick" in grp.columns and q_tot_sum > 0) else np.nan
        wy_bfi_ens = float(np.nanmean([wy_bfi_reclin, wy_bfi_witt_nl, wy_bfi, wy_bfi_cm, wy_bfi_lh_reccal, wy_bfi_ukih, wy_bfi_lh]))

        # Non-circular raw-streamflow lower-envelope seasonal drawdown (independent of Eckhardt filter!)
        env_bin = CYCLE_BFAST_CONFIG.water_year_raw_envelope_bin_days
        s_raw = grp.set_index("Date")["Streamflow"].resample(f"{env_bin}D").min().dropna()
        alpha_raw_env = r2_raw_env = np.nan
        dd_days_raw_env = np.nan
        raw_env_dates = raw_env_pts = raw_env_fit = None
        if len(s_raw) >= 5:
            pk_env = int(np.argmax(s_raw.values[:-2]))
            tr_env = pk_env + int(np.argmin(s_raw.values[pk_env:]))
            if tr_env - pk_env >= 3:
                sub_env = s_raw.iloc[pk_env:tr_env + 1]
                td_env = (sub_env.index - sub_env.index[0]).days.to_numpy(dtype=float)
                vals_env = sub_env.to_numpy(dtype=float)
                valid_e = np.isfinite(vals_env) & (vals_env > 0)
                if int(valid_e.sum()) >= 4 and np.std(td_env[valid_e]) > 0:
                    lq_e = np.log(np.clip(vals_env[valid_e], EPSILON, None))
                    sl_e, ic_e = np.polyfit(td_env[valid_e], lq_e, 1)
                    alpha_raw_env = float(-sl_e)
                    ss_tot_e = float(np.sum((lq_e - np.mean(lq_e)) ** 2))
                    r2_raw_env = float(1.0 - np.sum((lq_e - (ic_e + sl_e * td_env[valid_e])) ** 2) / ss_tot_e) if ss_tot_e > 0 else np.nan
                    dd_days_raw_env = int(td_env[-1]) + env_bin
                    raw_env_dates = pd.Series(sub_env.index[valid_e])
                    raw_env_pts = vals_env[valid_e]
                    raw_env_fit = np.exp(ic_e + sl_e * td_env[valid_e])

        if drawdown_series and drawdown_series[-1]["Water_Year"] == int(wy):
            drawdown_series[-1]["RMSE_WY"] = err["RMSE"]
            drawdown_series[-1]["Dates_RawEnv"] = raw_env_dates
            drawdown_series[-1]["Q_RawEnv_Pts"] = raw_env_pts
            drawdown_series[-1]["Q_Fit_RawEnv"] = raw_env_fit
            drawdown_series[-1]["Alpha_RawEnv"] = alpha_raw_env
            drawdown_series[-1]["R2_RawEnv"] = r2_raw_env

        if np.isfinite(r2_wy) and r2_wy >= 0.70:
            wy_quality = "Good"
        elif np.isfinite(r2_wy) and r2_wy >= 0.50:
            wy_quality = "Moderate"
        else:
            wy_quality = "Wet_Summer_Poor_Fit"

        rows.append({
            "Water_Year": int(wy),
            "WY_Start_Date": d_start,
            "WY_End_Date": d_end,
            "Observed_Days": int(len(grp)),
            "WY_Span_Days": span_days,
            "WY_Completeness_%": float(100.0 * len(grp) / span_days) if span_days > 0 else np.nan,
            "Zero_Flow_Days": int(np.sum(qt == 0.0)),
            "Zero_Flow_%": float(100.0 * np.sum(qt == 0.0) / len(grp)) if len(grp) > 0 else np.nan,
            "Peak_Date": d_peak,
            "Trough_Date": d_trough,
            "Drawdown_Days": dd_days,
            "Pre_Peak_Days": pre_peak_recharge_days,
            "Post_Trough_Days": post_trough_days,
            "Q_Base_Peak": float(qb[pk_idx]),
            "Q_Base_Trough": qb_tr_val,
            "Trough_Extended_Past_WY": bool(trough_extended),
            "Drawdown_Fraction": float((qb[pk_idx] - qb_tr_val) / qb[pk_idx]) if qb[pk_idx] > 0 else np.nan,
            "WY_Mean_Baseflow": float(np.mean(qb)),
            "WY_Median_Baseflow": float(np.median(qb)),
            "WY_Q10_Baseflow": float(np.percentile(qb, 10)),
            "WY_Q90_Baseflow": float(np.percentile(qb, 90)),
            "Wet_Season_Baseflow_P50": wet_p50,
            "Dry_Season_Baseflow_P50": dry_p50,
            "Wet_Dry_Season_Ratio_SR": sr,
            "WY_BFI_RecCurve_Linear_%": wy_bfi_reclin,
            "WY_BFI_RecCurve_Linear_Low_%": wy_bfi_reclin_lo,
            "WY_BFI_RecCurve_Linear_High_%": wy_bfi_reclin_hi,
            "WY_RecCurve_Mean_Baseflow": wy_reclin_mean_qb,
            "WY_RecCurve_Direct_Days": wy_reclin_rec_days,
            "WY_BFI_Wittenberg_Nonlinear_%": wy_bfi_witt_nl,
            "WY_BFI_%": wy_bfi,
            "WY_BFI_ChapmanMaxwell_%": wy_bfi_cm,
            "WY_BFI_LH_RecCal_%": wy_bfi_lh_reccal,
            "WY_BFI_UKIH_%": wy_bfi_ukih,
            "WY_BFI_LyneHollick_%": wy_bfi_lh,
            "WY_BFI_Ensemble_Mean_%": wy_bfi_ens,
            "Drawdown_BFI_%": dd_bfi,
            "Alpha_WY_Drawdown": alpha_wy,
            "Recession_k_WY": float(np.exp(-alpha_wy)) if np.isfinite(alpha_wy) else np.nan,
            "Half_Life_WY_Days": float(np.log(2.0) / alpha_wy) if (np.isfinite(alpha_wy) and alpha_wy > 0) else np.nan,
            "R2_WY_Drawdown": r2_wy,
            "WY_Drawdown_Quality": wy_quality,
            "RMSE_WY": err["RMSE"],
            "NSE_WY": err["NSE"],
            "KGE_WY": err["KGE"],
            "Wittenberg_a_WY": witt_a_wy,
            "Wittenberg_b_WY": witt_b_wy,
            "R2_WY_Nonlinear": r2_nl_wy,
            "RMSE_WY_Nonlinear": rmse_nl_wy,
            "Delta_RMSE_NL_vs_Exp": delta_rmse_nl,
            "Drawdown_Days_RawEnvelope": dd_days_raw_env,
            "Alpha_WY_RawEnvelope": alpha_raw_env,
            "R2_WY_RawEnvelope": r2_raw_env,
        })

    return pd.DataFrame(rows), drawdown_series


# ============================================================
# 2. WITHIN-YEAR SEGMENTED BASEFLOW BREAKPOINTS (MILLER ET AL. 2015)
# ============================================================

def _segment_single_water_year(
    dates_wy: pd.Series,
    qb_wy: np.ndarray,
    bin_days: int = CYCLE_BFAST_CONFIG.within_year_bin_days,
    min_seg_days: int = CYCLE_BFAST_CONFIG.within_year_min_segment_days,
    max_breaks: int = CYCLE_BFAST_CONFIG.within_year_max_breakpoints,
    slope_thresh: float = CYCLE_BFAST_CONFIG.within_year_slope_threshold_per_day,
    use_continuous_hinge: bool = CYCLE_BFAST_CONFIG.within_year_use_continuous_hinge,
) -> tuple[list[pd.Timestamp], list[dict], np.ndarray, np.ndarray]:
    """
    Piecewise-linear segmentation on binned log(Q_base) inside a single Water Year (v15).
    Uses global AR(1)-adjusted BIC selection (no premature greedy stop at m=1) and
    defaults to continuous-hinge piecewise-linear segments so mid-year snowmelt peaks
    (Recharge -> Recession) are resolved cleanly without over-penalizing discontinuities.
    """
    t_days = (dates_wy - dates_wy.iloc[0]).dt.days.to_numpy(dtype=float)
    n_bins = max(1, len(qb_wy) // bin_days)
    bins = np.array_split(np.arange(len(qb_wy)), n_bins)
    t_b = np.array([float(np.mean(t_days[b])) for b in bins], dtype=float)
    y_b = np.array([float(np.mean(np.log(np.clip(qb_wy[b], EPSILON, None)))) for b in bins], dtype=float)
    d_b = [dates_wy.iloc[b[len(b) // 2]] for b in bins]

    n = len(y_b)
    min_seg = max(2, int(round(min_seg_days / float(bin_days))))
    if n < 2 * min_seg:
        return [], [], np.array([]), np.array([])

    max_m = min(max_breaks, n // min_seg - 1)
    if max_m < 1:
        return [], [], np.array([]), np.array([])

    min_sse_red = CYCLE_BFAST_CONFIG.within_year_min_sse_reduction

    if use_continuous_hinge:
        def _fit_hinges(bp_list: list[int]) -> tuple[float, np.ndarray, np.ndarray]:
            cols = [np.ones(n), t_b] + [np.maximum(0.0, t_b - t_b[b]) for b in bp_list]
            Xh = np.column_stack(cols)
            beta_h, _, _, _ = np.linalg.lstsq(Xh, y_b, rcond=None)
            yh = Xh @ beta_h
            return float(np.sum((y_b - yh) ** 2)), beta_h, yh

        sse0, b0, yh0 = _fit_hinges([])
        best_by_m: dict[int, tuple[float, list[int], np.ndarray, np.ndarray]] = {0: (sse0, [], b0, yh0)}

        best1 = (np.inf, [], b0, yh0)
        for b1 in range(min_seg, n - min_seg + 1):
            s, bt, yh = _fit_hinges([b1])
            if s < best1[0]:
                best1 = (s, [b1], bt, yh)
        if np.isfinite(best1[0]):
            best_by_m[1] = best1

        if max_m >= 2:
            best2 = (np.inf, [], b0, yh0)
            for b1 in range(min_seg, n - 2 * min_seg + 1):
                for b2 in range(b1 + min_seg, n - min_seg + 1):
                    s, bt, yh = _fit_hinges([b1, b2])
                    if s < best2[0]:
                        best2 = (s, [b1, b2], bt, yh)
            if np.isfinite(best2[0]):
                best_by_m[2] = best2

        if max_m >= 3 and n >= 4 * min_seg:
            best3 = (np.inf, [], b0, yh0)
            step = 2 if n > 40 else 1
            grid = list(range(min_seg, n - min_seg + 1, step))
            for i1, b1 in enumerate(grid):
                for i2 in range(i1 + 1, len(grid)):
                    b2 = grid[i2]
                    if b2 - b1 < min_seg:
                        continue
                    for i3 in range(i2 + 1, len(grid)):
                        b3 = grid[i3]
                        if b3 - b2 < min_seg:
                            continue
                        s, bt, yh = _fit_hinges([b1, b2, b3])
                        if s < best3[0]:
                            best3 = (s, [b1, b2, b3], bt, yh)
            if np.isfinite(best3[0]) and step > 1:
                c1, c2, c3 = best3[1]
                for d1 in (-1, 0, 1):
                    for d2 in (-1, 0, 1):
                        for d3 in (-1, 0, 1):
                            nb1, nb2, nb3 = c1 + d1, c2 + d2, c3 + d3
                            if nb1 >= min_seg and (nb2 - nb1) >= min_seg and (nb3 - nb2) >= min_seg and (n - nb3) >= min_seg:
                                s, bt, yh = _fit_hinges([nb1, nb2, nb3])
                                if s < best3[0]:
                                    best3 = (s, [nb1, nb2, nb3], bt, yh)
            if np.isfinite(best3[0]):
                best_by_m[3] = best3

        ref_res = y_b - best_by_m[max(best_by_m)][3]
        denom_ar = float(np.sum(ref_res[:-1] ** 2))
        phi_ar = float(np.clip(np.sum(ref_res[:-1] * ref_res[1:]) / denom_ar, 0.0, 0.70)) if denom_ar > 1e-12 else 0.0
        n_eff = max(12.0, float(n) * (1.0 - phi_ar) / (1.0 + phi_ar))

        bics = {
            m: n_eff * np.log(max(vals[0], 1e-18) / n) + (2 + 2 * m) * np.log(n_eff)
            for m, vals in best_by_m.items()
        }
        best_m = min(bics, key=bics.get)
        if best_m > 0 and sse0 > 0 and ((sse0 - best_by_m[best_m][0]) / sse0) < min_sse_red:
            best_m = 0

        _, bps, bt_final, y_hat = best_by_m[best_m]
        slopes = np.cumsum(bt_final[1:])
        bounds = [0] + sorted(bps) + [n]
        segs = []
        for seg_i in range(len(bounds) - 1):
            a0, a1 = bounds[seg_i], bounds[seg_i + 1]
            slope = float(slopes[seg_i])
            regime = "Recession" if slope < -slope_thresh else ("Recharge" if slope > slope_thresh else "Stable")
            segs.append({
                "Phase": seg_i + 1,
                "Start_Date": d_b[a0],
                "End_Date": d_b[a1 - 1],
                "Start_WY_Day": int(round(t_b[a0])) + 1,
                "End_WY_Day": int(round(t_b[a1 - 1])) + 1,
                "Duration_Days": int(round(t_b[a1 - 1] - t_b[a0])) + bin_days,
                "Slope_LogQ_Per_Day": slope,
                "Alpha_Phase": float(-slope) if slope < 0 else np.nan,
                "Regime": regime,
            })
        bp_dates = [d_b[b] for b in sorted(bps)]
        return bp_dates, segs, np.asarray(d_b), np.exp(y_hat)

    # Discontinuous Bai-Perron DP fallback (global BIC, no greedy break)
    X = np.column_stack([np.ones(n), t_b])
    k = 2
    sse = np.full((n + 1, n + 1), np.inf, dtype=float)
    for i in range(0, n - min_seg + 1):
        for j in range(i + min_seg, n + 1):
            Xi, yi = X[i:j], y_b[i:j]
            beta, _, _, _ = np.linalg.lstsq(Xi, yi, rcond=None)
            sse[i, j] = float(np.sum((yi - Xi @ beta) ** 2))

    dp = np.full((max_m + 1, n + 1), np.inf, dtype=float)
    prev = np.full((max_m + 1, n + 1), -1, dtype=int)
    dp[0, :] = sse[0, :]
    for m in range(1, max_m + 1):
        for j in range((m + 1) * min_seg, n + 1):
            cands = dp[m - 1, m * min_seg:j - min_seg + 1] + sse[m * min_seg:j - min_seg + 1, j]
            rel = int(np.argmin(cands))
            dp[m, j] = float(cands[rel])
            prev[m, j] = m * min_seg + rel

    ref_m = min(2, max_m)
    ref_bps, cur_r = [], n
    for m_r in range(ref_m, 0, -1):
        b_r = int(prev[m_r, cur_r])
        ref_bps.append(b_r)
        cur_r = b_r
    ref_bounds = [0] + sorted(ref_bps) + [n]
    res_parts = []
    for r_i in range(len(ref_bounds) - 1):
        r0, r1 = ref_bounds[r_i], ref_bounds[r_i + 1]
        b_ref, _, _, _ = np.linalg.lstsq(X[r0:r1], y_b[r0:r1], rcond=None)
        res_parts.append(y_b[r0:r1] - X[r0:r1] @ b_ref)
    res_ref = np.concatenate(res_parts)
    denom_ar = float(np.sum(res_ref[:-1] ** 2))
    phi_ar = float(np.clip(np.sum(res_ref[:-1] * res_ref[1:]) / denom_ar, 0.0, 0.70)) if denom_ar > 1e-12 else 0.0
    n_eff = max(float(2 * k + 4), float(n) * (1.0 - phi_ar) / (1.0 + phi_ar))

    bics_dp = {m: n_eff * np.log(dp[m, n] / n) + ((m + 1) * k + m) * np.log(n_eff) for m in range(0, max_m + 1) if np.isfinite(dp[m, n]) and dp[m, n] > 0}
    best_m = min(bics_dp, key=bics_dp.get) if bics_dp else 0
    if best_m > 0 and dp[0, n] > 0 and ((dp[0, n] - dp[best_m, n]) / dp[0, n]) < min_sse_red:
        best_m = 0

    bps, cur = [], n
    for m in range(best_m, 0, -1):
        bp = int(prev[m, cur])
        bps.append(bp)
        cur = bp
    bps = sorted(bps)

    bounds = [0] + bps + [n]
    y_hat = np.empty(n, dtype=float)
    segs = []
    for seg_i in range(len(bounds) - 1):
        a0, a1 = bounds[seg_i], bounds[seg_i + 1]
        beta, _, _, _ = np.linalg.lstsq(X[a0:a1], y_b[a0:a1], rcond=None)
        y_hat[a0:a1] = X[a0:a1] @ beta
        slope = float(beta[1])
        regime = "Recession" if slope < -slope_thresh else ("Recharge" if slope > slope_thresh else "Stable")
        segs.append({
            "Phase": seg_i + 1,
            "Start_Date": d_b[a0],
            "End_Date": d_b[a1 - 1],
            "Start_WY_Day": int(round(t_b[a0])) + 1,
            "End_WY_Day": int(round(t_b[a1 - 1])) + 1,
            "Duration_Days": int(round(t_b[a1 - 1] - t_b[a0])) + bin_days,
            "Slope_LogQ_Per_Day": slope,
            "Alpha_Phase": float(-slope) if slope < 0 else np.nan,
            "Regime": regime,
        })

    bp_dates = [d_b[b] for b in bps]
    return bp_dates, segs, np.asarray(d_b), np.exp(y_hat)


def analyze_within_year_breakpoints(
    valid_daily: pd.DataFrame,
    wy_start_month: int,
    baseflow_col: str = "Q_Base_Eckhardt",
) -> tuple[pd.DataFrame, dict[int, dict]]:
    """Run piecewise-linear segmented regression inside every complete Water Year."""
    min_days = CYCLE_BFAST_CONFIG.water_year_min_observed_days
    df = valid_daily.copy()
    df["Water_Year"] = assign_water_year(df["Date"], wy_start_month)

    records = []
    wy_seg_details: dict[int, dict] = {}

    for wy, grp in df.groupby("Water_Year", sort=True):
        grp = grp.sort_values("Date").reset_index(drop=True)
        if len(grp) < min_days:
            continue

        bp_dates, segs, d_bins, q_fit_bins = _segment_single_water_year(
            grp["Date"], grp[baseflow_col].to_numpy(dtype=float)
        )
        wy_seg_details[int(wy)] = {
            "bp_dates": bp_dates,
            "segs": segs,
            "d_bins": d_bins,
            "q_fit_bins": q_fit_bins,
        }
        bp_str = "; ".join(d.strftime("%Y-%m-%d") for d in bp_dates)
        for seg in segs:
            records.append({
                "Water_Year": int(wy),
                "Breakpoint_Count": len(bp_dates),
                "WY_Breakpoints": bp_str,
                **seg,
            })

    return pd.DataFrame(records), wy_seg_details


# ============================================================
# 3. CONTINUOUS MACRO BASEFLOW CYCLES (<1 YR, ~1 YR, >1 YR)
# ============================================================

def _season_label(month: int) -> str:
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    if month in (9, 10, 11):
        return "Autumn"
    return "Winter"


def _cycle_duration_class(days: int) -> str:
    if days < CYCLE_BFAST_CONFIG.annual_cycle_min_days:
        return "Sub-Annual (<1 yr)"
    if days <= CYCLE_BFAST_CONFIG.annual_cycle_max_days:
        return "Annual (~1 yr)"
    return "Multi-Year (>1 yr)"


def _split_near_continuous_runs(dates: pd.Series, values: pd.Series, max_gap_days: int) -> list[np.ndarray]:
    d_arr = pd.to_datetime(dates, errors="coerce").to_numpy()
    v_arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    valid = pd.notna(dates).to_numpy() & np.isfinite(v_arr) & (v_arr > 0)

    runs = []
    cur: list[int] = []
    for i in range(len(v_arr)):
        if not valid[i]:
            continue
        if cur:
            gap = (pd.Timestamp(d_arr[i]).date() - pd.Timestamp(d_arr[cur[-1]]).date()).days
            if gap > max_gap_days:
                runs.append(np.asarray(cur, dtype=int))
                cur = []
        cur.append(i)
    if cur:
        runs.append(np.asarray(cur, dtype=int))
    return runs


def detect_macro_baseflow_cycles(
    sep_df: pd.DataFrame,
    baseflow_col: str = "Q_Base_Eckhardt",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect continuous peak -> trough -> next peak macro baseflow cycles."""
    working = sep_df.reset_index(drop=True).copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    q_base = pd.to_numeric(working[baseflow_col], errors="coerce")
    q_total = pd.to_numeric(working["Streamflow"], errors="coerce")

    smooth_window = CYCLE_BFAST_CONFIG.cycle_smoothing_days
    min_dist = CYCLE_BFAST_CONFIG.cycle_min_peak_distance_days
    snap_r = CYCLE_BFAST_CONFIG.cycle_snap_radius_days
    max_gap = CYCLE_BFAST_CONFIG.cycle_max_gap_days

    qb_smooth_full = np.full(len(working), np.nan, dtype=float)
    runs = _split_near_continuous_runs(working["Date"], q_base, max_gap_days=max_gap)

    valid_qb = q_base.to_numpy(dtype=float)
    valid_qb = valid_qb[np.isfinite(valid_qb) & (valid_qb > 0)]
    if len(valid_qb) < min_dist:
        return pd.DataFrame(), qb_smooth_full

    iqr_log = float(np.percentile(np.log(valid_qb), 75) - np.percentile(np.log(valid_qb), 25))
    min_prom = max(
        CYCLE_BFAST_CONFIG.cycle_min_log_prominence_iqr_factor * iqr_log,
        CYCLE_BFAST_CONFIG.cycle_min_log_prominence_floor,
    )

    cycles = []
    cycle_counter = 0

    for run_idx in runs:
        if len(run_idx) < min_dist + 30:
            continue

        qb_run = q_base.iloc[run_idx].to_numpy(dtype=float)
        qb_s = pd.Series(qb_run).rolling(window=smooth_window, center=True, min_periods=1).mean().to_numpy(dtype=float)
        qb_smooth_full[run_idx] = qb_s
        log_qb_s = np.log(np.clip(qb_s, EPSILON, None))

        peaks_local, _ = find_peaks(log_qb_s, distance=min_dist, prominence=min_prom)
        if len(peaks_local) < 2:
            continue

        snapped_peaks = []
        for p in peaks_local:
            lo, hi = max(0, int(p) - snap_r), min(len(qb_run) - 1, int(p) + snap_r)
            p_raw = lo + int(np.argmax(qb_run[lo:hi + 1]))
            if not snapped_peaks or p_raw > snapped_peaks[-1] + 30:
                snapped_peaks.append(p_raw)

        for k in range(len(snapped_peaks) - 1):
            p1, p2 = snapped_peaks[k], snapped_peaks[k + 1]
            if p2 <= p1 + 30:
                continue

            trough_s = p1 + int(np.argmin(qb_s[p1:p2 + 1]))
            t_lo, t_hi = max(p1 + 1, trough_s - snap_r), min(p2 - 1, trough_s + snap_r)
            trough_raw = t_lo + int(np.argmin(qb_run[t_lo:t_hi + 1])) if t_hi >= t_lo else max(p1 + 1, min(p2 - 1, trough_s))

            g_start, g_trough, g_end = int(run_idx[p1]), int(run_idx[trough_raw]), int(run_idx[p2])
            d_start, d_trough, d_end = working["Date"].iloc[g_start], working["Date"].iloc[g_trough], working["Date"].iloc[g_end]

            drawdown_days = int((d_trough - d_start).days)
            recharge_days = int((d_end - d_trough).days)
            cycle_days = int((d_end - d_start).days)
            if drawdown_days <= 0 or cycle_days <= 0:
                continue

            seg_qb = q_base.iloc[g_start:g_end + 1].to_numpy(dtype=float)
            seg_qt = q_total.iloc[g_start:g_end + 1].to_numpy(dtype=float)
            vc = np.isfinite(seg_qb) & np.isfinite(seg_qt) & (seg_qt > 0)
            cycle_bfi = float(100.0 * np.sum(seg_qb[vc]) / np.sum(seg_qt[vc])) if int(vc.sum()) > 0 else np.nan

            seg_dd_qb = q_base.iloc[g_start:g_trough + 1].to_numpy(dtype=float)
            t_dd = (working["Date"].iloc[g_start:g_trough + 1] - d_start).dt.days.to_numpy(dtype=float)
            vdd = np.isfinite(seg_dd_qb) & (seg_dd_qb > 0)
            if int(vdd.sum()) >= 5 and np.std(t_dd[vdd]) > 0:
                lq_dd = np.log(np.clip(seg_dd_qb[vdd], EPSILON, None))
                slope_dd, intercept_dd = np.polyfit(t_dd[vdd], lq_dd, 1)
                alpha_macro = float(-slope_dd)
                ss_tot = float(np.sum((lq_dd - np.mean(lq_dd)) ** 2))
                r2_macro = float(1.0 - np.sum((lq_dd - (intercept_dd + slope_dd * t_dd[vdd])) ** 2) / ss_tot) if ss_tot > 0 else np.nan
            else:
                alpha_macro, r2_macro = np.nan, np.nan

            q_peak, q_trough = float(q_base.iloc[g_start]), float(q_base.iloc[g_trough])
            cycle_counter += 1
            cycles.append({
                "Cycle_ID": f"Cycle_{cycle_counter:03d}",
                "Start_Year": int(d_start.year),
                "Start_Season": _season_label(int(d_start.month)),
                "Duration_Class": _cycle_duration_class(cycle_days),
                "Start_Peak_Date": d_start,
                "Trough_Date": d_trough,
                "End_Peak_Date": d_end,
                "Cycle_Days": cycle_days,
                "Cycle_Months": round(cycle_days / 30.4375, 2),
                "Drawdown_Days": drawdown_days,
                "Recharge_Days": recharge_days,
                "Q_Base_Peak": q_peak,
                "Q_Base_Trough": q_trough,
                "Drawdown_Fraction": float((q_peak - q_trough) / q_peak) if q_peak > 0 else np.nan,
                "Mean_Q_Base": float(np.nanmean(seg_qb)),
                "Cycle_BFI_%": cycle_bfi,
                "Alpha_Macro_Drawdown": alpha_macro,
                "R2_Macro_Drawdown": r2_macro,
                "Macro_Drawdown_Quality": (
                    "Good" if (np.isfinite(r2_macro) and r2_macro >= 0.70)
                    else ("Moderate" if (np.isfinite(r2_macro) and r2_macro >= 0.50) else "Poor")
                ),
            })

    return pd.DataFrame(cycles), qb_smooth_full


# ============================================================
# 4. MANN-KENDALL (HAMED-RAO) & MULTI-YEAR BFAST
# ============================================================

def mann_kendall_theil_sen(values: np.ndarray, steps_per_decade: float = 10.0) -> dict:
    """Hamed & Rao (1998) autocorrelation-adjusted Mann-Kendall + Theil-Sen slope."""
    y = np.asarray(values, dtype=float)
    t = np.arange(len(y), dtype=float)
    mask = np.isfinite(y)
    y, t = y[mask], t[mask]
    n = len(y)
    if n < 6:
        return {"N": n, "MK_Tau": np.nan, "MK_Z": np.nan, "MK_p_value": np.nan, "Sen_Slope_Per_Decade": np.nan, "Trend_Direction": "Insufficient_Data"}

    S = 0
    slopes = []
    for i in range(n - 1):
        dy = y[i + 1:] - y[i]
        dt = t[i + 1:] - t[i]
        S += int(np.sum(np.sign(dy)))
        slopes.extend((dy / dt).tolist())

    sen_slope = float(np.median(slopes))
    tau = float(2.0 * S / (n * (n - 1)))

    _, counts = np.unique(y, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0

    y_detrend = y - sen_slope * (t - np.mean(t))
    r_centered = stats.rankdata(y_detrend) - 0.5 * (n + 1)
    denom = float(np.sum(r_centered ** 2))
    ess_factor = 1.0
    if denom > 0 and n >= 10:
        max_lag = min(n - 2, max(1, int(np.floor(n / 3))))
        z_crit = 1.96 / np.sqrt(n)
        corr_sum = 0.0
        for lag in range(1, max_lag + 1):
            r_k = float(np.sum(r_centered[lag:] * r_centered[:-lag]) / denom)
            if abs(r_k) > z_crit:
                corr_sum += (n - lag) * (n - lag - 1) * (n - lag - 2) * r_k
        ess_factor = max(1.0, 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * corr_sum)

    var_adj = max(var_s * ess_factor, 1e-12)
    z = (S - 1.0) / np.sqrt(var_adj) if S > 0 else ((S + 1.0) / np.sqrt(var_adj) if S < 0 else 0.0)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    direction = ("Increasing (p<0.05)" if z > 0 else "Decreasing (p<0.05)") if p_val < 0.05 else "No Significant Trend"

    return {
        "N": n, "MK_Tau": tau, "MK_Z": float(z), "MK_p_value": p_val,
        "Sen_Slope_Per_Decade": float(sen_slope * steps_per_decade), "Trend_Direction": direction,
    }


def _design_trend(t: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(t), t])


def _design_harmonic(t: np.ndarray, period: float = 12.0, order: int = 2) -> np.ndarray:
    cols = []
    for k in range(1, order + 1):
        ang = 2.0 * np.pi * k * t / period
        cols.extend([np.sin(ang), np.cos(ang)])
    return np.column_stack(cols)


def _ols_sse(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    mask = np.isfinite(y)
    Xm, ym = X[mask], y[mask]
    if len(ym) <= Xm.shape[1]:
        return np.inf, np.full(X.shape[1], np.nan)
    beta, _, _, _ = np.linalg.lstsq(Xm, ym, rcond=None)
    return float(np.sum((ym - Xm @ beta) ** 2)), beta


def _fast_sup_f_stat(X: np.ndarray, y: np.ndarray, min_seg: int) -> tuple[float, int]:
    """O(n) vectorized exact OLS Sup-F statistic across split points bp in [min_seg, n - min_seg]."""
    n, k = X.shape
    mask = np.isfinite(y)
    n_valid = int(mask.sum())
    if n < 2 * min_seg or n_valid <= 2 * k + 2:
        return 0.0, -1

    Xm, ym = X[mask], y[mask]
    beta_full, _, _, _ = np.linalg.lstsq(Xm, ym, rcond=None)
    sse_full = float(np.sum((ym - Xm @ beta_full) ** 2))
    if sse_full <= 1e-15:
        return 0.0, -1

    yv = np.where(mask, y, 0.0)
    Xv = np.where(mask[:, None], X, 0.0)
    c_cnt = np.concatenate([[0], np.cumsum(mask.astype(int))])
    outer = Xv[:, :, None] * Xv[:, None, :]
    c_xtx = np.concatenate([np.zeros((1, k, k)), np.cumsum(outer, axis=0)], axis=0)
    c_xty = np.concatenate([np.zeros((1, k)), np.cumsum(Xv * yv[:, None], axis=0)], axis=0)
    c_yty = np.concatenate([[0.0], np.cumsum(yv * yv)])

    bps = np.arange(min_seg, n - min_seg + 1)
    n1 = c_cnt[bps]
    n2 = n_valid - n1
    ok = (n1 > k) & (n2 > k)
    if not np.any(ok):
        return 0.0, -1
    bps_ok = bps[ok]

    eye_eps = 1e-12 * np.eye(k)[None, :, :]
    A1 = c_xtx[bps_ok] + eye_eps
    b1 = c_xty[bps_ok]
    yy1 = c_yty[bps_ok]

    A2 = (c_xtx[n][None, :, :] - c_xtx[bps_ok]) + eye_eps
    b2 = c_xty[n][None, :] - b1
    yy2 = c_yty[n] - yy1

    beta1 = np.linalg.solve(A1, b1[:, :, None])[:, :, 0]
    beta2 = np.linalg.solve(A2, b2[:, :, None])[:, :, 0]
    sse1 = np.maximum(0.0, yy1 - np.sum(beta1 * b1, axis=1))
    sse2 = np.maximum(0.0, yy2 - np.sum(beta2 * b2, axis=1))
    sse_split = sse1 + sse2

    valid_f = sse_split > 1e-15
    if not np.any(valid_f):
        return 0.0, -1
    f_vals = np.where(valid_f, ((sse_full - sse_split) / k) / (sse_split / (n_valid - 2 * k)), 0.0)
    idx_max = int(np.argmax(f_vals))
    return float(f_vals[idx_max]), int(bps_ok[idx_max])


def _sup_f_test(
    X: np.ndarray,
    y: np.ndarray,
    min_seg: int,
    n_boot: int = CYCLE_BFAST_CONFIG.bfast_supf_bootstrap_iterations,
    seed: int = 42,
) -> tuple[float, float, int]:
    """
    Vectorized AR(1) Sieve-Bootstrap Sup-F structural break test (proposed composite
    procedure motivated by Diebold & Chen, 1996 and Vogelsang, 1999).
    Precomputes Gram inverses once across all candidate split points and evaluates all
    B bootstrap replicates in vectorized matrix form (exact equivalence, ~30x faster).
    """
    obs_f, best_bp = _fast_sup_f_stat(X, y, min_seg)
    if best_bp < 0 or obs_f <= 0:
        return 0.0, 1.0, -1

    n, k = X.shape
    mask = np.isfinite(y)
    n_valid = int(mask.sum())

    # Estimate residual AR(1) phi from minimum-SSE 1-break residuals
    res_split = np.full(n, np.nan, dtype=float)
    for s0, s1 in ((0, best_bp), (best_bp, n)):
        m_sub = mask[s0:s1]
        if int(m_sub.sum()) > k:
            Xs, ys = X[s0:s1][m_sub], y[s0:s1][m_sub]
            bs, _, _, _ = np.linalg.lstsq(Xs, ys, rcond=None)
            tmp = np.full(s1 - s0, np.nan, dtype=float)
            tmp[m_sub] = ys - Xs @ bs
            res_split[s0:s1] = tmp

    pair_ok = np.isfinite(res_split[:-1]) & np.isfinite(res_split[1:])
    if int(pair_ok.sum()) >= 10:
        r0 = res_split[:-1][pair_ok]
        r1 = res_split[1:][pair_ok]
        denom = float(np.sum(r0 ** 2))
        phi = float(np.clip(np.sum(r0 * r1) / denom, -0.85, 0.85)) if denom > 1e-12 else 0.0
    else:
        phi = 0.0

    innov = res_split[1:][pair_ok] - phi * res_split[:-1][pair_ok]
    innov = innov - np.mean(innov)
    if len(innov) < 10 or np.std(innov) <= 1e-12:
        return obs_f, 1.0, best_bp

    # Precompute fixed Gram inverses once for all valid candidate split points!
    Xv = np.where(mask[:, None], X, 0.0)
    c_cnt = np.concatenate([[0], np.cumsum(mask.astype(int))])
    outer = Xv[:, :, None] * Xv[:, None, :]
    c_xtx = np.concatenate([np.zeros((1, k, k)), np.cumsum(outer, axis=0)], axis=0)
    bps = np.arange(min_seg, n - min_seg + 1)
    n1 = c_cnt[bps]
    n2 = n_valid - n1
    ok = (n1 > k) & (n2 > k)
    if not np.any(ok):
        return obs_f, 1.0, best_bp
    bps_ok = bps[ok]

    eye_eps = 1e-12 * np.eye(k)
    A_full_inv = np.linalg.inv(c_xtx[n] + eye_eps)
    A1_inv = np.linalg.inv(c_xtx[bps_ok] + eye_eps[None, :, :])          # (M, k, k)
    A2_inv = np.linalg.inv((c_xtx[n][None, :, :] - c_xtx[bps_ok]) + eye_eps[None, :, :])

    # Simulate all n_boot AR(1) trajectories at once: shape (B, n)
    rng = np.random.default_rng(seed)
    scale0 = 1.0 / np.sqrt(max(1.0 - phi * phi, 0.1))
    U = rng.choice(innov, size=(n_boot, n), replace=True)
    U[:, 0] *= scale0
    if abs(phi) > 1e-12:
        E = lfilter([1.0], [1.0, -phi], U, axis=1)
    else:
        E = U
    Yv = np.where(mask[None, :], E, 0.0)  # (B, n)

    # Full-sample SSE for all B replicates: yy_total - b' A_full_inv b
    xty_full = Yv @ Xv                                                   # (B, k)
    yy_full = np.sum(Yv * Yv, axis=1)                                    # (B,)
    sse_full = np.maximum(1e-15, yy_full - np.einsum("bi,ij,bj->b", xty_full, A_full_inv, xty_full))

    # Cumulative sums over time for all B replicates
    c_yy = np.concatenate([np.zeros((n_boot, 1)), np.cumsum(Yv * Yv, axis=1)], axis=1)  # (B, n+1)
    # xty_t: (B, n, k) -> cumsum over n
    c_xty = np.concatenate([np.zeros((n_boot, 1, k)), np.cumsum(Yv[:, :, None] * Xv[None, :, :], axis=1)], axis=1)

    b1 = c_xty[:, bps_ok, :]                                             # (B, M, k)
    b2 = xty_full[:, None, :] - b1                                       # (B, M, k)
    yy1 = c_yy[:, bps_ok]                                                # (B, M)
    yy2 = yy_full[:, None] - yy1                                         # (B, M)

    q1 = np.einsum("bmi,mij,bmj->bm", b1, A1_inv, b1)
    q2 = np.einsum("bmi,mij,bmj->bm", b2, A2_inv, b2)
    sse_split = np.maximum(0.0, yy1 - q1) + np.maximum(0.0, yy2 - q2)

    valid_f = sse_split > 1e-15
    df_ratio = float(n_valid - 2 * k) / float(k)
    f_vals = np.where(valid_f, ((sse_full[:, None] - sse_split) / np.where(valid_f, sse_split, 1.0)) * df_ratio, 0.0)
    sup_f_boot = np.max(f_vals, axis=1)

    exceed = int(np.sum(sup_f_boot >= obs_f))
    p_val = float((exceed + 1) / float(n_boot + 1))
    return obs_f, p_val, best_bp


def _precompute_segment_sse(X: np.ndarray, y: np.ndarray, min_seg: int) -> np.ndarray:
    """
    Exact OLS SSE[i, j] for all intervals [i, j) with j - i >= min_seg using
    O(1) cumulative-sum Gram matrices (exact equivalent of np.linalg.lstsq, ~50x faster).
    """
    n, k = X.shape
    sse = np.full((n + 1, n + 1), np.inf, dtype=float)
    valid = np.isfinite(y)
    yv = np.where(valid, y, 0.0)
    Xv = np.where(valid[:, None], X, 0.0)

    # Fast closed-form vectorized path for linear trend k == 2 with X[:, 0] == 1
    if k == 2 and np.allclose(X[:, 0], 1.0):
        c_cnt = np.concatenate([[0.0], np.cumsum(valid.astype(float))])
        t = Xv[:, 1]
        c_t = np.concatenate([[0.0], np.cumsum(t)])
        c_tt = np.concatenate([[0.0], np.cumsum(t * t)])
        c_y = np.concatenate([[0.0], np.cumsum(yv)])
        c_yy = np.concatenate([[0.0], np.cumsum(yv * yv)])
        c_ty = np.concatenate([[0.0], np.cumsum(t * yv)])

        for i in range(0, n - min_seg + 1):
            js = np.arange(i + min_seg, n + 1)
            m = c_cnt[js] - c_cnt[i]
            st = c_t[js] - c_t[i]
            stt = c_tt[js] - c_tt[i]
            sy = c_y[js] - c_y[i]
            syy = c_yy[js] - c_yy[i]
            sty = c_ty[js] - c_ty[i]

            good = m > 2.5
            sxx = np.where(good, stt - (st * st) / np.maximum(m, 1.0), 0.0)
            sxy = np.where(good, sty - (st * sy) / np.maximum(m, 1.0), 0.0)
            s_yy = np.where(good, syy - (sy * sy) / np.maximum(m, 1.0), np.inf)
            ok = good & (sxx > 1e-12)
            vals = np.where(ok, np.maximum(0.0, s_yy - (sxy * sxy) / np.maximum(sxx, 1e-12)), np.inf)
            sse[i, js] = vals
        return sse

    # General k (e.g. harmonic seasonal k=4): prefix sums of X^T X, X^T y, y^T y
    c_cnt = np.concatenate([[0], np.cumsum(valid.astype(int))])
    outer = Xv[:, :, None] * Xv[:, None, :]  # (n, k, k)
    c_xtx = np.concatenate([np.zeros((1, k, k)), np.cumsum(outer, axis=0)], axis=0)
    c_xty = np.concatenate([np.zeros((1, k)), np.cumsum(Xv * yv[:, None], axis=0)], axis=0)
    c_yty = np.concatenate([[0.0], np.cumsum(yv * yv)])

    eye_eps = 1e-12 * np.eye(k)
    for i in range(0, n - min_seg + 1):
        js = np.arange(i + min_seg, n + 1)
        m = c_cnt[js] - c_cnt[i]
        ok = m > k
        if not np.any(ok):
            continue
        js_ok = js[ok]
        A = c_xtx[js_ok] - c_xtx[i] + eye_eps[None, :, :]  # (M, k, k)
        b = c_xty[js_ok] - c_xty[i]                        # (M, k)
        yy = c_yty[js_ok] - c_yty[i]
        try:
            beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]
            vals = np.maximum(0.0, yy - np.sum(beta * b, axis=1))
            sse[i, js_ok] = vals
        except np.linalg.LinAlgError:
            for j in js_ok:
                sse[i, j], _ = _ols_sse(X[i:j], y[i:j])
    return sse


def _estimate_split_ar1(X: np.ndarray, y: np.ndarray, bp: int) -> float:
    n, k = X.shape
    mask = np.isfinite(y)
    bounds = ((0, bp), (bp, n)) if (0 < bp < n) else ((0, n),)
    res = np.full(n, np.nan, dtype=float)
    for s0, s1 in bounds:
        ms = mask[s0:s1]
        if int(ms.sum()) > k:
            Xs, ys = X[s0:s1][ms], y[s0:s1][ms]
            bs, _, _, _ = np.linalg.lstsq(Xs, ys, rcond=None)
            tmp = np.full(s1 - s0, np.nan, dtype=float)
            tmp[ms] = ys - Xs @ bs
            res[s0:s1] = tmp
    ok = np.isfinite(res[:-1]) & np.isfinite(res[1:])
    if int(ok.sum()) < 10:
        return 0.0
    r0, r1 = res[:-1][ok], res[1:][ok]
    den = float(np.sum(r0 ** 2))
    return float(np.clip(np.sum(r0 * r1) / den, -0.85, 0.85)) if den > 1e-12 else 0.0


def _ljung_box_p(residuals: np.ndarray, max_lag: int = 12) -> tuple[float, float]:
    """Compute signed lag-1 ACF and Ljung-Box Q-test p-value (up to max_lag) on finite residuals."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < max_lag + 5:
        return np.nan, np.nan
    rc = r - np.mean(r)
    den = float(np.sum(rc ** 2))
    if den <= 1e-15:
        return 0.0, 1.0
    acfs = [float(np.sum(rc[k:] * rc[:-k]) / den) for k in range(1, max_lag + 1)]
    q_stat = n * (n + 2.0) * sum((acfs[k - 1] ** 2) / (n - k) for k in range(1, max_lag + 1))
    p_lb = float(stats.chi2.sf(q_stat, df=max_lag))
    return float(acfs[0]), p_lb


def _beast_bma_breakpoints_dp(
    X: np.ndarray,
    y: np.ndarray,
    min_seg: int,
    max_breaks: int = 4,
    phi_ar: float = 0.0,
) -> dict:
    """
    Exact Dynamic-Programming Bayesian Model Averaging (DP-BMA via n_eff-BIC; Fearnhead, 2006; Kass & Raftery, 1995;
    conceptually analogous to BEAST, Zhao et al., 2019) using AR(1) effective-sample-size (n_eff) BIC log-marginal-likelihood.
    """
    n, k = X.shape
    mask = np.isfinite(y)
    n_valid = int(mask.sum())
    empty_bma = {
        "map_bps": [], "p_model": np.array([1.0]), "expected_breaks": 0.0,
        "prob_any_break": 0.0, "p_cp": np.zeros(n, dtype=float),
        "p_cp_window": np.zeros(n, dtype=float), "n_eff": float(n_valid),
    }
    if n < 2 * min_seg or n_valid < 2 * min_seg:
        return empty_bma

    sse = _precompute_segment_sse(X, y, min_seg)
    max_m = min(max_breaks, n // min_seg - 1)
    if max_m < 1:
        return empty_bma

    n_eff = max(float(2 * k + 4), float(n_valid) * (1.0 - max(0.0, phi_ar)) / (1.0 + max(0.0, phi_ar)))

    dp = np.full((max_m + 1, n + 1), np.inf, dtype=float)
    prev = np.full((max_m + 1, n + 1), -1, dtype=int)
    dp[0, :] = sse[0, :]
    for m in range(1, max_m + 1):
        for j in range((m + 1) * min_seg, n + 1):
            cands = dp[m - 1, m * min_seg:j - min_seg + 1] + sse[m * min_seg:j - min_seg + 1, j]
            rel = int(np.argmin(cands))
            dp[m, j] = float(cands[rel])
            prev[m, j] = m * min_seg + rel

    bics = np.full(max_m + 1, np.inf, dtype=float)
    for m in range(0, max_m + 1):
        if np.isfinite(dp[m, n]) and dp[m, n] > 0:
            p_params = (m + 1) * k + m
            bics[m] = n_eff * np.log(dp[m, n] / n_valid) + p_params * np.log(n_eff)

    best_m = int(np.argmin(bics))
    map_bps = []
    cur_j = n
    for m in range(best_m, 0, -1):
        bp = int(prev[m, cur_j])
        map_bps.append(bp)
        cur_j = bp
    map_bps = sorted(map_bps)

    finite_b = np.isfinite(bics)
    p_model = np.zeros(max_m + 1, dtype=float)
    if np.any(finite_b):
        log_ml = -0.5 * bics[finite_b]
        p_model[finite_b] = np.exp(log_ml - logsumexp(log_ml))
    else:
        p_model[0] = 1.0

    dp_bwd = np.full((max_m + 1, n + 1), np.inf, dtype=float)
    dp_bwd[0, :n - min_seg + 1] = sse[:n - min_seg + 1, n]
    for r in range(1, max_m + 1):
        for i_pos in range(0, n - (r + 1) * min_seg + 1):
            js = np.arange(i_pos + min_seg, n - r * min_seg + 1)
            dp_bwd[r, i_pos] = float(np.min(sse[i_pos, js] + dp_bwd[r - 1, js]))

    p_cp = np.zeros(n, dtype=float)
    for m in range(1, max_m + 1):
        if p_model[m] < 1e-5:
            continue
        for s_idx in range(m):
            r_left, r_right = s_idx, m - 1 - s_idx
            t_lo, t_hi = (r_left + 1) * min_seg, n - (r_right + 1) * min_seg
            if t_hi < t_lo:
                continue
            ts = np.arange(t_lo, t_hi + 1)
            tot_sse_t = dp[r_left, ts] + dp_bwd[r_right, ts]
            ok = np.isfinite(tot_sse_t) & (tot_sse_t > 0)
            if not np.any(ok):
                continue
            log_lik_t = -0.5 * n_eff * np.log(tot_sse_t[ok] / n_valid)
            w_t = np.exp(log_lik_t - logsumexp(log_lik_t))
            p_cp[ts[ok]] += p_model[m] * w_t

    p_cp = np.clip(p_cp, 0.0, 1.0)
    win_m = CYCLE_BFAST_CONFIG.beast_cp_window_months
    p_cp_window = np.clip(pd.Series(p_cp).rolling(win_m, center=True, min_periods=1).sum().to_numpy(dtype=float), 0.0, 1.0)

    return {
        "map_bps": map_bps, "p_model": p_model,
        "expected_breaks": float(np.sum(np.arange(max_m + 1) * p_model)),
        "prob_any_break": float(1.0 - p_model[0]),
        "p_cp": p_cp, "p_cp_window": p_cp_window, "n_eff": n_eff,
    }


def run_bfast(
    dates: pd.Series,
    values: np.ndarray,
    series_name: str,
    period: int = CYCLE_BFAST_CONFIG.bfast_period_months,
    harmonic_order: int = CYCLE_BFAST_CONFIG.bfast_harmonic_order,
    h: float = CYCLE_BFAST_CONFIG.bfast_min_segment_fraction,
    min_years: int = CYCLE_BFAST_CONFIG.bfast_min_segment_years,
    max_breaks: int = CYCLE_BFAST_CONFIG.bfast_max_breakpoints,
    alpha_sig: float = CYCLE_BFAST_CONFIG.bfast_alpha_significance,
    max_iter: int = CYCLE_BFAST_CONFIG.bfast_max_iterations,
    log_transform: bool = False,
) -> dict:
    """
    BFAST (Verbesselt et al., 2010) additive Season + Trend breakpoint decomposition.
    When min_years == 1, uses a 1-year (12-month) minimum spacing between breakpoints;
    when min_years >= 2, uses max(ceil(h*n), min_years*12) for robust multi-year regimes.
    """
    raw_y = np.asarray(values, dtype=float)
    if log_transform:
        y = np.where(np.isfinite(raw_y) & (raw_y > 0), np.log(np.clip(raw_y, EPSILON, None)), np.nan)
    else:
        y = raw_y.copy()
    n = len(y)
    n_valid = int(np.isfinite(y).sum())
    t = np.arange(n, dtype=float)

    if min_years <= 1:
        min_seg = period  # Exactly 1-year minimum spacing between consecutive breaks
    else:
        min_seg = max(int(np.ceil(h * n)), min_years * period)

    if n_valid < CYCLE_BFAST_CONFIG.bfast_min_months_required or n < 2 * min_seg:
        return {
            "Series": series_name,
            "Status": "Insufficient_Length",
            "Months": n_valid,
            "Min_Segment_Months": min_seg,
            "Trend_Breakpoint_Count": 0,
            "Trend_Breakpoints": "",
            "Trend_SupF": np.nan,
            "Trend_p_value": np.nan,
            "Break_Decision_Status": "Insufficient_Data",
            "Seasonal_Breakpoint_Count": 0,
            "Seasonal_Breakpoints": "",
            "Seasonal_SupF": np.nan,
            "Seasonal_p_value": np.nan,
            "Seasonal_Break_Decision_Status": "Insufficient_Data",
            "Seasonal_Amplitude": np.nan,
            "Residual_AR1": np.nan,
            "LjungBox_p_lag12": np.nan,
            "Effective_N_Months": np.nan,
            "Logit_MK_p_value": np.nan,
            "BIC_MA_Weight_Any_Break": 0.0,
            "BIC_MA_Expected_Breaks": 0.0,
            "BIC_MA_Max_CP_Weight_pm3m": 0.0,
            "bma_p_cp": np.zeros(n),
            "bma_p_cp_window": np.zeros(n),
            "trend": np.full(n, np.nan),
            "seasonal": np.full(n, np.nan),
            "remainder": np.full(n, np.nan),
            "trend_bps": [],
            "seas_bps": [],
            "trend_segments": [],
        }

    X_trend = _design_trend(t)
    X_seas = _design_harmonic(t, period=float(period), order=harmonic_order)

    _, b0 = _ols_sse(X_trend, y)
    T_hat = X_trend @ b0
    _, g0 = _ols_sse(X_seas, y - T_hat)
    S_hat = X_seas @ g0

    trend_bps: list[int] = []
    seas_bps: list[int] = []
    trend_segments: list[dict] = []
    f_t = p_t = f_s = p_s = np.nan

    bma_trend = {
        "map_bps": [], "p_model": np.array([1.0]), "expected_breaks": 0.0,
        "prob_any_break": 0.0, "p_cp": np.zeros(n), "p_cp_window": np.zeros(n), "n_eff": float(n_valid),
    }
    phi_trend = 0.0

    for _ in range(max_iter):
        prev_t, prev_s = list(trend_bps), list(seas_bps)

        y_deseas = y - S_hat
        f_t, p_t, bp1_t = _sup_f_test(X_trend, y_deseas, min_seg=min_seg)
        phi_trend = _estimate_split_ar1(X_trend, y_deseas, bp1_t)
        bma_trend = _beast_bma_breakpoints_dp(X_trend, y_deseas, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_trend)
        trend_bps = bma_trend["map_bps"] if p_t < alpha_sig else []

        bounds_t = [0] + trend_bps + [n]
        T_hat = np.empty(n, dtype=float)
        trend_segments = []
        for idx_seg in range(len(bounds_t) - 1):
            s0, s1 = bounds_t[idx_seg], bounds_t[idx_seg + 1]
            _, beta = _ols_sse(X_trend[s0:s1], y_deseas[s0:s1])
            T_hat[s0:s1] = X_trend[s0:s1] @ beta
            step_change = float(T_hat[s0] - T_hat[s0 - 1]) if s0 > 0 else np.nan
            cp_prob = float(bma_trend["p_cp_window"][s0]) if s0 > 0 else np.nan
            trend_segments.append({
                "Series": series_name,
                "Segment": idx_seg + 1,
                "Start_Date": dates.iloc[s0].strftime("%Y-%m"),
                "End_Date": dates.iloc[s1 - 1].strftime("%Y-%m"),
                "Months": int(s1 - s0),
                "Observed_Months": int(np.isfinite(y[s0:s1]).sum()),
                "Start_Level": float(T_hat[s0]),
                "End_Level": float(T_hat[s1 - 1]),
                "Step_Change_At_Start": step_change,
                "BIC_MA_Start_Break_Weight_pm3m": cp_prob,
                "Slope_Per_Year": float(beta[1] * period),
                "Slope_Per_Decade": float(beta[1] * period * 10.0),
            })

        y_detrend = y - T_hat
        f_s, p_s, bp1_s = _sup_f_test(X_seas, y_detrend, min_seg=min_seg)
        phi_seas = _estimate_split_ar1(X_seas, y_detrend, bp1_s)
        bma_seas = _beast_bma_breakpoints_dp(X_seas, y_detrend, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_seas)
        seas_bps = bma_seas["map_bps"] if p_s < alpha_sig else []

        bounds_s = [0] + seas_bps + [n]
        S_hat = np.empty(n, dtype=float)
        for idx_seg in range(len(bounds_s) - 1):
            s0, s1 = bounds_s[idx_seg], bounds_s[idx_seg + 1]
            _, gamma = _ols_sse(X_seas[s0:s1], y_detrend[s0:s1])
            S_hat[s0:s1] = X_seas[s0:s1] @ gamma

        if trend_bps == prev_t and seas_bps == prev_s:
            break

    remainder = y - T_hat - S_hat
    mk = mann_kendall_theil_sen(y, steps_per_decade=float(period * 10))
    rem_acf1, lb_p12 = _ljung_box_p(remainder, max_lag=12)

    logit_mk_p = np.nan
    if (not log_transform) and ("BFI" in series_name):
        valid_b = np.isfinite(raw_y)
        if int(valid_b.sum()) >= 12:
            p_clip = np.clip(raw_y[valid_b] / 100.0, 1e-4, 1.0 - 1e-4)
            logit_y = np.log(p_clip / (1.0 - p_clip))
            logit_mk_p = mann_kendall_theil_sen(logit_y, steps_per_decade=float(period * 10))["MK_p_value"]

    return {
        "Series": series_name,
        "Transform": "log" if log_transform else "linear",
        "Status": "Success",
        "Months": n_valid,
        "Calendar_Span_Months": int(n),
        "Min_Segment_Months": min_seg,
        "Trend_Breakpoint_Count": len(trend_bps),
        "Trend_Breakpoints": "; ".join(dates.iloc[i].strftime("%Y-%m") for i in trend_bps),
        "Trend_SupF": float(f_t),
        "Trend_p_value": float(p_t),
        "Break_Decision_Status": (
            "Significant_Break_Confirmed" if (p_t < alpha_sig and len(trend_bps) > 0)
            else ("SupF_Sig_BIC_Prefers_ZeroBreaks" if (p_t < alpha_sig and len(trend_bps) == 0)
                  else "No_Significant_Break (SupF_NS)")
        ),
        "Seasonal_Breakpoint_Count": len(seas_bps),
        "Seasonal_Breakpoints": "; ".join(dates.iloc[i].strftime("%Y-%m") for i in seas_bps),
        "Seasonal_SupF": float(f_s),
        "Seasonal_p_value": float(p_s),
        "Seasonal_Break_Decision_Status": (
            "Significant_Break_Confirmed" if (p_s < alpha_sig and len(seas_bps) > 0)
            else ("SupF_Sig_BIC_Prefers_ZeroBreaks" if (p_s < alpha_sig and len(seas_bps) == 0)
                  else "No_Significant_Break (SupF_NS)")
        ),
        "Seasonal_Amplitude": float(np.nanmax(S_hat) - np.nanmin(S_hat)),
        "Residual_AR1": float(rem_acf1) if np.isfinite(rem_acf1) else float(phi_trend),
        "LjungBox_p_lag12": float(lb_p12) if np.isfinite(lb_p12) else np.nan,
        "Effective_N_Months": float(bma_trend["n_eff"]),
        "Logit_MK_p_value": logit_mk_p,
        "BIC_MA_Weight_Any_Break": float(bma_trend["prob_any_break"]),
        "BIC_MA_Expected_Breaks": float(bma_trend["expected_breaks"]),
        "BIC_MA_Max_CP_Weight_pm3m": float(np.max(bma_trend["p_cp_window"])) if len(bma_trend["p_cp_window"]) else 0.0,
        "bma_p_cp": bma_trend["p_cp"],
        "bma_p_cp_window": bma_trend["p_cp_window"],
        "MK_Tau": mk["MK_Tau"],
        "MK_p_value": mk["MK_p_value"],
        "Sen_Slope_Per_Decade": mk["Sen_Slope_Per_Decade"],
        "MK_Trend_Direction": mk["Trend_Direction"],
        "trend": T_hat,
        "seasonal": S_hat,
        "remainder": remainder,
        "trend_bps": trend_bps,
        "seas_bps": seas_bps,
        "trend_segments": trend_segments,
    }


# ============================================================
# 5. PLOTTING FUNCTIONS
# ============================================================

def plot_water_year_drawdowns(
    wy_df: pd.DataFrame,
    drawdown_series: list[dict],
    wy_seg_details: dict[int, dict],
    yearly_alpha_df: pd.DataFrame,
    wy_start_month: int,
    river_name: str,
    figures_directory: Path,
) -> None:
    """3-section summary of Water-Year seasonal baseflow drawdowns, alpha comparison, and recent WY fits."""
    if wy_df.empty:
        return

    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.25], hspace=0.38, wspace=0.25)

    # Top-left: Seasonal Drawdown Duration & R2 across all Water Years
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.bar(wy_df["Water_Year"], wy_df["Drawdown_Days"], color="steelblue", alpha=0.80, label="Seasonal drawdown duration (days)")
    ax0.set_ylabel("Drawdown Duration (days)", color="steelblue")
    ax0.set_xlabel("Water Year")
    ax0.set_title(f"Water-Year Seasonal Drawdown Length (Start: {MONTH_NAMES[wy_start_month - 1]} 1)")
    ax0.grid(True, alpha=0.3)
    ax0_r = ax0.twinx()
    ax0_r.plot(wy_df["Water_Year"], wy_df["R2_WY_Drawdown"], "o-", color="crimson", lw=1.6, ms=4, label="Drawdown R²")
    ax0_r.set_ylabel("Exponential Fit R²", color="crimson")
    ax0_r.set_ylim(0, 1.15)
    h0a, l0a = ax0.get_legend_handles_labels()
    h0b, l0b = ax0_r.get_legend_handles_labels()
    _safe_legend(ax0, h0a + h0b, l0a + l0b, loc="lower left", fontsize=8.0, framealpha=0.92)

    # Top-right: Seasonal Water-Year alpha_WY vs WY ETS Groundwater alpha_GW vs WY Event Median alpha
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(wy_df["Water_Year"], wy_df["Alpha_WY_Drawdown"], "s-", color="darkgreen", lw=1.9, ms=4.2, label="Eckhardt WY drawdown α_WY")
    if "Alpha_WY_RawEnvelope" in wy_df.columns:
        ax1.plot(wy_df["Water_Year"], wy_df["Alpha_WY_RawEnvelope"], "^:", color="darkorange", lw=1.5, ms=4.2, label="Raw 15-d envelope α (non-circular)")
    if "WY_ETS_Alpha_GW" in wy_df.columns and wy_df["WY_ETS_Alpha_GW"].notna().any():
        ax1.plot(wy_df["Water_Year"], wy_df["WY_ETS_Alpha_GW"], "d-", color="crimson", lw=1.8, ms=4.2, label="WY ETS groundwater α_GW (P25)")
    if not yearly_alpha_df.empty:
        y_xcol = "Water_Year" if "Water_Year" in yearly_alpha_df.columns else "Year"
        ax1.plot(yearly_alpha_df[y_xcol], yearly_alpha_df["Median_Alpha"], "o--", color="navy", lw=1.4, ms=3.8, alpha=0.85, label="WY event median α (≥7d)")
    wy_lo_x, wy_hi_x = int(wy_df["Water_Year"].min()) - 1, int(wy_df["Water_Year"].max()) + 1
    ax0.set_xlim(wy_lo_x, wy_hi_x)
    ax1.set_xlim(wy_lo_x, wy_hi_x)
    ax1.set_xlabel("Water Year")
    ax1.set_ylabel("Recession Coefficient α (1/day)")
    ax1.set_title("Water-Year Recession Rates (Seasonal α_WY vs. ETS α_GW vs. Events)")
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, loc="best", fontsize=8.5)

    # Middle (full width): Full-Year Wittenberg Recession-Curve BFI%, Eckhardt BFI%, & Wet/Dry Season Ratio SR
    ax2 = fig.add_subplot(gs[1, :])
    if "WY_BFI_RecCurve_Linear_%" in wy_df.columns:
        ax2.fill_between(
            wy_df["Water_Year"],
            wy_df["WY_BFI_RecCurve_Linear_Low_%"],
            wy_df["WY_BFI_RecCurve_Linear_High_%"],
            color="steelblue",
            alpha=0.18,
            label="Linear RecCurve 90% k_GW CI",
        )
        ax2.plot(wy_df["Water_Year"], wy_df["WY_BFI_RecCurve_Linear_%"], "o-", color="navy", lw=2.1, label="WY Linear RecCurve BFI (%)")
    ax2.plot(wy_df["Water_Year"], wy_df["WY_BFI_%"], "s--", color="teal", lw=1.7, label="WY Eckhardt Filter BFI (%)")
    ax2.set_ylabel("Water-Year BFI (%)", color="navy")
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Water Year")
    ax2.set_title("Interannual Water-Year Baseflow Contribution (Recession Curve vs. Eckhardt) & Wet/Dry Ratio (SR)")
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(wy_df["Water_Year"], wy_df["Wet_Dry_Season_Ratio_SR"], "d--", color="darkorange", lw=1.6, ms=4.5, label="Wet/Dry Season Ratio (SR)")
    ax2_r.set_ylabel("Wet/Dry Season Ratio (SR)", color="darkorange")
    sr_fin = wy_df["Wet_Dry_Season_Ratio_SR"].dropna()
    if not sr_fin.empty:
        ax2_r.set_ylim(0.0, float(sr_fin.max()) * 1.36)
    ax2.set_ylim(0, 118)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    _safe_legend(ax2, lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, fontsize=8.0, framealpha=0.94)

    # Bottom: 2 representative Water Years (best R2 and most recent) with drawdown fit + within-year breakpoints
    if drawdown_series:
        best_item = max(drawdown_series, key=lambda d: d["R2_WY"] if np.isfinite(d["R2_WY"]) else -1.0)
        recent_item = drawdown_series[-1]
        picks = [best_item, recent_item] if best_item["Water_Year"] != recent_item["Water_Year"] else [recent_item]
        for idx, item in enumerate(picks[:2]):
            ax_b = fig.add_subplot(gs[2, idx])
            wy = item["Water_Year"]
            ax_b.plot(item["Dates_Full"], item["Q_Base_Full"], color="0.68", lw=1.2, label="Eckhardt baseflow")
            ax_b.plot(item["Dates_DD"], item["Q_Base_DD"], color="navy", lw=2.0, label="Seasonal drawdown limb")
            ax_b.plot(item["Dates_DD"], item["Q_Fit_DD"], color="crimson", ls="--", lw=1.8, label=f"Exp fit (α={item['Alpha_WY']:.4f}/d, R²={item['R2_WY']:.2f})")
            seg_info = wy_seg_details.get(wy, {})
            for b_i, bp_d in enumerate(seg_info.get("bp_dates", [])):
                ax_b.axvline(bp_d, color="darkorange", ls=":", lw=1.4, label="Within-WY breakpoint" if b_i == 0 else None)
            if PLOTTING_CONFIG.include_log_plots:
                ax_b.set_yscale("log")
                ax_b.set_ylabel(f"Baseflow ({DISCHARGE_UNIT}, log scale)")
            else:
                qb_obs_max = float(np.nanmax(item["Q_Base_Full"])) if len(item["Q_Base_Full"]) else 1.0
                if np.isfinite(qb_obs_max) and qb_obs_max > 0:
                    ax_b.set_ylim(0.0, qb_obs_max * 1.25)
                ax_b.set_ylabel(f"Baseflow ({DISCHARGE_UNIT})")
            ax_b.set_title(f"Water Year {wy} Baseflow Drawdown & Regime Breakpoints")
            ax_b.grid(True, which="both", alpha=0.3)
            _safe_legend(ax_b, loc="best", fontsize=7.8)

    fig.suptitle(f"{river_name} – Yearly (Water-Year) Baseflow Cycle & Seasonal Drawdown Analysis", fontsize=13.5, fontweight="bold")
    fig.savefig(Path(figures_directory) / "Water_Year_Baseflow_Drawdowns.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_within_year_breakpoints_timeline(
    wy_bp_df: pd.DataFrame,
    wy_start_month: int,
    river_name: str,
    figures_directory: Path,
) -> None:
    """Visual timeline of within-year hydrological phases (Recharge / Recession / Stable) per Water Year."""
    if wy_bp_df.empty:
        return

    wys = sorted(wy_bp_df["Water_Year"].unique())
    regime_colors = {"Recharge": "#2e8b57", "Recession": "#c0392b", "Stable": "#7f8c8d"}

    fig, ax = plt.subplots(figsize=(13, max(5.0, 0.24 * len(wys) + 1.5)))
    labeled = set()

    for wy, grp in wy_bp_df.sort_values(["Water_Year", "Start_WY_Day"]).groupby("Water_Year", sort=True):
        grp = grp.reset_index(drop=True)
        for j_seg, row in grp.iterrows():
            start_d = 1.0 if j_seg == 0 else float(row["Start_WY_Day"])
            end_d = 366.0 if j_seg == len(grp) - 1 else float(grp.loc[j_seg + 1, "Start_WY_Day"])
            dur = max(1.0, end_d - start_d)
            reg = str(row["Regime"])
            col = regime_colors.get(reg, "gray")
            lbl = reg if reg not in labeled else None
            labeled.add(reg)
            ax.barh(int(wy), dur, left=start_d, height=0.72, color=col, alpha=0.85, edgecolor="white", linewidth=0.6, label=lbl)

    # Month ticks aligned to Water Year start month
    month_ticks = [1]
    month_labels = [MONTH_NAMES[wy_start_month - 1]]
    days_per_m = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    cum = 1
    for k in range(1, 12):
        m_prev = (wy_start_month - 1 + k - 1) % 12
        cum += days_per_m[m_prev]
        month_ticks.append(cum)
        month_labels.append(MONTH_NAMES[(wy_start_month - 1 + k) % 12])

    ax.set_xticks(month_ticks)
    ax.set_xticklabels(month_labels)
    ax.set_xlim(1, 366)
    ax.set_xlabel(f"Month within Water Year (Starts {MONTH_NAMES[wy_start_month - 1]} 1)")
    ax.set_ylabel("Water Year")
    method_lbl = "Continuous-Hinge Piecewise" if CYCLE_BFAST_CONFIG.within_year_use_continuous_hinge else "Bai–Perron Piecewise"
    ax.set_title(rf"{river_name} – Within-Year Segmented Baseflow Regimes ({method_lbl} $\ln Q_b$)")
    ax.grid(True, axis="x", alpha=0.3)
    _safe_legend(ax, loc="upper right", ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Water_Year_Segmented_Breakpoints.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_yearly_baseflow_comparison(
    valid_daily: pd.DataFrame,
    wy_df: pd.DataFrame,
    wy_start_month: int,
    river_name: str,
    figures_directory: Path,
) -> None:
    """Compare every Water Year's 365-day baseflow cycle shape and interannual regime evolution."""
    if valid_daily.empty:
        return

    df = valid_daily.copy()
    df["Water_Year"] = assign_water_year(df["Date"], wy_start_month)
    df["WY_Day"] = _water_year_day(df["Date"], wy_start_month)
    wys = sorted(df["Water_Year"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    ax0 = axes[0]
    cmap = cm.viridis
    norm = plt.Normalize(vmin=min(wys), vmax=max(wys))
    for wy in wys:
        sub = df[df["Water_Year"] == wy].sort_values("WY_Day")
        if len(sub) < 250:
            continue
        sm = sub["Q_Base_Eckhardt"].rolling(window=15, center=True, min_periods=1).mean()
        ax0.plot(sub["WY_Day"], sm, color=cmap(norm(wy)), alpha=0.45, lw=1.0)

    doy_stats = df.groupby("WY_Day")["Q_Base_Eckhardt"].agg(
        med="median",
        p25=lambda s: np.percentile(s, 25),
        p75=lambda s: np.percentile(s, 75),
    )
    ax0.fill_between(doy_stats.index, doy_stats["p25"], doy_stats["p75"], color="black", alpha=0.12, label="Interannual IQR (25–75%)")
    ax0.plot(doy_stats.index, doy_stats["med"], color="black", lw=2.3, label="Long-term median WY cycle")

    sm_cb = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_cb.set_array([])
    fig.colorbar(sm_cb, ax=ax0, pad=0.02).set_label("Water Year")

    month_ticks = [1]
    month_labels = [MONTH_NAMES[wy_start_month - 1]]
    days_per_m = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    cum = 1
    for k in range(1, 12):
        cum += days_per_m[(wy_start_month - 1 + k - 1) % 12]
        month_ticks.append(cum)
        month_labels.append(MONTH_NAMES[(wy_start_month - 1 + k) % 12])

    ax0.set_xticks(month_ticks)
    ax0.set_xticklabels(month_labels)
    ax0.set_xlim(1, 366)
    ax0.set_xlabel(f"Water-Year Month (Starts {MONTH_NAMES[wy_start_month - 1]} 1)")
    ax0.set_ylabel(f"Baseflow Discharge ({DISCHARGE_UNIT}, 15-d smoothed)")
    ax0.set_title("Water-Year Baseflow Cycles Overlay (Color = Water Year)")
    ax0.grid(True, alpha=0.3)
    _safe_legend(ax0, loc="upper right", fontsize=8.5)

    ax1 = axes[1]
    if not wy_df.empty:
        ax1.fill_between(wy_df["Water_Year"], wy_df["WY_Q10_Baseflow"], wy_df["WY_Q90_Baseflow"], color="steelblue", alpha=0.16, label="WY Q10–Q90 baseflow band")
        ax1.plot(wy_df["Water_Year"], wy_df["WY_Mean_Baseflow"], "o-", color="navy", lw=2.0, label="WY mean baseflow")
        ax1.plot(wy_df["Water_Year"], wy_df["Wet_Season_Baseflow_P50"], "s--", color="teal", lw=1.4, label="Wet-season median")
        ax1.plot(wy_df["Water_Year"], wy_df["Dry_Season_Baseflow_P50"], "^:", color="darkorange", lw=1.6, label="Dry-season median")
    if not wy_df.empty and "WY_Q90_Baseflow" in wy_df.columns and wy_df["WY_Q90_Baseflow"].notna().any():
        ax1.set_ylim(0.0, float(wy_df["WY_Q90_Baseflow"].max()) * 1.18)
    ax1.set_xlabel("Water Year")
    ax1.set_ylabel(f"Baseflow Discharge ({DISCHARGE_UNIT})")
    ax1.set_title("Interannual Evolution of Water-Year Baseflow Regime")
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, loc="upper right", fontsize=8.4, framealpha=0.94)

    fig.suptitle(f"{river_name} – Yearly Baseflow Cycles & Interannual Regime Evolution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Yearly_Baseflow_Cycles_Comparison.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_baseflow_cycles_overview(sep_df, qb_smooth, cycles_df, river_name, figures_directory):
    """Plot continuous macro baseflow cycles (<1 yr, ~1 yr, >1 yr) across the full record."""
    if sep_df.empty:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.1), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    d_min_c, d_max_c = pd.to_datetime(sep_df["Date"]).min(), pd.to_datetime(sep_df["Date"]).max()
    ax0 = axes[0]
    ax0.plot(sep_df["Date"], sep_df["Q_Base_Eckhardt"], color="0.72", lw=0.8, label="Daily Eckhardt baseflow")
    ax0.plot(sep_df["Date"], qb_smooth, color="navy", lw=1.4, label=f"{CYCLE_BFAST_CONFIG.cycle_smoothing_days}-day smoothed baseflow")

    if not cycles_df.empty:
        colors = ("#dbe9f6", "#e8f4ea")
        for idx, row in cycles_df.iterrows():
            ax0.axvspan(row["Start_Peak_Date"], row["End_Peak_Date"], color=colors[idx % 2], alpha=0.45, zorder=0)
        ax0.scatter(cycles_df["Start_Peak_Date"], cycles_df["Q_Base_Peak"], color="crimson", marker="^", s=32, zorder=4, label="Cycle baseflow peak")
        ax0.scatter(cycles_df["Trough_Date"], cycles_df["Q_Base_Trough"], color="darkgreen", marker="v", s=32, zorder=4, label="Cycle baseflow trough")

    ax0.set_ylabel(f"Baseflow Discharge ({DISCHARGE_UNIT})")
    ax0.set_title(f"{river_name} – Continuous Macro Baseflow Cycles ({len(cycles_df)} cycles)")
    ax0.grid(True, alpha=0.3)
    _safe_legend(ax0, loc="upper right", fontsize=8.5, ncol=2)

    ax1 = axes[1]
    if not cycles_df.empty:
        x_dates = pd.to_datetime(cycles_df["Start_Peak_Date"])
        ax1.bar(x_dates, cycles_df["Drawdown_Days"], width=55, color="steelblue", alpha=0.85, label="Drawdown limb (peak → trough)")
        ax1.bar(x_dates, cycles_df["Recharge_Days"], bottom=cycles_df["Drawdown_Days"], width=55, color="lightcoral", alpha=0.70, label="Recharge limb (trough → next peak)")
        ax1.axhline(365, color="black", ls="--", lw=1.2, alpha=0.7, label="1-year reference (365 d)")
    ax1.set_xlabel("Cycle Start Date")
    ax1.set_ylabel("Cycle Duration (days)")
    ax0.set_xlim(d_min_c, d_max_c)
    ax1.set_xlim(d_min_c, d_max_c)
    ax1.set_title("Cycle Duration & Drawdown vs. Recharge Length Across Years", pad=28)
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5, ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Baseflow_Cycles_Overview.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_bfast_decomposition(dates, observed, bfast_res, river_name, ylabel, filename, figures_directory):
    """5-panel BFAST plot: Observed, Seasonal (S_t), Trend (T_t + calibrated span), BIC-MA CP Wt, Remainder."""
    if bfast_res.get("Status") != "Success":
        return

    fig, axes = plt.subplots(5, 1, figsize=(13, 11.2), sharex=True, gridspec_kw={"height_ratios": [1.28, 0.9, 1.0, 0.85, 0.8]})

    d_ser = pd.to_datetime(dates)
    d_lo, d_hi = d_ser.min(), d_ser.max()
    is_log = bfast_res.get("Transform") == "log"
    s_lbl = str(bfast_res.get("Series", ""))
    is_bfi = (not is_log) and ("BFI" in s_lbl)

    fit_curve = np.exp(bfast_res["trend"] + bfast_res["seasonal"]) if is_log else (bfast_res["trend"] + bfast_res["seasonal"])
    axes[0].plot(dates, observed, color="black", lw=1.0, label="Monthly observed")
    axes[0].plot(dates, fit_curve, color="steelblue", lw=1.1, alpha=0.75, label="BFAST fit (back-transformed)" if is_log else "BFAST fit (T + S)")
    if is_bfi:
        obs_fin = observed[np.isfinite(observed)]
        y_top_b = max(108.0, float(np.max(obs_fin)) * 1.12) if len(obs_fin) else 108.0
        axes[0].set_ylim(max(0.0, float(np.min(obs_fin)) - 5.0) if len(obs_fin) else 0.0, y_top_b)
    axes[0].set_ylabel(ylabel)
    tf_tag = "log-space, AR-sieve Sup-F" if is_log else "linear, AR-sieve Sup-F"
    axes[0].set_title(
        f"{river_name} – BFAST: {s_lbl} [{tf_tag}] "
        f"(min_seg={bfast_res['Min_Segment_Months']}m, breaks={bfast_res['Trend_Breakpoint_Count']}, "
        f"Sup-F={bfast_res['Trend_SupF']:.2f}, p={bfast_res['Trend_p_value']:.4f})",
        fontsize=11.0, fontweight="bold",
    )
    _safe_legend(axes[0], loc="upper right", fontsize=8.4, framealpha=0.94)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dates, bfast_res["seasonal"], color="teal", lw=1.1)
    for bp in bfast_res["seas_bps"]:
        axes[1].axvline(dates.iloc[bp], color="darkorange", ls="--", lw=1.4)
    axes[1].set_ylabel(r"Seasonal ($S_t$)")
    axes[1].grid(True, alpha=0.3)

    trend_arr = np.asarray(bfast_res["trend"], dtype=float)
    trend_bps = bfast_res.get("trend_bps", [])
    mk_p = bfast_res.get("MK_p_value", np.nan)
    mk_sig = np.isfinite(mk_p) and mk_p < 0.05
    is_sig_trend = bool(len(trend_bps) > 0 or mk_sig)
    tr_col = "crimson" if is_sig_trend else "#34495e"
    tr_ls = "-" if is_sig_trend else "--"
    tr_lw = 2.3 if is_sig_trend else 2.1

    bounds = [0] + trend_bps + [len(dates)]
    for seg_i in range(len(bounds) - 1):
        s0, s1 = bounds[seg_i], bounds[seg_i + 1]
        axes[2].plot(dates.iloc[s0:s1], trend_arr[s0:s1], color=tr_col, ls=tr_ls, lw=tr_lw)

    tr_fin = trend_arr[np.isfinite(trend_arr)]
    if len(tr_fin):
        t_lo, t_hi = float(np.min(tr_fin)), float(np.max(tr_fin))
        t_mid = 0.5 * (t_lo + t_hi)
        min_span = 0.40 if is_log else (10.0 if is_bfi else max(0.15 * abs(t_mid), 1e-3))
        half_span = max(0.55 * (t_hi - t_lo), 0.5 * min_span)
        axes[2].set_ylim(t_mid - half_span, t_mid + half_span)

    y2_lo, y2_hi = axes[2].get_ylim()
    y2_span = y2_hi - y2_lo
    for bp in trend_bps:
        axes[2].axvline(dates.iloc[bp], color="black", ls="--", lw=1.5)
        is_early_bp = bp < int(0.35 * len(dates))
        y_tag = (y2_lo + 0.06 * y2_span) if is_early_bp else (y2_hi - 0.05 * y2_span)
        va_tag = "bottom" if is_early_bp else "top"
        axes[2].text(
            dates.iloc[bp], y_tag,
            f" {dates.iloc[bp].strftime('%Y-%m')}",
            va=va_tag, ha="left", fontsize=8.4, fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "0.6", "pad": 1.2},
        )

    sen_dec = bfast_res.get("Sen_Slope_Per_Decade", np.nan)
    if is_log and np.isfinite(sen_dec):
        mag_str = f"Sen: {(np.exp(sen_dec) - 1.0) * 100.0:+.1f}%/dec"
    elif np.isfinite(sen_dec):
        mag_str = f"Sen: {sen_dec:+.2f} pp/dec" if is_bfi else f"Sen: {sen_dec:+.3f}/dec"
    else:
        mag_str = ""
    mk_tag = f"MK p={mk_p:.4f}" if np.isfinite(mk_p) else "MK N/A"
    sig_lbl = "Significant" if is_sig_trend else "Stationary (NS)"
    axes[2].text(
        0.012, 0.92, f"{sig_lbl} | {mag_str} ({mk_tag})" if mag_str else f"{sig_lbl} ({mk_tag})",
        transform=axes[2].transAxes, ha="left", va="top", fontsize=8.2,
        color="crimson" if is_sig_trend else "0.35", fontweight="bold" if is_sig_trend else "normal",
        bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "0.75", "pad": 2.0},
    )

    if is_log:
        y_trend_lbl = r"Log Trend ($\ln \alpha$)" if "Alpha" in s_lbl else r"Log Trend ($\ln Q$)"
    else:
        y_trend_lbl = r"Trend ($T_t$, %)" if is_bfi else r"Trend ($T_t$)"
    axes[2].set_ylabel(y_trend_lbl)
    axes[2].grid(True, alpha=0.3)

    p_win = bfast_res.get("bma_p_cp_window", np.zeros(len(dates)))
    axes[3].fill_between(dates, 0.0, p_win, color="darkorange", alpha=0.28, label=f"BIC-MA wt (±3m) | W(any break)={bfast_res.get('BIC_MA_Weight_Any_Break', 0):.2f}, E[m]={bfast_res.get('BIC_MA_Expected_Breaks', 0):.2f}")
    axes[3].plot(dates, p_win, color="darkorange", lw=1.4)
    for bp in trend_bps:
        axes[3].axvline(dates.iloc[bp], color="black", ls="--", lw=1.2)
    axes[3].set_ylim(0.0, 1.05)
    axes[3].set_ylabel("BIC-MA CP Wt.")
    axes[3].grid(True, alpha=0.3)
    _safe_legend(axes[3], loc="upper right", fontsize=8.3)

    axes[4].axhline(0.0, color="gray", lw=0.8)
    axes[4].vlines(dates, 0.0, bfast_res["remainder"], color="slategray", lw=0.9, alpha=0.8)
    axes[4].set_ylabel(r"Remainder ($e_t$)")
    axes[4].set_xlabel("Date")
    axes[4].set_xlim(d_lo, d_hi)
    axes[4].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(Path(figures_directory) / filename, dpi=FIGURE_DPI)
    plt.close(fig)

def plot_water_year_recession_composites(
    sep_df: pd.DataFrame,
    tables_directory: Path,
    figures_directory: Path,
    wy_start_month: int,
    wy_df: pd.DataFrame,
    drawdown_series: list[dict],
    river_name: str,
    export_pdf: bool = PLOTTING_CONFIG.export_vector_pdf,
) -> tuple[int, int]:
    """
    Generate TWO complementary publication-grade linear figures per Water Year:
    - Figure A (`Figures/Water_Year_Overview/WY_YYYY_Overview.png` [+ optional `.pdf`]):
        Panel A: Full Water-Year hydrograph, Linear Recession-Curve & Eckhardt baseflow,
                 seasonal drawdown (with start–end dates) + non-circular raw 15-d envelope fit.
        Panel B: Zoomed Low-Flow Seasonal Overview (linear scale capped near 1.35 * Q75).
        Panel C: Seasonal Drawdown Exponential Fit Residuals.
    - Figure B (`Figures/Water_Year_Recessions/WY_YYYY_Recessions.png` [+ optional `.pdf`]):
        Standardized grid of all screened recessions with 2D (Flow_State / Recession_Dynamics)
        classification, 3-tier fit quality styling, α ± 95% HAC CI, t½, n, R², RMSE, and
        step-discontinuity warnings.
    """
    import math
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D

    tables_directory = Path(tables_directory)
    overview_dir = Path(figures_directory) / "Water_Year_Overview"
    recessions_dir = Path(figures_directory) / "Water_Year_Recessions"
    overview_dir.mkdir(parents=True, exist_ok=True)
    recessions_dir.mkdir(parents=True, exist_ok=True)

    alpha_file = tables_directory / "alpha_estimates.csv"
    intervals_file = tables_directory / "recession_intervals.csv"
    contrib_file = tables_directory / "baseflow_contributions.csv"

    if not alpha_file.exists() or not intervals_file.exists():
        return 0, 0

    alpha_df = pd.read_csv(alpha_file)
    intervals_df = pd.read_csv(intervals_file)
    contrib_df = pd.read_csv(contrib_file) if contrib_file.exists() else pd.DataFrame()

    if alpha_df.empty or "Status" not in alpha_df.columns:
        return 0, 0

    working = sep_df.reset_index(drop=True).copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")
    working["Water_Year"] = assign_water_year(working["Date"], wy_start_month)

    q_pos_all = working["Streamflow"].dropna()
    q_pos_all = q_pos_all[q_pos_all > 0]
    q50_river = float(q_pos_all.quantile(0.50)) if not q_pos_all.empty else np.nan
    q75_river = float(q_pos_all.quantile(0.75)) if not q_pos_all.empty else np.nan

    alpha_df["Baseflow_Start_Date"] = pd.to_datetime(alpha_df["Baseflow_Start_Date"], errors="coerce")
    alpha_df["Water_Year"] = assign_water_year(alpha_df["Baseflow_Start_Date"], wy_start_month)
    alpha_df.to_csv(alpha_file, index=False, encoding="utf-8-sig")

    if not contrib_df.empty and "Baseflow_Start_Date" in contrib_df.columns:
        contrib_df["Baseflow_Start_Date"] = pd.to_datetime(contrib_df["Baseflow_Start_Date"], errors="coerce")
        contrib_df["Water_Year"] = assign_water_year(contrib_df["Baseflow_Start_Date"], wy_start_month)
        contrib_df.to_csv(contrib_file, index=False, encoding="utf-8-sig")

    valid_alpha = alpha_df[alpha_df["Status"].eq("Success") & alpha_df["Alpha"].notna()].copy()
    valid_alpha = valid_alpha.sort_values("Baseflow_Start_Index").reset_index(drop=True)

    interval_lookup = intervals_df.set_index("Interval_ID") if (not intervals_df.empty and "Interval_ID" in intervals_df.columns) else pd.DataFrame()
    contrib_lookup = contrib_df.set_index("Interval_ID") if (not contrib_df.empty and "Interval_ID" in contrib_df.columns) else pd.DataFrame()
    dd_lookup = {d["Water_Year"]: d for d in drawdown_series}
    wy_meta_lookup = wy_df.set_index("Water_Year") if not wy_df.empty else pd.DataFrame()

    all_wys = sorted(working["Water_Year"].dropna().unique().astype(int).tolist())
    wy_dpi = PLOTTING_CONFIG.wy_composite_dpi
    pdf_dpi = 300

    dyn_styles = {
        "Slow": ("#0b6623", "#d4edda", "Slow recession (t½ ≥ 20 d)"),
        "Intermediate": ("#a61c3c", "#f6d5dd", "Intermediate recession (10 ≤ t½ < 20 d)"),
        "Fast": ("#1f4e79", "#d6e4f0", "Fast recession (t½ < 10 d)"),
    }

    overview_created = 0
    recession_sheets_created = 0
    total_curves_plotted = 0

    for wy in all_wys:
        wy_data = working[working["Water_Year"] == wy].dropna(subset=["Date", "Streamflow"]).copy()
        if len(wy_data) < 30:
            continue

        wy_events = valid_alpha[valid_alpha["Water_Year"] == wy].sort_values("Baseflow_Start_Index")
        n_ev = len(wy_events)
        d0_str = wy_data["Date"].iloc[0].strftime("%d %b %Y")
        d1_str = wy_data["Date"].iloc[-1].strftime("%d %b %Y")
        y_max_wy = float(wy_data["Streamflow"].max())
        dd_item = dd_lookup.get(wy)

        event_items = []
        for ev_num, (_, erow) in enumerate(wy_events.iterrows(), start=1):
            iid = erow["Interval_ID"]
            bf_s = int(float(erow["Baseflow_Start_Index"]))
            bf_e = int(float(erow["Baseflow_End_Index"]))
            if iid in interval_lookup.index:
                irow = interval_lookup.loc[iid]
                if isinstance(irow, pd.DataFrame):
                    irow = irow.iloc[0]
                rec_s = int(float(irow["Start_Index"]))
            else:
                rec_s = max(0, bf_s - 2)

            bf_seg = working.iloc[bf_s:bf_e + 1]
            rec_seg = working.iloc[rec_s:bf_e + 1]
            obs_cnt = len(bf_seg)

            alpha_val = float(erow["Alpha"])
            half_life = float(np.log(2.0) / alpha_val) if alpha_val > 0 else np.nan
            log_q0 = float(erow["Log_Q0"])
            fit_r2 = float(erow["Fit_R2"]) if pd.notna(erow["Fit_R2"]) else np.nan
            rmse_val = float(erow["RMSE"]) if ("RMSE" in erow and pd.notna(erow["RMSE"])) else np.nan
            ci_lo = float(erow["Alpha_CI_95_Low"]) if ("Alpha_CI_95_Low" in erow and pd.notna(erow["Alpha_CI_95_Low"])) else np.nan
            ci_hi = float(erow["Alpha_CI_95_High"]) if ("Alpha_CI_95_High" in erow and pd.notna(erow["Alpha_CI_95_High"])) else np.nan
            ci_half = 0.5 * (ci_hi - ci_lo) if (np.isfinite(ci_lo) and np.isfinite(ci_hi)) else np.nan
            t_late = np.arange(obs_cnt, dtype=float)
            q_fit = np.exp(log_q0 - alpha_val * t_late)

            q_start_pct = float(erow["Q_Start_Percentile"]) if ("Q_Start_Percentile" in erow and pd.notna(erow["Q_Start_Percentile"])) else np.nan
            quality = str(erow["Quality"]) if ("Quality" in erow and pd.notna(erow["Quality"])) else "Low"
            disc_flag = bool(erow["Regime_Discontinuity_Flag"]) if ("Regime_Discontinuity_Flag" in erow and pd.notna(erow["Regime_Discontinuity_Flag"])) else False
            max_1d_drop = float(erow["Max_1Day_Drop_Fraction"]) if ("Max_1Day_Drop_Fraction" in erow and pd.notna(erow["Max_1Day_Drop_Fraction"])) else np.nan

            flow_state = str(erow["Flow_State"]) if ("Flow_State" in erow and pd.notna(erow["Flow_State"])) else "Moderate"
            rec_dyn = str(erow["Recession_Dynamics"]) if ("Recession_Dynamics" in erow and pd.notna(erow["Recession_Dynamics"])) else "Intermediate"
            rec_class = str(erow["Recession_Class"]) if ("Recession_Class" in erow and pd.notna(erow["Recession_Class"])) else f"{flow_state}-Q / {rec_dyn}"

            if not contrib_lookup.empty and iid in contrib_lookup.index:
                crow = contrib_lookup.loc[iid]
                if isinstance(crow, pd.DataFrame):
                    crow = crow.iloc[0]
                if "Flow_State" in crow and pd.notna(crow["Flow_State"]):
                    flow_state = str(crow["Flow_State"])
                if "Recession_Dynamics" in crow and pd.notna(crow["Recession_Dynamics"]):
                    rec_dyn = str(crow["Recession_Dynamics"])
                if "Recession_Class" in crow and pd.notna(crow["Recession_Class"]):
                    rec_class = str(crow["Recession_Class"])
                if "Q_Start_Percentile" in crow and pd.notna(crow["Q_Start_Percentile"]):
                    q_start_pct = float(crow["Q_Start_Percentile"])

            color_ev, span_color, leg_label = dyn_styles.get(rec_dyn, ("#1f4e79", "#d6e4f0", rec_dyn))

            event_items.append({
                "ev_num": ev_num, "iid": iid, "rec_seg": rec_seg, "bf_seg": bf_seg, "q_fit": q_fit,
                "alpha": alpha_val, "ci_half": ci_half, "half_life": half_life, "r2": fit_r2, "rmse": rmse_val,
                "q_start_pct": q_start_pct, "flow_state": flow_state, "rec_dyn": rec_dyn, "rec_class": rec_class,
                "quality": quality, "disc_flag": disc_flag, "max_1d_drop": max_1d_drop,
                "color_ev": color_ev, "span_color": span_color, "leg_label": leg_label, "obs_cnt": obs_cnt,
            })

        # FIGURE A: ANNUAL HYDROLOGICAL BEHAVIOUR (3-PANEL OVERVIEW)
        has_dd_resid = dd_item is not None and len(dd_item["Dates_DD"]) >= 5
        if has_dd_resid:
            fig_a = plt.figure(figsize=(13.5, 9.2))
            gs_a = fig_a.add_gridspec(3, 1, height_ratios=[2.3, 1.75, 1.15], hspace=0.38)
            ax_full = fig_a.add_subplot(gs_a[0])
            ax_low = fig_a.add_subplot(gs_a[1], sharex=ax_full)
            ax_res = fig_a.add_subplot(gs_a[2])
        else:
            fig_a = plt.figure(figsize=(13.5, 7.2))
            gs_a = fig_a.add_gridspec(2, 1, height_ratios=[2.3, 1.75], hspace=0.32)
            ax_full = fig_a.add_subplot(gs_a[0])
            ax_low = fig_a.add_subplot(gs_a[1], sharex=ax_full)
            ax_res = None

        labeled_dyn = set()
        for panel_idx, ax_p in enumerate((ax_full, ax_low)):
            ax_p.plot(wy_data["Date"], wy_data["Streamflow"], color="0.22", lw=0.95, label="Daily Streamflow" if panel_idx == 0 else None, zorder=3)
            if "Q_Base_RecCurve_Linear" in wy_data.columns:
                ax_p.fill_between(
                    wy_data["Date"], 0.0, wy_data["Q_Base_RecCurve_Linear"],
                    color="steelblue", alpha=0.16, zorder=1,
                    label="Linear Recession-Curve Baseflow (Collischonn & Fan, 2013)" if panel_idx == 0 else None,
                )
                ax_p.plot(wy_data["Date"], wy_data["Q_Base_RecCurve_Linear"], color="#1b365d", lw=1.25, alpha=0.90, zorder=3)
            if "Q_Base_Eckhardt" in wy_data.columns:
                ax_p.plot(
                    wy_data["Date"], wy_data["Q_Base_Eckhardt"], color="teal", ls="--", lw=1.25, alpha=0.90, zorder=3,
                    label="Eckhardt (2005) Baseflow" if panel_idx == 0 else None,
                )

            if dd_item is not None:
                pk_s = dd_item["Peak_Date"].strftime("%d %b")
                tr_s = dd_item["Trough_Date"].strftime("%d %b")
                dd_d_len = len(dd_item["Dates_DD"])
                ax_p.axvspan(dd_item["Peak_Date"], dd_item["Trough_Date"], color="#fff3cd", alpha=0.32, zorder=0)
                ax_p.plot(
                    dd_item["Dates_DD"], dd_item["Q_Fit_DD"],
                    color="darkorange", ls="-.", lw=2.0, zorder=4,
                    label=(
                        f"Eckhardt Seasonal Drawdown ({pk_s}–{tr_s}, {dd_d_len} d: "
                        f"α = {dd_item['Alpha_WY']:.4f}/d, R² = {dd_item['R2_WY']:.2f})"
                    ) if panel_idx == 0 else None,
                )
                if dd_item.get("Dates_RawEnv") is not None and dd_item.get("Q_Fit_RawEnv") is not None:
                    ax_p.plot(
                        dd_item["Dates_RawEnv"], dd_item["Q_Fit_RawEnv"],
                        color="#7d3c98", ls=":", lw=1.8, marker="o", ms=3.2, zorder=4,
                        label=(
                            f"Raw 15-d Lower-Envelope Fit (non-circular: "
                            f"α = {dd_item['Alpha_RawEnv']:.4f}/d, R² = {dd_item['R2_RawEnv']:.2f})"
                        ) if panel_idx == 0 else None,
                    )

            for item in event_items:
                bf_seg = item["bf_seg"]
                col_ev = item["color_ev"]
                lbl = None
                if panel_idx == 0 and item["rec_dyn"] not in labeled_dyn:
                    lbl = item["leg_label"]
                    labeled_dyn.add(item["rec_dyn"])
                ax_p.axvspan(bf_seg["Date"].iloc[0], bf_seg["Date"].iloc[-1], color=item["span_color"], alpha=0.52, zorder=1)
                ls_ev = "-" if item["quality"] == "Good" else "--"
                ax_p.plot(bf_seg["Date"], bf_seg["Streamflow"], color=col_ev, ls=ls_ev, lw=2.2, label=lbl, zorder=5)

                mid_pos = bf_seg["Date"].iloc[item["obs_cnt"] // 2]
                top_y = float(bf_seg["Streamflow"].max())
                if panel_idx == 0:
                    y_top_clamped = min(top_y, y_max_wy * 0.90)
                    ax_p.annotate(
                        f"#{item['ev_num']}",
                        xy=(mid_pos, y_top_clamped), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col_ev,
                        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": col_ev, "alpha": 0.88, "lw": 0.7},
                        zorder=6,
                    )

        if wy in wy_meta_lookup.index:
            wrow = wy_meta_lookup.loc[wy]
            b_rec = wrow.get("WY_BFI_RecCurve_Linear_%", np.nan)
            b_eck = wrow.get("WY_BFI_%", np.nan)
            bfi_subtitle = f"Linear Recession-Curve BFI = {b_rec:.1f}%  |  Eckhardt BFI = {b_eck:.1f}%  |  Screened Events = {n_ev}"
        else:
            qs_p = float(wy_data["Streamflow"].sum())
            bfi_p = 100.0 * float(wy_data["Q_Base_RecCurve_Linear"].sum()) / qs_p if (qs_p > 0 and "Q_Base_RecCurve_Linear" in wy_data.columns) else np.nan
            bfi_subtitle = f"Partial Boundary Water Year  |  Linear Recession-Curve BFI = {bfi_p:.1f}%  |  Screened Events = {n_ev}"

        fig_a.suptitle(
            f"{river_name} – Water Year {wy} Annual Hydrological Behaviour ({d0_str} – {d1_str})\n{bfi_subtitle}",
            fontsize=11.3, fontweight="bold", y=0.985,
        )
        ax_full.set_ylabel("Discharge (m³/s)")
        ax_full.set_ylim(0, y_max_wy * 1.15)
        ax_full.set_title("A. Full Water-Year Hydrograph & Estimated Baseflow Contributions", fontsize=9.8, loc="left", fontweight="bold")
        ax_full.grid(True, alpha=0.3)
        _safe_legend(ax_full, loc="upper right", fontsize=7.5, ncol=2, framealpha=0.92)

        low_cap = float(min(y_max_wy * 1.05, max(1.35 * q75_river if np.isfinite(q75_river) else y_max_wy * 0.4, 2.2 * q50_river if np.isfinite(q50_river) else y_max_wy * 0.4)))
        if not np.isfinite(low_cap) or low_cap <= 0:
            low_cap = y_max_wy * 0.45
        ax_low.set_ylabel("Discharge (m³/s)")
        ax_low.set_ylim(0, low_cap)
        if np.isfinite(q50_river):
            ax_low.axhline(q50_river, color="0.48", ls=":", lw=1.0, alpha=0.80, zorder=2)
            ax_low.text(
                0.992, q50_river,
                f"Median Q₅₀ = {q50_river:.1f} m³/s",
                transform=ax_low.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.5, color="0.28",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.90, "lw": 0.6},
                zorder=7,
            )
        for b_idx, item in enumerate(event_items):
            bf_seg = item["bf_seg"]
            mid_pos = bf_seg["Date"].iloc[item["obs_cnt"] // 2]
            seg_y = float(bf_seg["Streamflow"].max())
            if seg_y <= low_cap * 0.86:
                y_off = 5 if (b_idx % 2 == 0) else 15
                y_anchor_b = min(seg_y, low_cap * 0.82)
                ax_low.annotate(
                    f"#{item['ev_num']} ({item['rec_class']})",
                    xy=(mid_pos, y_anchor_b), xytext=(0, y_off), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=item["color_ev"],
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": item["color_ev"], "alpha": 0.88, "lw": 0.6},
                    zorder=6,
                )
        ax_low.set_title(f"B. Low-Flow Seasonal Overview (Linear Scale Capped at {low_cap:.0f} m³/s)", fontsize=9.8, loc="left", fontweight="bold")
        ax_low.grid(True, alpha=0.3)
        ax_low.xaxis.set_major_locator(mdates.MonthLocator())
        ax_low.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

        if ax_res is not None and dd_item is not None:
            dd_dates = dd_item["Dates_DD"]
            resid = dd_item["Q_Base_DD"] - dd_item["Q_Fit_DD"]
            ax_res.axhline(0.0, color="black", lw=0.9)
            pos_r = resid >= 0
            ax_res.vlines(dd_dates[pos_r], 0.0, resid[pos_r], color="steelblue", lw=1.4, alpha=0.85, label="Observed > Exponential Fit")
            ax_res.vlines(dd_dates[~pos_r], 0.0, resid[~pos_r], color="crimson", lw=1.4, alpha=0.85, label="Observed < Exponential Fit")
            pk_s = dd_item["Peak_Date"].strftime("%d %b %Y")
            tr_s = dd_item["Trough_Date"].strftime("%d %b %Y")
            rmse_dd = dd_item.get("RMSE_WY", np.nan)
            rmse_s = f"RMSE = {rmse_dd:.1f} m³/s" if np.isfinite(rmse_dd) else ""
            ax_res.set_title(
                f"C. Seasonal Drawdown Exponential Fit Residuals ({pk_s} – {tr_s}, {len(dd_dates)} days | R² = {dd_item['R2_WY']:.2f}, {rmse_s})",
                fontsize=9.6, loc="left", fontweight="bold",
            )
            ax_res.set_ylabel("Residual (m³/s)")
            ax_res.set_xlabel("Date")
            ax_res.grid(True, alpha=0.3)
            ax_res.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
            ax_res.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            _safe_legend(ax_res, loc="upper right", fontsize=7.5, ncol=2)

        fig_a.subplots_adjust(left=0.06, right=0.98, top=0.905, bottom=0.06)
        fig_a.savefig(overview_dir / f"WY_{wy}_Overview.png", dpi=wy_dpi)
        if export_pdf:
            fig_a.savefig(overview_dir / f"WY_{wy}_Overview.pdf", dpi=pdf_dpi)
        plt.close(fig_a)
        overview_created += 1

        # FIGURE B: SCREENED RECESSION CHARACTERISTICS (STANDARDIZED GRID)
        if n_ev == 0:
            fig_b, ax_empty = plt.subplots(figsize=(9.5, 3.4))
            ax_empty.axis("off")
            ax_empty.text(
                0.5, 0.5,
                f"{river_name} – Water Year {wy} ({d0_str} – {d1_str})\n\n"
                "No individual event windows passed all physical recession screening criteria in this Water Year.\n"
                "(Full-record ETS and Water-Year drawdown metrics are still reported in Figure A and Excel tables.)",
                ha="center", va="center", fontsize=10.2, color="0.35",
            )
            fig_b.savefig(recessions_dir / f"WY_{wy}_Recessions.png", dpi=wy_dpi)
            if export_pdf:
                fig_b.savefig(recessions_dir / f"WY_{wy}_Recessions.pdf", dpi=pdf_dpi)
            plt.close(fig_b)
            recession_sheets_created += 1
            continue

        n_cols = 3 if n_ev >= 3 else n_ev
        n_rows = math.ceil(n_ev / n_cols)
        fig_w = max(10.2, 4.65 * n_cols)
        fig_h = 2.35 + 3.45 * n_rows

        fig_b, axes_b = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        flat_axes = axes_b.ravel()

        for idx, item in enumerate(event_items):
            ax = flat_axes[idx]
            rec_seg = item["rec_seg"]
            bf_seg = item["bf_seg"]
            col_ev = item["color_ev"]
            qual = item["quality"]
            is_good = (qual == "Good")

            ax.plot(rec_seg["Date"], rec_seg["Streamflow"], color="0.68", lw=1.2)
            if "Q_Base_RecCurve_Linear" in rec_seg.columns:
                ax.plot(rec_seg["Date"], rec_seg["Q_Base_RecCurve_Linear"], color="#1b365d", ls=":", lw=1.2, alpha=0.82)
            if "Q_Base_Eckhardt" in rec_seg.columns:
                ax.plot(rec_seg["Date"], rec_seg["Q_Base_Eckhardt"], color="teal", ls="-.", lw=1.2, alpha=0.82)

            ax.plot(bf_seg["Date"], bf_seg["Streamflow"], color=col_ev, lw=2.3 if is_good else 1.9, alpha=0.95 if is_good else 0.78)
            ax.plot(bf_seg["Date"], item["q_fit"], color="darkorange", ls="-" if is_good else "--", lw=2.0 if is_good else 1.5, alpha=0.95 if is_good else 0.72)
            ax.axvline(bf_seg["Date"].iloc[0], color=col_ev, ls=":", lw=0.85, alpha=0.75)
            ax.axvline(bf_seg["Date"].iloc[-1], color="0.35", ls=":", lw=0.85, alpha=0.75)

            s_lbl = bf_seg["Date"].iloc[0].strftime("%d %b")
            e_lbl = bf_seg["Date"].iloc[-1].strftime("%d %b")
            title_tag = f"#{item['ev_num']} {item['iid']} | {item['rec_class']}"
            sub_tag = f"{s_lbl}–{e_lbl} (n = {item['obs_cnt']} d) | {qual} Fit"
            if item["disc_flag"]:
                sub_tag += " | [!] Step Discontinuity"
            ax.set_title(f"{title_tag}\n{sub_tag}", fontsize=8.3, fontweight="bold", color=col_ev)
            ax.set_ylabel("Discharge (m³/s)", fontsize=8.0)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.tick_params(axis="both", labelsize=7.5)

            y_lo = float(min(rec_seg["Streamflow"].min(), rec_seg["Q_Base_Eckhardt"].min() if "Q_Base_Eckhardt" in rec_seg.columns else rec_seg["Streamflow"].min()))
            y_ctx_hi = float(rec_seg["Streamflow"].max())
            y_win_hi = float(bf_seg["Streamflow"].max()) if not bf_seg.empty else y_ctx_hi
            q0_ev = float(bf_seg["Streamflow"].iloc[0]) if not bf_seg.empty else y_win_hi
            y_hi = min(y_ctx_hi, max(q0_ev * 2.6, y_win_hi * 1.20))
            pad_y = max(0.08 * (y_hi - y_lo), 0.05 * max(y_hi, 1e-4))
            ax.set_ylim(max(0.0, y_lo - pad_y), y_hi + pad_y * 1.55)

            if np.isfinite(item["ci_half"]):
                short_note = "*" if item["obs_cnt"] < 15 else ""
                alpha_str = f"α = {item['alpha']:.4f} ± {item['ci_half']:.4f} /d{short_note}"
            else:
                alpha_str = f"α = {item['alpha']:.4f} /d"
            hl_str = f"t½ = {item['half_life']:.1f} d" if np.isfinite(item["half_life"]) else ""
            qp_str = f"Q₀ = P{item['q_start_pct']:.0f}" if np.isfinite(item["q_start_pct"]) else ""
            if np.isfinite(item["rmse"]):
                rv = float(item["rmse"])
                rmse_str = f"RMSE = {rv:.3f} {DISCHARGE_UNIT}" if rv < 0.05 else (f"RMSE = {rv:.2f} {DISCHARGE_UNIT}" if rv < 0.5 else f"RMSE = {rv:.1f} {DISCHARGE_UNIT}")
            else:
                rmse_str = ""
            stats_txt = f"{alpha_str}\n{hl_str} | {qp_str}\nR² = {item['r2']:.3f} | {rmse_str}"

            box_edge = "#c0392b" if (item["disc_flag"] or qual == "Low") else ("#d68910" if qual == "Moderate" else "0.55")
            box_bg = "#fff5f5" if item["disc_flag"] else ("#fef9e7" if not is_good else "white")
            ax.text(
                0.97, 0.96, stats_txt,
                transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
                bbox={"facecolor": box_bg, "alpha": 0.92, "edgecolor": box_edge, "lw": 0.9, "pad": 2.4},
            )
            total_curves_plotted += 1

        for idx_unused in range(n_ev, len(flat_axes)):
            flat_axes[idx_unused].axis("off")

        legend_handles = [
            Line2D([0], [0], color="0.68", lw=1.3, label="Context Streamflow"),
            Line2D([0], [0], color="#1b365d", ls=":", lw=1.4, label="Linear Recession Curve"),
            Line2D([0], [0], color="teal", ls="-.", lw=1.4, label="Eckhardt Baseflow"),
            Line2D([0], [0], color="#0b6623", lw=2.3, label="Slow (t½ ≥ 20 d)"),
            Line2D([0], [0], color="#a61c3c", lw=2.3, label="Intermediate (10–20 d)"),
            Line2D([0], [0], color="#1f4e79", lw=2.3, label="Fast (t½ < 10 d)"),
            Line2D([0], [0], color="darkorange", ls="-", lw=2.0, label="Exponential Fit (Good R² ≥ 0.80)"),
            Line2D([0], [0], color="darkorange", ls="--", lw=1.6, label="Exponential Fit (Moderate/Low R² < 0.80)"),
        ]
        n_good_wy = sum(1 for e in event_items if e["quality"] == "Good")
        n_mod_wy = sum(1 for e in event_items if e["quality"] == "Moderate")
        n_low_wy = sum(1 for e in event_items if e["quality"] == "Low")
        # Compute exact figure-fraction positions in inches so title, legend, and row-1 titles NEVER collide!
        title_y = 1.0 - (0.18 / fig_h)
        leg_y = 1.0 - (0.82 / fig_h)
        top_pad = max(0.55, 1.0 - (1.88 / fig_h))

        fig_b.suptitle(
            f"{river_name} – Water Year {wy} Screened Recession Characteristics ({d0_str} – {d1_str})\n"
            f"{n_ev} {'Event' if n_ev == 1 else 'Events'} ({n_good_wy} Good, {n_mod_wy} Moderate, {n_low_wy} Low Fit)  |  * 95% HAC CI short-window caution (n < 15 d)",
            fontsize=10.8, fontweight="bold", y=title_y, va="top",
        )
        fig_b.legend(
            handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, leg_y),
            ncol=4, fontsize=7.6, frameon=True, framealpha=0.94,
        )
        fig_b.subplots_adjust(left=0.06, right=0.98, top=top_pad, bottom=0.07, hspace=0.50, wspace=0.22)
        fig_b.savefig(recessions_dir / f"WY_{wy}_Recessions.png", dpi=wy_dpi)
        if export_pdf:
            fig_b.savefig(recessions_dir / f"WY_{wy}_Recessions.pdf", dpi=pdf_dpi)
        plt.close(fig_b)
        recession_sheets_created += 1

    fmt_note = "PNG + vector PDF" if export_pdf else "PNG"
    print(
        f"✔ Water-Year publication figures ({fmt_note}): {overview_created} Overview sheets (Figure A -> {overview_dir}) "
        f"+ {recession_sheets_created} Recession sheets covering {total_curves_plotted}/{len(valid_alpha)} curves (Figure B -> {recessions_dir})"
    )
    return overview_created, total_curves_plotted


# ============================================================
# 6. STAGE 7 PROCESSOR
# ============================================================


def _wy_pettitt_test(values: np.ndarray) -> tuple[int, float, float]:
    """Non-parametric Pettitt (1979) single change-point test on annual Water-Year series."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n < 8 or not np.all(np.isfinite(y)):
        return -1, np.nan, np.nan
    u = np.zeros(n - 1, dtype=float)
    for t in range(n - 1):
        diff = y[:t + 1, None] - y[None, t + 1:]
        u[t] = float(np.sum(np.sign(diff)))
    k_idx = int(np.argmax(np.abs(u)))
    k_stat = float(np.abs(u[k_idx]))
    p_val = float(min(1.0, 2.0 * np.exp((-6.0 * (k_stat ** 2)) / (n ** 3 + n ** 2))))
    return k_idx + 1, k_stat, p_val


def _run_annual_wy_bfast(
    wy_years: np.ndarray,
    values: np.ndarray,
    series_name: str,
    log_transform: bool = False,
    min_seg_wy: int = 5,
    max_breaks: int = 3,
) -> dict:
    """
    Annual Water-Year BFAST (piecewise Slope+Level trend & intercept-only Level-Shift)
    with AR(1) Sieve-Bootstrap Sup-F, DP-BIC-MA changepoint weights, Pettitt test,
    and Hamed-Rao Mann-Kendall trend. Zero seasonal overfitting on annual WY points.
    """
    yrs = np.asarray(wy_years, dtype=float)
    raw = np.asarray(values, dtype=float)
    valid = np.isfinite(yrs) & np.isfinite(raw) & ((raw > EPSILON) if log_transform else True)
    n = int(valid.sum())
    if n < max(12, 2 * min_seg_wy):
        return {
            "Series": series_name, "Transform": "log" if log_transform else "linear",
            "Status": "Insufficient_WYs", "WY_Valid": n,
            "Trend_Breakpoint_Count": 0, "Trend_Breakpoints": "", "Trend_SupF": np.nan, "Trend_p_value": np.nan,
            "LevelShift_Count": 0, "LevelShift_Breakpoints": "", "LevelShift_SupF": np.nan, "LevelShift_p_value": np.nan,
            "BIC_MA_W_Slope": np.nan, "BIC_MA_W_Level": np.nan,
            "Pettitt_WY": "", "Pettitt_p_value": np.nan,
            "MK_Tau": np.nan, "MK_p_value": np.nan, "MK_Trend_Direction": "Insufficient_Data",
            "Sen_Slope_Per_Decade": np.nan, "Logit_MK_p_value": np.nan,
        }

    yv = yrs[valid]
    rv = raw[valid]
    y = np.log(rv) if log_transform else rv.copy()
    t_norm = yv - yv[0]
    min_seg = max(min_seg_wy, int(round(0.15 * n)))
    if n < 2 * min_seg:
        min_seg = max(4, n // 3)

    X_slp = np.column_stack([np.ones(n), t_norm])
    X_lvl = np.ones((n, 1), dtype=float)

    supf_s, p_s, bp_s = _sup_f_test(X_slp, y, min_seg=min_seg, n_boot=399, seed=42)
    phi_s = _estimate_split_ar1(X_slp, y, bp_s) if (bp_s is not None and bp_s >= min_seg) else 0.0
    bma_s = _beast_bma_breakpoints_dp(X_slp, y, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_s)
    trend_bps: list[int] = []
    if np.isfinite(p_s) and p_s < 0.05:
        if len(bma_s["map_bps"]) > 0:
            trend_bps = list(bma_s["map_bps"])
        elif bma_s["prob_any_break"] >= 0.50 and bp_s is not None:
            trend_bps = [int(bp_s)]

    trend_fit = np.zeros(n, dtype=float)
    bounds_s = [0] + trend_bps + [n]
    for i in range(len(bounds_s) - 1):
        s0, s1 = bounds_s[i], bounds_s[i + 1]
        _, beta = _ols_sse(X_slp[s0:s1], y[s0:s1])
        trend_fit[s0:s1] = X_slp[s0:s1] @ beta

    supf_l, p_l, bp_l = _sup_f_test(X_lvl, y, min_seg=min_seg, n_boot=399, seed=107)
    phi_l = _estimate_split_ar1(X_lvl, y, bp_l) if (bp_l is not None and bp_l >= min_seg) else 0.0
    bma_l = _beast_bma_breakpoints_dp(X_lvl, y, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_l)
    lvl_bps: list[int] = []
    if np.isfinite(p_l) and p_l < 0.05:
        if len(bma_l["map_bps"]) > 0:
            lvl_bps = list(bma_l["map_bps"])
        elif bma_l["prob_any_break"] >= 0.50 and bp_l is not None:
            lvl_bps = [int(bp_l)]

    lvl_fit = np.zeros(n, dtype=float)
    bounds_l = [0] + lvl_bps + [n]
    for i in range(len(bounds_l) - 1):
        s0, s1 = bounds_l[i], bounds_l[i + 1]
        lvl_fit[s0:s1] = float(np.mean(y[s0:s1]))

    pet_idx, _, pet_p = _wy_pettitt_test(y)
    pet_wy = f"WY {int(yv[pet_idx])}" if (0 <= pet_idx < n) else ""
    mk = mann_kendall_theil_sen(y, steps_per_decade=10.0)

    logit_p = np.nan
    if (not log_transform) and ("BFI" in series_name):
        p_cl = np.clip(y / 100.0, 0.005, 0.995)
        mk_l = mann_kendall_theil_sen(np.log(p_cl / (1.0 - p_cl)), steps_per_decade=10.0)
        logit_p = mk_l.get("MK_p_value", np.nan)

    return {
        "Series": series_name,
        "Transform": "log" if log_transform else "linear",
        "Status": "Success",
        "WY_Valid": n,
        "Min_Seg_WY": min_seg,
        "Trend_Breakpoint_Count": len(trend_bps),
        "Trend_Breakpoints": "; ".join(f"WY {int(yv[b])}" for b in trend_bps),
        "Trend_SupF": float(supf_s),
        "Trend_p_value": float(p_s),
        "LevelShift_Count": len(lvl_bps),
        "LevelShift_Breakpoints": "; ".join(f"WY {int(yv[b])}" for b in lvl_bps),
        "LevelShift_SupF": float(supf_l),
        "LevelShift_p_value": float(p_l),
        "BIC_MA_W_Slope": float(bma_s["prob_any_break"]),
        "BIC_MA_W_Level": float(bma_l["prob_any_break"]),
        "Pettitt_WY": pet_wy,
        "Pettitt_p_value": float(pet_p),
        "MK_Tau": float(mk["MK_Tau"]),
        "MK_p_value": float(mk["MK_p_value"]),
        "MK_Trend_Direction": str(mk["Trend_Direction"]),
        "Sen_Slope_Per_Decade": float(mk["Sen_Slope_Per_Decade"]),
        "Logit_MK_p_value": float(logit_p) if np.isfinite(logit_p) else np.nan,
        "wy_years": yv,
        "y": y,
        "trend": trend_fit,
        "trend_bps": trend_bps,
        "lvl_trend": lvl_fit,
        "lvl_bps": lvl_bps,
        "p_cp_win_slope": np.minimum(1.0, np.convolve(bma_s["p_cp"], np.ones(5, dtype=float), mode="same")),
        "p_cp_win_level": np.minimum(1.0, np.convolve(bma_l["p_cp"], np.ones(5, dtype=float), mode="same")),
    }


def _draw_wy_bfast_row(axL, axR, res: dict, ylbl: str, title_l: str, is_bfi: bool = False) -> None:
    """Render one high-visibility Water-Year BFAST + BIC-MA row."""
    wys = res["wy_years"]
    y = res["y"]
    axL.plot(wys, y, "o-", color="#1f4e78", lw=1.25, ms=4.2, alpha=0.90)

    trend_bps = res.get("trend_bps", [])
    lvl_bps = res.get("lvl_bps", [])
    mk_p = res.get("MK_p_value", np.nan)
    mk_sig = np.isfinite(mk_p) and mk_p < 0.05
    has_sig = bool(trend_bps or mk_sig)
    tr_col = "crimson" if has_sig else "#34495e"
    tr_ls = "-" if has_sig else "--"
    tr_lw = 2.4 if has_sig else 2.2

    bounds = [0] + trend_bps + [len(wys)]
    for si in range(len(bounds) - 1):
        s0, s1 = bounds[si], bounds[si + 1]
        axL.plot(wys[s0:s1], res["trend"][s0:s1], color=tr_col, ls=tr_ls, lw=tr_lw, zorder=5)

    for bp in trend_bps:
        axL.axvline(wys[bp], color="crimson", ls="--", lw=1.6, zorder=4)
        axR.axvline(wys[bp], color="crimson", ls="--", lw=1.3, zorder=4)
        axL.text(
            wys[bp], float(np.nanmax(y)), f" Break: WY {int(wys[bp])}",
            va="top", ha="left", fontsize=7.8, fontweight="bold", color="crimson",
            bbox={"facecolor": "#fdedec", "alpha": 0.92, "edgecolor": "crimson", "lw": 0.6, "pad": 1.2},
        )

    if lvl_bps:
        bounds_l = [0] + lvl_bps + [len(wys)]
        for si_l in range(len(bounds_l) - 1):
            s0_l, s1_l = bounds_l[si_l], bounds_l[si_l + 1]
            axL.plot(wys[s0_l:s1_l], res["lvl_trend"][s0_l:s1_l], color="#d35400", ls="--", lw=2.1, zorder=5)
        for lbp in lvl_bps:
            axL.axvline(wys[lbp], color="#d35400", ls=":", lw=1.6, zorder=4)
            axR.axvline(wys[lbp], color="#d35400", ls=":", lw=1.3, zorder=4)
            y_pos = float(np.nanmin(y)) if trend_bps else float(np.nanmax(y))
            va_l = "bottom" if trend_bps else "top"
            axL.text(
                wys[lbp], y_pos, f" Step: WY {int(wys[lbp])}",
                va=va_l, ha="left", fontsize=7.8, fontweight="bold", color="#b03a2e",
                bbox={"facecolor": "#fef5e7", "alpha": 0.92, "edgecolor": "#d35400", "lw": 0.6, "pad": 1.2},
            )

    n_all_brks = len(trend_bps) + len(lvl_bps)
    if n_all_brks > 0:
        badge_txt = f"BFAST: {len(trend_bps)} slope / {len(lvl_bps)} step break(s)"
        badge_col, badge_bg, badge_ec = "#922b21", "#fdedec", "crimson"
    elif mk_sig:
        badge_txt = f"BFAST: 0 breaks | {res.get('MK_Trend_Direction', 'Trend')}"
        badge_col, badge_bg, badge_ec = "#922b21", "#fdedec", "crimson"
    else:
        badge_txt = "BFAST: 0 breaks | Stationary"
        badge_col, badge_bg, badge_ec = "#2c3e50", "#f4f6f7", "#7f8c8d"
    axL.text(
        0.012, 0.94, badge_txt, transform=axL.transAxes, ha="left", va="top",
        fontsize=7.9, fontweight="bold", color=badge_col,
        bbox={"facecolor": badge_bg, "edgecolor": badge_ec, "alpha": 0.92, "lw": 0.7, "pad": 2.0},
        zorder=7,
    )

    tags = [f"MK τ={res['MK_Tau']:+.2f} (p={mk_p:.4f})"]
    if is_bfi and np.isfinite(res.get("Logit_MK_p_value", np.nan)):
        tags.append(f"Logit p={res['Logit_MK_p_value']:.4f}")
    if trend_bps:
        tags.append(f"SlopeBrk: {res['Trend_Breakpoints']} (p={res['Trend_p_value']:.3f})")
    if lvl_bps:
        tags.append(f"LvlStep: {res['LevelShift_Breakpoints']} (p={res['LevelShift_p_value']:.3f})")
    elif not trend_bps:
        tags.append(f"Lvl p={res['LevelShift_p_value']:.3f}")

    axL.set_title(f"{title_l} | " + " | ".join(tags), fontsize=8.9, loc="left", fontweight="bold")
    axL.set_ylabel(ylbl, fontsize=8.6)
    axL.grid(True, alpha=0.3)

    axR.fill_between(wys, 0.0, res["p_cp_win_level"], color="darkorange", alpha=0.30)
    axR.plot(wys, res["p_cp_win_level"], color="darkorange", lw=1.5)
    axR.plot(wys, res["p_cp_win_slope"], color="navy", lw=1.25, ls="--")
    axR.set_ylim(0.0, 1.05)
    axR.set_ylabel("BIC-MA CP Wt.", fontsize=8.3)
    axR.set_title(
        f"W_any: Lvl={res['BIC_MA_W_Level']:.2f} | Slp={res['BIC_MA_W_Slope']:.2f} | Pettitt p={res['Pettitt_p_value']:.3f}",
        fontsize=8.6, loc="left", fontweight="bold",
    )
    axR.grid(True, alpha=0.3)


def run_and_plot_water_year_bfast(
    wy_df: pd.DataFrame,
    river_name: str,
    tables_directory: Path,
    wy_diag_dir: Path,
    export_pdf: bool = PLOTTING_CONFIG.export_vector_pdf,
) -> dict[str, dict]:
    """
    Run Annual Water-Year BFAST on core Water-Year series and save:
      - Tables/water_year_bfast_summary.csv
      - Figures/03_Water_Year_Analysis/WY_Alpha_BFAST.png
      - Figures/03_Water_Year_Analysis/WY_Baseflow_BFAST.png
    Mirrors 02_Recession_Cycles/02_Alpha_BFAST.png & 03_Baseflow_BFAST.png 1:1.
    """
    if wy_df.empty:
        return {}

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    specs = [
        ("WY_ETS_Alpha_GW", True),
        ("WY_Event_Median_Alpha", True),
        ("Alpha_WY_Drawdown", True),
        ("WY_BFI_%", False),
        ("WY_Mean_Baseflow", True),
    ]
    wy_bfast_map: dict[str, dict] = {}
    sum_rows = []
    wys_all = wy_df["Water_Year"].to_numpy(dtype=float)

    for col, do_log in specs:
        if col not in wy_df.columns:
            continue
        res = _run_annual_wy_bfast(wys_all, wy_df[col].to_numpy(dtype=float), series_name=col, log_transform=do_log)
        wy_bfast_map[col] = res
        sum_rows.append({
            k: v for k, v in res.items()
            if k not in ("wy_years", "y", "trend", "trend_bps", "lvl_trend", "lvl_bps", "p_cp_win_slope", "p_cp_win_level")
        })

    if sum_rows:
        pd.DataFrame(sum_rows).to_csv(tables_directory / "water_year_bfast_summary.csv", index=False, encoding="utf-8-sig")

    leg_handles = [
        Line2D([0], [0], color="#1f4e78", marker="o", ms=4.2, lw=1.25, label="Water-Year value"),
        Line2D([0], [0], color="crimson", lw=2.4, label="Significant BFAST trend / break"),
        Line2D([0], [0], color="#34495e", ls="--", lw=2.2, label="BFAST trend — stationary (p≥0.05)"),
        Line2D([0], [0], color="#d35400", ls="--", lw=2.1, label="Confirmed Level-Shift step (p<0.05)"),
        Patch(facecolor="darkorange", alpha=0.35, edgecolor="darkorange", label="Level-Shift BIC-MA wt (±2 WY)"),
        Line2D([0], [0], color="navy", ls="--", lw=1.3, label="Slope+Level BIC-MA wt"),
    ]
    wy_lo, wy_hi = float(np.nanmin(wys_all)) - 0.5, float(np.nanmax(wys_all)) + 0.5

    # 1. WY_Alpha_BFAST.png
    a_specs = [
        ("WY_ETS_Alpha_GW", r"Log $\alpha_{\mathrm{GW}}$ ($\ln\ \mathrm{d}^{-1}$)", "B. Water-Year BFAST on ETS Groundwater α_GW (Log-Space)"),
        ("Alpha_WY_Drawdown", r"Log $\alpha_{\mathrm{WY}}$ ($\ln\ \mathrm{d}^{-1}$)", "C. Water-Year BFAST on Seasonal Drawdown α_WY (Log-Space)"),
    ]
    if "WY_Event_Median_Alpha" in wy_bfast_map and wy_bfast_map["WY_Event_Median_Alpha"].get("Status") == "Success":
        a_specs[1] = ("WY_Event_Median_Alpha", r"Log $\alpha_{\mathrm{Event}}$ ($\ln\ \mathrm{d}^{-1}$)", "C. Water-Year BFAST on Event Median α (Log-Space)")
    valid_a = [s for s in a_specs if s[0] in wy_bfast_map and wy_bfast_map[s[0]].get("Status") == "Success"]

    if valid_a:
        fig_a = plt.figure(figsize=(15.0, 3.6 + 2.95 * len(valid_a)))
        gs_a = fig_a.add_gridspec(1 + len(valid_a), 2, width_ratios=[2.25, 1.0], height_ratios=[1.12] + [1.0] * len(valid_a), hspace=0.40, wspace=0.18)

        ax_top = fig_a.add_subplot(gs_a[0, :])
        a_vals_all = []
        if "WY_ETS_Alpha_GW" in wy_df.columns and wy_df["WY_ETS_Alpha_GW"].notna().any():
            ax_top.plot(wys_all, wy_df["WY_ETS_Alpha_GW"], "o-", color="#c0392b", lw=1.6, ms=4.5, label=f"WY ETS α_GW (median = {wy_df['WY_ETS_Alpha_GW'].median():.4f}/d)")
            a_vals_all.append(wy_df["WY_ETS_Alpha_GW"].to_numpy(dtype=float))
        second_col = a_specs[1][0]
        if second_col in wy_df.columns and wy_df[second_col].notna().any():
            lbl_2 = "WY Event Median α" if second_col == "WY_Event_Median_Alpha" else "WY Seasonal Drawdown α"
            ax_top.plot(wys_all, wy_df[second_col], "s-", color="#1f4e78", lw=1.6, ms=4.3, label=f"{lbl_2} (median = {wy_df[second_col].median():.4f}/d)")
            a_vals_all.append(wy_df[second_col].to_numpy(dtype=float))
        if a_vals_all:
            a_hi = float(np.nanmax(np.concatenate(a_vals_all)))
            if np.isfinite(a_hi) and a_hi > 0:
                ax_top.set_ylim(0.0, a_hi * 1.22)
        ax_top.set_xlim(wy_lo, wy_hi)
        ax_top.set_ylabel("Recession Rate α (1/day)")
        ax_top.set_title("A. Water-Year Recession Rates (α, Physical Units)", fontsize=9.8, loc="left", fontweight="bold")
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(loc="upper right", fontsize=8.4, ncol=2, framealpha=0.94)

        for idx_r, (col, ylbl, title_l) in enumerate(valid_a, start=1):
            axL = fig_a.add_subplot(gs_a[idx_r, 0])
            axR = fig_a.add_subplot(gs_a[idx_r, 1])
            _draw_wy_bfast_row(axL, axR, wy_bfast_map[col], ylbl, title_l, is_bfi=False)
            axL.set_xlim(wy_lo, wy_hi)
            axR.set_xlim(wy_lo, wy_hi)
            if idx_r == len(valid_a):
                axL.set_xlabel("Water Year")
                axR.set_xlabel("Water Year")

        fig_a.suptitle(f"{river_name} – Water-Year Recession Rate (α) Changes & BFAST (n = {len(wy_df)} Water Years)", fontsize=12.0, fontweight="bold", y=0.985)
        fig_a.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=8.0, frameon=True, framealpha=0.95)
        fig_a.subplots_adjust(left=0.07, right=0.98, top=0.875, bottom=0.07)
        fig_a.savefig(Path(wy_diag_dir) / "WY_Alpha_BFAST.png", dpi=FIGURE_DPI)
        if export_pdf:
            fig_a.savefig(Path(wy_diag_dir) / "WY_Alpha_BFAST.pdf", dpi=300)
        plt.close(fig_a)

    # 2. WY_Baseflow_BFAST.png (Eckhardt drought-safe WY_BFI_% & WY_Mean_Baseflow)
    b_specs = [
        ("WY_BFI_%", "Water-Year BF% (%)", "A. Water-Year Baseflow Contribution (Eckhardt BF%) & BFAST", True),
        ("WY_Mean_Baseflow", r"Log Baseflow ($\ln\ \mathrm{m}^3/\mathrm{s}$)", "B. Water-Year Mean Baseflow Discharge (Eckhardt, Log-Space) & BFAST", False),
    ]
    valid_b = [s for s in b_specs if s[0] in wy_bfast_map and wy_bfast_map[s[0]].get("Status") == "Success"]
    if valid_b:
        fig_b, axes_b = plt.subplots(len(valid_b), 2, figsize=(15.0, 3.3 * len(valid_b) + 1.15), sharex=True, gridspec_kw={"width_ratios": [2.25, 1.0]}, squeeze=False)
        for r_i, (col, ylbl, title_l, is_bfi) in enumerate(valid_b):
            _draw_wy_bfast_row(axes_b[r_i, 0], axes_b[r_i, 1], wy_bfast_map[col], ylbl, title_l, is_bfi=is_bfi)
            axes_b[r_i, 0].set_xlim(wy_lo, wy_hi)
            axes_b[r_i, 1].set_xlim(wy_lo, wy_hi)
        axes_b[-1, 0].set_xlabel("Water Year")
        axes_b[-1, 1].set_xlabel("Water Year")
        fig_b.suptitle(f"{river_name} – Water-Year Baseflow Contribution (BF%) & Discharge Changes + BFAST (n = {len(wy_df)} Water Years)", fontsize=11.8, fontweight="bold", y=0.985)
        fig_b.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, fontsize=8.0, frameon=True, framealpha=0.95)
        fig_b.tight_layout(rect=[0, 0, 1, 0.87])
        fig_b.savefig(Path(wy_diag_dir) / "WY_Baseflow_BFAST.png", dpi=FIGURE_DPI)
        if export_pdf:
            fig_b.savefig(Path(wy_diag_dir) / "WY_Baseflow_BFAST.pdf", dpi=300)
        plt.close(fig_b)

    return wy_bfast_map


def process_bfast_and_cycles(
    river_name: str,
    results_directory: Path,
    bfast_min_years: int = CYCLE_BFAST_CONFIG.bfast_min_segment_years,
    water_year_start: int | str = CYCLE_BFAST_CONFIG.water_year_start_month,
    plot_wy_recessions: bool = PLOTTING_CONFIG.plot_water_year_recessions,
    export_pdf: bool = PLOTTING_CONFIG.export_vector_pdf,
) -> dict:
    """
    Run Water-Year baseflow cycle & seasonal drawdown detection, within-year
    segmented breakpoints, continuous macro cycles, and multi-year BFAST.
    """
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures"
    wy_diag_dir = figures_directory / "03_Water_Year_Analysis"
    monthly_bfast_dir = figures_directory / "01_Shared_Figures" / "Monthly_BFAST"
    tables_directory.mkdir(parents=True, exist_ok=True)
    wy_diag_dir.mkdir(parents=True, exist_ok=True)
    monthly_bfast_dir.mkdir(parents=True, exist_ok=True)

    daily_file = tables_directory / "daily_baseflow_separation.csv"
    if not daily_file.exists():
        raise FileNotFoundError(f"Daily baseflow separation file not found: {daily_file}")

    sep_df = pd.read_csv(daily_file, parse_dates=["Date"])
    for num_col in (
        "Streamflow",
        "Q_Base_RecCurve_Linear",
        "Q_Base_RecCurve_Linear_Low",
        "Q_Base_RecCurve_Linear_High",
        "Q_Base_Wittenberg_Nonlinear",
        "Q_Base_LH_RecCal",
        "Q_Base_Eckhardt",
        "Q_Base_ChapmanMaxwell",
        "Q_Base_LyneHollick",
        "Q_Base_UKIH",
    ):
        if num_col in sep_df.columns:
            sep_df[num_col] = pd.to_numeric(sep_df[num_col], errors="coerce")

    valid_daily = sep_df.dropna(subset=["Date", "Streamflow", "Q_Base_Eckhardt"]).copy()
    valid_daily["Month"] = valid_daily["Date"].dt.month
    valid_daily["Year"] = valid_daily["Date"].dt.year

    # Monthly climatology & objective Wet/Dry season partition (vectorized, warning-free)
    vd_clim = valid_daily.copy()
    vd_clim["_Year"] = vd_clim["Date"].dt.year
    clim_agg = {
        "Observed_Years": ("_Year", "nunique"),
        "Mean_Streamflow": ("Streamflow", "mean"),
        "Median_Streamflow": ("Streamflow", "median"),
        "Eckhardt_Mean_Baseflow": ("Q_Base_Eckhardt", "mean"),
        "Eckhardt_Median_Baseflow": ("Q_Base_Eckhardt", "median"),
        "_sum_qb_eck": ("Q_Base_Eckhardt", "sum"),
        "_sum_q": ("Streamflow", "sum"),
    }
    has_reclin_c = "Q_Base_RecCurve_Linear" in vd_clim.columns
    if has_reclin_c:
        clim_agg["RecCurve_Linear_Mean_Baseflow"] = ("Q_Base_RecCurve_Linear", "mean")
        clim_agg["_sum_qb_rec"] = ("Q_Base_RecCurve_Linear", "sum")

    clim_df = vd_clim.groupby("Month", as_index=False).agg(**clim_agg)
    clim_df["Eckhardt_Mean_BFI_%"] = np.where(
        clim_df["_sum_q"] > 0,
        100.0 * clim_df["_sum_qb_eck"] / clim_df["_sum_q"],
        np.nan,
    )
    if has_reclin_c:
        clim_df["RecCurve_Linear_Mean_BFI_%"] = np.where(
            clim_df["_sum_q"] > 0,
            100.0 * clim_df["_sum_qb_rec"] / clim_df["_sum_q"],
            np.nan,
        )
        clim_df = clim_df.drop(columns=["_sum_qb_eck", "_sum_qb_rec", "_sum_q"])
    else:
        clim_df = clim_df.drop(columns=["_sum_qb_eck", "_sum_q"])

    # Compute monthly & seasonal recession rates using the EXACT same ETS estimator (Roques et al., 2017) as Stage 5!
    from .config import ANALYSIS_CONFIG
    vd_sorted = valid_daily.sort_values("Date").reset_index(drop=True)
    q_vd = vd_sorted["Streamflow"].to_numpy(dtype=float)

    ets_monthly_pairs = extract_full_record_ets_pairs_dated(
        vd_sorted["Date"],
        q_vd,
        trim_days=ANALYSIS_CONFIG.gw_lower_envelope_trim_days,
        min_run_days=ANALYSIS_CONFIG.monthly_ets_min_run_days,
        min_rel_drop=ANALYSIS_CONFIG.gw_ets_min_relative_drop,
    )
    if not ets_monthly_pairs.empty:
        ets_monthly_pairs["Month"] = ets_monthly_pairs["Date"].dt.month
        clim_alpha = (
            ets_monthly_pairs.groupby("Month", as_index=False)["Alpha_Step"]
            .agg(
                Monthly_ETS_Pairs="count",
                Monthly_P25_GW_Alpha=lambda s: float(np.percentile(s, 25)),
                Monthly_Median_Alpha="median",
            )
        )
        clim_df = clim_df.merge(clim_alpha, on="Month", how="left")
    else:
        clim_df["Monthly_ETS_Pairs"] = 0
        clim_df["Monthly_P25_GW_Alpha"] = np.nan
        clim_df["Monthly_Median_Alpha"] = np.nan

    alpha_est_path = tables_directory / "alpha_estimates.csv"
    if alpha_est_path.exists():
        ae_clim = pd.read_csv(alpha_est_path)
        if not ae_clim.empty and "Status" in ae_clim.columns:
            ae_ok = ae_clim[ae_clim["Status"].eq("Success")].copy()
            ae_ok["Month"] = pd.to_datetime(ae_ok["Baseflow_Start_Date"], errors="coerce").dt.month
            ev_m = ae_ok.groupby("Month", as_index=False).agg(Event_Count=("Alpha", "count"), Event_Median_Alpha=("Alpha", "median"))
            clim_df = clim_df.merge(ev_m, on="Month", how="left")
            clim_df["Event_Count"] = clim_df["Event_Count"].fillna(0).astype(int)
    clim_df.to_csv(tables_directory / "monthly_baseflow_climatology.csv", index=False, encoding="utf-8-sig")

    wet_months = set(clim_df.nlargest(6, "Eckhardt_Median_Baseflow")["Month"].astype(int).tolist())
    dry_months = set(range(1, 13)) - wet_months

    # 1. Water-Year Baseflow Cycles & Seasonal Peak-to-Trough Drawdowns
    wy_start_month, wy_source = determine_water_year_start_month(valid_daily, configured=water_year_start)
    wy_df, drawdown_series = analyze_water_year_cycles(valid_daily, wy_start_month, wet_months, dry_months)

    # Enrich EVERY complete Water Year with representative WY ETS groundwater alpha_GW & event mean/median alpha!
    if not wy_df.empty:
        ets_dated = extract_full_record_ets_pairs_dated(vd_sorted["Date"], q_vd)
        if not ets_dated.empty:
            q_pos_vd = q_vd[np.isfinite(q_vd) & (q_vd > 0)]
            q75_cap = float(np.percentile(q_pos_vd, 75)) if len(q_pos_vd) else np.inf
            ets_dated["Water_Year"] = assign_water_year(ets_dated["Date"], wy_start_month)
            ets_dom = ets_dated[ets_dated["Q_Mid"] <= q75_cap]
            if len(ets_dom) < 20:
                ets_dom = ets_dated
            wy_ets_rows = []
            for wy_yr_k, g_ets in ets_dom.groupby("Water_Year", sort=True):
                if len(g_ets) >= 8:
                    a_w, _, _, _, _, _ = _fit_quantile_envelope(
                        g_ets["Q_Mid"].to_numpy(dtype=float),
                        g_ets["Neg_dQ_dt"].to_numpy(dtype=float),
                        quantile=0.25, n_bins=5, min_bin_count=2,
                    )
                else:
                    a_w = float(np.percentile(g_ets["Alpha_Step"], 25)) if len(g_ets) else np.nan
                wy_ets_rows.append({
                    "Water_Year": int(wy_yr_k),
                    "WY_ETS_Pairs": int(len(g_ets)),
                    "WY_ETS_Sample_Flag": "Adequate (n>=25)" if len(g_ets) >= 25 else "Sparse (n<25)",
                    "WY_ETS_Alpha_GW": a_w,
                    "WY_ETS_k_GW": float(np.exp(-a_w)) if (np.isfinite(a_w) and a_w > 0) else np.nan,
                    "WY_ETS_Half_Life_Days": float(np.log(2.0) / a_w) if (np.isfinite(a_w) and a_w > 0) else np.nan,
                    "WY_ETS_Alpha_Median": float(np.median(g_ets["Alpha_Step"])) if len(g_ets) else np.nan,
                })
            wy_df = wy_df.merge(pd.DataFrame(wy_ets_rows), on="Water_Year", how="left")

        yearly_alpha_path_pre = tables_directory / "yearly_alpha_summary.csv"
        if yearly_alpha_path_pre.exists():
            ya_pre = pd.read_csv(yearly_alpha_path_pre)
            if not ya_pre.empty and "Water_Year" in ya_pre.columns:
                ya_merge = ya_pre[["Water_Year", "Total_Events", "Mean_Alpha", "Median_Alpha"]].rename(columns={
                    "Total_Events": "WY_Event_Count",
                    "Mean_Alpha": "WY_Event_Mean_Alpha",
                    "Median_Alpha": "WY_Event_Median_Alpha",
                })
                wy_df = wy_df.merge(ya_merge, on="Water_Year", how="left")
                wy_df["WY_Event_Count"] = wy_df["WY_Event_Count"].fillna(0).astype(int)

    wy_df.to_csv(tables_directory / "water_year_baseflow_cycles.csv", index=False, encoding="utf-8-sig")

    # 2. Within-Year Segmented Baseflow Breakpoints (Bai-Perron / Miller et al. 2015)
    wy_bp_df, wy_seg_details = analyze_within_year_breakpoints(valid_daily, wy_start_month)
    wy_bp_df.to_csv(tables_directory / "water_year_breakpoints.csv", index=False, encoding="utf-8-sig")

    # 3. Continuous Macro Baseflow Cycles (<1 yr, ~1 yr, >1 yr)
    cycles_df, qb_smooth = detect_macro_baseflow_cycles(sep_df, baseflow_col="Q_Base_Eckhardt")
    cycles_df.to_csv(tables_directory / "macro_baseflow_cycles.csv", index=False, encoding="utf-8-sig")

    # 4. Multi-Year BFAST + BEAST-BMA (Monthly Streamflow, Baseflow, BFI%, AND Monthly Alpha!)
    has_witt = "Q_Base_RecCurve_Linear" in valid_daily.columns
    agg_dict = {
        "Q_Mean": ("Streamflow", "mean"),
        "Q_Base_Mean": ("Q_Base_Eckhardt", "mean"),
        "Q_Sum": ("Streamflow", "sum"),
        "Q_Base_Sum": ("Q_Base_Eckhardt", "sum"),
        "Obs_Days": ("Streamflow", "count"),
    }
    if has_witt:
        agg_dict["Q_Witt_Mean"] = ("Q_Base_RecCurve_Linear", "mean")
        agg_dict["Q_Witt_Sum"] = ("Q_Base_RecCurve_Linear", "sum")

    monthly = valid_daily.set_index("Date").resample("MS").agg(**agg_dict).reset_index()
    mask_cols = [c for c in ("Q_Mean", "Q_Base_Mean", "Q_Sum", "Q_Base_Sum", "Q_Witt_Mean", "Q_Witt_Sum") if c in monthly.columns]
    monthly.loc[monthly["Obs_Days"] < 15, mask_cols] = np.nan
    monthly["BFI_%"] = np.where(monthly["Q_Sum"] > 0, 100.0 * monthly["Q_Base_Sum"] / monthly["Q_Sum"], np.nan)
    if has_witt:
        monthly["BFI_RecCurve_Linear_%"] = np.where(monthly["Q_Sum"] > 0, 100.0 * monthly["Q_Witt_Sum"] / monthly["Q_Sum"], np.nan)

    # Monthly ETS recession alpha (P25 groundwater alpha & median alpha; consistent with Stage 5 Roques et al. 2017 ETS)
    min_pm = ANALYSIS_CONFIG.monthly_ets_min_pairs_per_month
    if not ets_monthly_pairs.empty:
        m_alpha = (
            ets_monthly_pairs.set_index("Date")
            .resample("MS")["Alpha_Step"]
            .agg(
                Alpha_ETS_Monthly_Pairs="count",
                Alpha_GW_Monthly=lambda s: float(np.percentile(s, 25)) if len(s) >= min_pm else np.nan,
                Alpha_Median_Monthly=lambda s: float(np.median(s)) if len(s) >= min_pm else np.nan,
            )
            .reset_index()
        )
        monthly = monthly.merge(m_alpha, on="Date", how="left")
        monthly["Alpha_ETS_Monthly_Pairs"] = monthly["Alpha_ETS_Monthly_Pairs"].fillna(0).astype(int)
    else:
        monthly["Alpha_ETS_Monthly_Pairs"] = 0
        monthly["Alpha_GW_Monthly"] = np.nan
        monthly["Alpha_Median_Monthly"] = np.nan

    use_log_flow = CYCLE_BFAST_CONFIG.bfast_log_transform_flow
    bfast_specs = [
        ("Streamflow", "Q_Mean", f"Streamflow ({DISCHARGE_UNIT})", "BFAST_Streamflow.png", use_log_flow),
        ("Baseflow", "Q_Base_Mean", f"Eckhardt Baseflow ({DISCHARGE_UNIT})", "BFAST_Baseflow.png", use_log_flow),
        ("BFI_%", "BFI_%", "Eckhardt BFI (%)", "BFAST_BFI.png", False),
    ]
    if has_witt:
        bfast_specs.extend([
            ("Baseflow_RecCurve_Linear", "Q_Witt_Mean", f"Linear RecCurve Baseflow ({DISCHARGE_UNIT})", "BFAST_Baseflow_RecCurve.png", use_log_flow),
            ("BFI_RecCurve_Linear_%", "BFI_RecCurve_Linear_%", "Linear RecCurve BFI (%)", "BFAST_BFI_RecCurve.png", False),
        ])
    bfast_specs.extend([
        ("Alpha_GW_Monthly", "Alpha_GW_Monthly", "Monthly Groundwater α (P25, 1/d)", "BFAST_Alpha.png", True),
        ("Alpha_Median_Monthly", "Alpha_Median_Monthly", "Monthly Median α (1/d)", "BFAST_Alpha_Median.png", True),
    ])
    bfast_summary_rows, bfast_segment_rows = [], []
    comp_df = pd.DataFrame({"Date": monthly["Date"], "Alpha_ETS_Monthly_Pairs": monthly["Alpha_ETS_Monthly_Pairs"]})
    bfast_outputs = {}

    for label, col, ylabel, fig_name, do_log in bfast_specs:
        res = run_bfast(
            monthly["Date"],
            monthly[col].to_numpy(dtype=float),
            series_name=label,
            min_years=bfast_min_years,
            log_transform=do_log,
        )
        bfast_outputs[label] = res
        bfast_summary_rows.append({
            k: v for k, v in res.items()
            if k not in ("trend", "seasonal", "remainder", "trend_bps", "seas_bps", "trend_segments", "bma_p_cp", "bma_p_cp_window")
        })
        bfast_segment_rows.extend(res["trend_segments"])
        comp_df[f"{label}_Observed"] = monthly[col].to_numpy(dtype=float)
        comp_df[f"{label}_Trend"] = res["trend"]
        comp_df[f"{label}_Seasonal"] = res["seasonal"]
        comp_df[f"{label}_Remainder"] = res["remainder"]
        comp_df[f"{label}_BIC_MA_CP_Weight"] = res.get("bma_p_cp", np.nan)
        comp_df[f"{label}_BIC_MA_CP_Weight_pm3m"] = res.get("bma_p_cp_window", np.nan)
        plot_bfast_decomposition(monthly["Date"], monthly[col].to_numpy(dtype=float), res, river_name, ylabel, fig_name, monthly_bfast_dir)

    pd.DataFrame(bfast_summary_rows).to_csv(tables_directory / "bfast_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bfast_segment_rows).to_csv(tables_directory / "bfast_trend_segments.csv", index=False, encoding="utf-8-sig")
    comp_df.to_csv(tables_directory / "bfast_monthly_components.csv", index=False, encoding="utf-8-sig")

    # 5. Figures
    yearly_alpha_path = tables_directory / "yearly_alpha_summary.csv"
    yearly_alpha_df = pd.read_csv(yearly_alpha_path) if yearly_alpha_path.exists() else pd.DataFrame()

    plot_water_year_drawdowns(wy_df, drawdown_series, wy_seg_details, yearly_alpha_df, wy_start_month, river_name, wy_diag_dir)
    plot_within_year_breakpoints_timeline(wy_bp_df, wy_start_month, river_name, wy_diag_dir)
    plot_yearly_baseflow_comparison(valid_daily, wy_df, wy_start_month, river_name, wy_diag_dir)
    wy_bfast_map = run_and_plot_water_year_bfast(wy_df, river_name, tables_directory, wy_diag_dir, export_pdf=export_pdf)
    # Note: Baseflow_Cycles_Overview.png superseded by Figures/02_Recession_Cycles/01_Recession_Cycles.png (v17 parity)

    wy_figs_created, wy_curves_plotted = (0, 0)
    if plot_wy_recessions:
        wy_figs_created, wy_curves_plotted = plot_water_year_recession_composites(
            sep_df=sep_df,
            tables_directory=tables_directory,
            figures_directory=wy_diag_dir,
            wy_start_month=wy_start_month,
            wy_df=wy_df,
            drawdown_series=drawdown_series,
            river_name=river_name,
            export_pdf=export_pdf,
        )

    # Summaries
    n_wy = len(wy_df)
    med_wy_dd = float(wy_df["Drawdown_Days"].median()) if n_wy else np.nan
    med_wy_alpha = float(wy_df["Alpha_WY_Drawdown"].median()) if n_wy else np.nan
    med_wy_r2 = float(wy_df["R2_WY_Drawdown"].median()) if n_wy else np.nan
    mean_sr = float(wy_df["Wet_Dry_Season_Ratio_SR"].mean()) if n_wy else np.nan

    sf_res = bfast_outputs.get("Streamflow", {})
    bf_res = bfast_outputs["Baseflow"]
    bfi_res = bfast_outputs["BFI_%"]
    bfi_rc_res = bfast_outputs.get("BFI_RecCurve_Linear_%", {})
    alpha_bf_res = bfast_outputs.get("Alpha_GW_Monthly", {})
    alpha_med_res = bfast_outputs.get("Alpha_Median_Monthly", {})

    print(
        f"✔ Water-Year cycles [{wy_source}]: {n_wy} complete WYs "
        f"(median drawdown={med_wy_dd:.0f}d, median α_WY={med_wy_alpha:.5f}/d, median R²={med_wy_r2:.3f}) | "
        f"BFAST (min_seg={bfast_min_years}yr) Baseflow breaks=[{bf_res['Trend_Breakpoints'] or 'None'}], "
        f"BFI breaks=[{bfi_res['Trend_Breakpoints'] or 'None'}], "
        f"Alpha_GW breaks=[{alpha_bf_res.get('Trend_Breakpoints') or 'None'}] (BIC-MA W={alpha_bf_res.get('BIC_MA_Weight_Any_Break', 0):.2f})"
    )

    return {
        "River": river_name,
        "Water_Year_Start_Month": wy_start_month,
        "Water_Year_Source": wy_source,
        "Complete_Water_Years": n_wy,
        "Median_WY_Drawdown_Days": med_wy_dd,
        "Median_WY_Alpha": med_wy_alpha,
        "Median_WY_R2": med_wy_r2,
        "Median_WY_RawEnv_Alpha": float(wy_df["Alpha_WY_RawEnvelope"].median()) if (not wy_df.empty and "Alpha_WY_RawEnvelope" in wy_df.columns) else np.nan,
        "Median_WY_RawEnv_R2": float(wy_df["R2_WY_RawEnvelope"].median()) if (not wy_df.empty and "R2_WY_RawEnvelope" in wy_df.columns) else np.nan,
        "Macro_Baseflow_Cycles": len(cycles_df),
        "Median_Macro_Cycle_Days": float(cycles_df["Cycle_Days"].median()) if not cycles_df.empty else np.nan,
        "Max_Macro_Cycle_Days": float(cycles_df["Cycle_Days"].max()) if not cycles_df.empty else np.nan,
        "BFAST_Min_Segment_Years": bfast_min_years,
        "BFAST_Baseflow_Breakpoints": bf_res["Trend_Breakpoints"],
        "BFAST_Baseflow_Trend_p": bf_res["Trend_p_value"],
        "BFAST_BFI_Breakpoints": bfi_res["Trend_Breakpoints"],
        "BFAST_BFI_Trend_p": bfi_res["Trend_p_value"],
        "BFAST_RecCurve_Breakpoints": bfast_outputs["Baseflow_RecCurve_Linear"]["Trend_Breakpoints"] if "Baseflow_RecCurve_Linear" in bfast_outputs else "",
        "BFAST_RecCurve_BIC_MA_Wt": bfast_outputs["Baseflow_RecCurve_Linear"].get("BIC_MA_Weight_Any_Break", np.nan) if "Baseflow_RecCurve_Linear" in bfast_outputs else np.nan,
        "BFAST_Baseflow_BIC_MA_Wt": bf_res.get("BIC_MA_Weight_Any_Break", np.nan),
        "BFAST_Alpha_Breakpoints": alpha_bf_res.get("Trend_Breakpoints", ""),
        "BFAST_Alpha_Status": alpha_bf_res.get("Break_Decision_Status", ""),
        "BFAST_Alpha_BIC_MA_Wt": alpha_bf_res.get("BIC_MA_Weight_Any_Break", np.nan),
        "BFAST_Alpha_MK_Trend": alpha_bf_res.get("MK_Trend_Direction", ""),
        "BFAST_Streamflow_Breakpoints": sf_res.get("Trend_Breakpoints", ""),
        "BFAST_Streamflow_BIC_MA_Wt": sf_res.get("BIC_MA_Weight_Any_Break", np.nan),
        "BFAST_Alpha_Median_Breakpoints": alpha_med_res.get("Trend_Breakpoints", ""),
        "BFAST_Alpha_Median_Status": alpha_med_res.get("Break_Decision_Status", ""),
        "BFAST_Alpha_Median_BIC_MA_Wt": alpha_med_res.get("BIC_MA_Weight_Any_Break", np.nan),
        "BFAST_Alpha_Median_MK_Trend": alpha_med_res.get("MK_Trend_Direction", ""),
        "BFAST_BFI_RecCurve_MK_Trend": bfi_rc_res.get("MK_Trend_Direction", ""),
        "BFAST_BFI_RecCurve_Logit_MK_p": bfi_rc_res.get("Logit_MK_p_value", np.nan),
        "Median_WY_R2_Nonlinear": float(wy_df["R2_WY_Nonlinear"].median()) if (not wy_df.empty and "R2_WY_Nonlinear" in wy_df.columns) else np.nan,
        "Median_WY_Wittenberg_b": float(wy_df["Wittenberg_b_WY"].median()) if (not wy_df.empty and "Wittenberg_b_WY" in wy_df.columns) else np.nan,
        "Median_WY_ETS_Alpha_GW": float(wy_df["WY_ETS_Alpha_GW"].median()) if (not wy_df.empty and "WY_ETS_Alpha_GW" in wy_df.columns) else np.nan,
        "WY_BFAST_Alpha_ETS_Breaks": wy_bfast_map.get("WY_ETS_Alpha_GW", {}).get("Trend_Breakpoints", ""),
        "WY_BFAST_Alpha_ETS_LvlStep": wy_bfast_map.get("WY_ETS_Alpha_GW", {}).get("LevelShift_Breakpoints", ""),
        "WY_BFAST_Alpha_ETS_MK_Trend": wy_bfast_map.get("WY_ETS_Alpha_GW", {}).get("MK_Trend_Direction", ""),
        "WY_BFAST_BFI_Eck_Breaks": wy_bfast_map.get("WY_BFI_%", {}).get("Trend_Breakpoints", ""),
        "WY_BFAST_BFI_Eck_MK_Trend": wy_bfast_map.get("WY_BFI_%", {}).get("MK_Trend_Direction", ""),
        "WY_BFAST_Baseflow_Eck_MK_Trend": wy_bfast_map.get("WY_Mean_Baseflow", {}).get("MK_Trend_Direction", ""),
        "Median_WY_BFI_RecCurve_%": float(wy_df["WY_BFI_RecCurve_Linear_%"].median()) if (not wy_df.empty and "WY_BFI_RecCurve_Linear_%" in wy_df.columns) else np.nan,
        "Mean_Wet_Dry_Season_Ratio": mean_sr,
        "Water_Year_Recession_Figures": wy_figs_created,
        "Water_Year_Curves_Plotted": wy_curves_plotted,
    }
