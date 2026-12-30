"""
Stage 7B (NEW in v15.2): Continuous Hydrological Recession-Cycle Analysis,
Cycle-Scale Master Recession Curves (MRC), & Irregular-Time Cycle BFAST.

Operates directly on boundary-free hydrological cycles (Start Peak -> Trough -> Next Peak)
detected in Stage 7 (`macro_baseflow_cycles.csv`), avoiding fixed Oct 1 - Sep 30 Water-Year
truncation of late-summer droughts or bimodal winter/spring merging:

1. Cycle-Level Recession Rates (4 Complementary Estimators) & 7-Method BF%:
   - Macro Eckhardt baseflow drawdown exponential fit (alpha, t1/2, R2, RMSE, NSE)
   - Nonlinear Wittenberg seasonal drawdown fit (b, R2, RMSE)
   - Non-circular Raw-Streamflow Lower-Envelope fit (5-d / 10-d bin minima)
   - Non-circular Raw-Streamflow ETS P25 groundwater alpha_GW & Median alpha within each cycle
   - Full-cycle and drawdown-limb Baseflow Index (BF%) across all 7 separation methods
   - Cycle-level hydropeaking/flashiness attribution metrics (WE drop %, low-flow RBI)
2. Cycle-Scale Master Recession Curves (MRC):
   - Season-stratified Matching-Strip Time-Based MRC (All Good, Spring-Summer, Autumn-Winter)
     with 2,000-iteration cycle-block bootstrap and Efron Bias-Corrected (BC) 90% CIs
   - Non-circular Cycle-Drawdown ETS Percentile-Family MRC (P10-P90 + nonlinear Wittenberg b)
3. Irregular-Time Cycle BFAST (Verbesselt et al., 2010, 2012):
   - Models irregular cycle series Y_i = T(t_i) + S(DOY_i) + e_i with continuous decimal-year
     piecewise trend T(t_i), exact Day-of-Year harmonic seasonality S(DOY_i), AR(1) Sieve-
     Bootstrap Sup-F test, DP-BIC-MA changepoint weights, supplementary intercept-only
     Level-Shift BFAST & Pettitt test, and deseasonalized Hamed-Rao Mann-Kendall trend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from scipy import stats
from scipy.optimize import curve_fit

from .alpha_estimation import compute_error_metrics
from .bfast_and_cycles import (
    _beast_bma_breakpoints_dp,
    _estimate_split_ar1,
    _ljung_box_p,
    _ols_sse,
    _sup_f_test,
    mann_kendall_theil_sen,
)
from .config import (
    ANALYSIS_CONFIG,
    BASEFLOW_CONFIG,
    CYCLE_BFAST_CONFIG,
    CYCLE_RECESSION_CONFIG,
    INPUT_CONFIG,
    PLOTTING_CONFIG,
)
from .mrc_analysis import (
    _bias_corrected_ci,
    _fit_quantile_envelope,
    extract_full_record_ets_pairs_dated,
    fit_matching_strip_mrc,
    integrate_power_law_mrc,
)


FIGURE_DPI = PLOTTING_CONFIG.figure_dpi
CYCLE_DPI = PLOTTING_CONFIG.cycle_dpi
DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit
EPSILON = BASEFLOW_CONFIG.discharge_epsilon


def _safe_legend(ax, *args, **kwargs) -> None:
    if args:
        if len(args[0]) > 0:
            ax.legend(*args, **kwargs)
    else:
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(**kwargs)


def _pettitt_test(values: np.ndarray) -> tuple[int, float, float]:
    """Non-parametric Pettitt (1979) single-changepoint test on finite values."""
    x = np.asarray(values, dtype=float)
    mask = np.isfinite(x)
    idx_orig = np.where(mask)[0]
    xv = x[mask]
    n = len(xv)
    if n < 8:
        return -1, np.nan, np.nan
    U = np.array([float(np.sum(np.sign(xv[:t + 1, None] - xv[None, t + 1:]))) for t in range(n - 1)], dtype=float)
    k_rel = int(np.argmax(np.abs(U)))
    K = float(np.abs(U[k_rel]))
    p_val = float(min(1.0, 2.0 * np.exp((-6.0 * (K ** 2)) / (float(n ** 3) + float(n ** 2)))))
    return int(idx_orig[k_rel]), K, p_val


def _wittenberg_curve(t_arr: np.ndarray, q0_p: float, a_p: float, b_p: float) -> np.ndarray:
    if abs(b_p - 1.0) < 1e-4:
        return q0_p * np.exp(-a_p * t_arr)
    inner = np.maximum((q0_p ** (1.0 - b_p)) + (b_p - 1.0) * a_p * t_arr, 1e-18)
    return np.power(inner, 1.0 / (1.0 - b_p))


def _fit_cycle_wittenberg(
    t_dd: np.ndarray,
    qb_dd: np.ndarray,
    alpha_init: float,
    log_q0_init: float | None = None,
) -> tuple[float, float, float, float, np.ndarray | None]:
    """Fit nonlinear Wittenberg drawdown curve directly in LOG-DISCHARGE space (guarantees R2_Nonlinear >= R2_Exp)."""
    valid = np.isfinite(qb_dd) & (qb_dd > 0) & np.isfinite(t_dd)
    if int(valid.sum()) < 6:
        return np.nan, np.nan, np.nan, np.nan, None
    t_v = t_dd[valid]
    q_v = qb_dd[valid]
    lq_v = np.log(np.clip(q_v, EPSILON, None))
    ss_tot = float(np.sum((lq_v - np.mean(lq_v)) ** 2))
    if ss_tot <= 1e-15:
        return np.nan, np.nan, np.nan, np.nan, None

    a_exp = max(float(alpha_init), 1e-6)
    lq0_exp = float(log_q0_init) if (log_q0_init is not None and np.isfinite(log_q0_init)) else float(np.log(max(q_v[0], EPSILON)))
    best_sse = float(np.sum((lq_v - (lq0_exp - a_exp * t_v)) ** 2))
    best_params = (lq0_exp, float(np.log(a_exp)), 1.0)

    def _log_witt(t_arr: np.ndarray, lq0_p: float, log_a_p: float, b_p: float) -> np.ndarray:
        a_p = np.exp(log_a_p)
        if abs(b_p - 1.0) < 1e-4:
            return lq0_p - a_p * t_arr
        u0 = np.exp(np.clip((1.0 - b_p) * lq0_p, -60.0, 60.0))
        inner = np.maximum(u0 + (b_p - 1.0) * a_p * t_arr, 1e-30)
        return np.log(inner) / (1.0 - b_p)

    q_med = float(np.median(q_v))
    for b0 in (0.95, 1.05, 1.35, 1.70):
        a0 = max(a_exp / max(q_med ** (b0 - 1.0), 1e-9), 1e-8)
        lo = [lq0_exp - 1.5, -22.0, 0.50]
        hi = [lq0_exp + 1.5, 4.0, 2.50]
        p0 = [lq0_exp, float(np.clip(np.log(a0), lo[1] + 0.1, hi[1] - 0.1)), b0]
        try:
            popt, _ = curve_fit(_log_witt, t_v, lq_v, p0=p0, bounds=(lo, hi), maxfev=3000)
            lq_hat = _log_witt(t_v, *popt)
            if np.all(np.isfinite(lq_hat)):
                sse_cand = float(np.sum((lq_v - lq_hat) ** 2))
                if sse_cand < best_sse - 1e-12:
                    best_sse = sse_cand
                    best_params = (float(popt[0]), float(popt[1]), float(popt[2]))
        except Exception:
            pass

    q_full = np.exp(np.clip(_log_witt(t_dd, *best_params), -20.0, 25.0))
    q_sim = np.exp(np.clip(_log_witt(t_v, *best_params), -20.0, 25.0))
    r2_nl = float(1.0 - best_sse / ss_tot)
    rmse_nl = compute_error_metrics(q_v, q_sim)["RMSE"]
    return float(np.exp(best_params[1])), float(best_params[2]), r2_nl, rmse_nl, q_full


def _bootstrap_cycle_matching_strip(
    segments: list[np.ndarray],
    n_boot: int = CYCLE_RECESSION_CONFIG.cycle_bootstrap_iterations,
    seed: int = ANALYSIS_CONFIG.random_seed,
) -> np.ndarray:
    m = len(segments)
    if m < 2:
        return np.array([], dtype=float)
    seg_num = np.empty(m, dtype=float)
    seg_den = np.empty(m, dtype=float)
    for k, q in enumerate(segments):
        t = np.arange(len(q), dtype=float)
        lq = np.log(np.clip(q, EPSILON, None))
        dt, dlq = t - np.mean(t), lq - np.mean(lq)
        seg_num[k] = float(np.sum(dt * dlq))
        seg_den[k] = float(np.sum(dt ** 2))
    rng = np.random.default_rng(seed)
    boots = np.full(n_boot, np.nan, dtype=float)
    for b in range(n_boot):
        ch = rng.integers(0, m, size=m)
        den = float(np.sum(seg_den[ch]))
        if den > 1e-12:
            a = float(-np.sum(seg_num[ch]) / den)
            if np.isfinite(a) and a > 0:
                boots[b] = a
    return boots[np.isfinite(boots)]


def _bootstrap_ets_cycle_blocks(
    cycle_pair_blocks: list[tuple[np.ndarray, np.ndarray]],
    quantile: float = 0.25,
    n_bins: int = CYCLE_RECESSION_CONFIG.ets_n_bins,
    min_bin_count: int = CYCLE_RECESSION_CONFIG.ets_min_bin_count,
    n_boot: int = CYCLE_RECESSION_CONFIG.cycle_bootstrap_iterations,
    seed: int = 143,
) -> np.ndarray:
    """Cycle-block bootstrap of non-circular ETS lower-envelope alpha_GW using the exact binned envelope estimator."""
    valid_blocks = [(q, dq) for (q, dq) in cycle_pair_blocks if len(q) > 0]
    n = len(valid_blocks)
    if n < 3:
        return np.array([], dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        q_pool = np.concatenate([valid_blocks[int(i)][0] for i in idx])
        dq_pool = np.concatenate([valid_blocks[int(i)][1] for i in idx])
        if len(q_pool) >= 15:
            ap, _, _, _, _, _ = _fit_quantile_envelope(
                q_pool, dq_pool, quantile=quantile, n_bins=n_bins, min_bin_count=min_bin_count
            )
            boots[k] = float(ap) if (np.isfinite(ap) and ap > 0) else np.nan
        else:
            boots[k] = np.nan
    return boots[np.isfinite(boots)]


def run_irregular_cycle_bfast(
    cycle_ids: pd.Series,
    dec_years: np.ndarray,
    doy: np.ndarray,
    dates: pd.Series,
    values: np.ndarray,
    series_name: str,
    log_transform: bool = False,
    min_seg_fraction: float = CYCLE_RECESSION_CONFIG.bfast_min_segment_fraction,
    min_seg_floor: int = CYCLE_RECESSION_CONFIG.bfast_min_segment_cycles,
    max_breaks: int = CYCLE_RECESSION_CONFIG.bfast_max_breakpoints,
    alpha_sig: float = CYCLE_RECESSION_CONFIG.bfast_alpha_significance,
    max_iter: int = CYCLE_RECESSION_CONFIG.bfast_max_iterations,
    n_boot: int = CYCLE_RECESSION_CONFIG.bfast_supf_bootstrap_iterations,
    seed: int = ANALYSIS_CONFIG.random_seed,
) -> dict:
    """
    Irregular-Timestamp BFAST for Hydrological Cycles (Verbesselt et al., 2010, 2012):
    Decomposes Y_i = T(t_i) + S(DOY_i) + e_i with continuous decimal year t_i,
    exact start Day-of-Year harmonic seasonality, AR(1) Sieve-Bootstrap Sup-F,
    DP-BIC-MA changepoint weights, plus supplementary Level-Shift BFAST & Pettitt test.
    """
    raw_y = np.asarray(values, dtype=float)
    if log_transform:
        y = np.where(np.isfinite(raw_y) & (raw_y > 0), np.log(np.clip(raw_y, EPSILON, None)), np.nan)
    else:
        y = raw_y.copy()
    n = len(y)
    n_valid = int(np.isfinite(y).sum())
    min_seg = max(min_seg_floor, int(np.ceil(min_seg_fraction * n)))

    if n < 2 * min_seg or n_valid < 2 * min_seg:
        return {
            "Series": series_name,
            "Transform": "log" if log_transform else "linear",
            "Status": "Insufficient_Cycles",
            "Cycles_Valid": n_valid,
            "Cycles_Total": n,
            "Min_Segment_Cycles": min_seg,
            "Trend_Breakpoint_Count": 0,
            "Trend_Breakpoints": "",
            "Trend_SupF": np.nan,
            "Trend_p_value": np.nan,
            "Break_Decision_Status": "Insufficient_Cycles",
            "BIC_MA_Weight_Any_Break": 0.0,
            "BIC_MA_Expected_Breaks": 0.0,
            "LevelShift_SupF": np.nan,
            "LevelShift_p_value": np.nan,
            "LevelShift_BIC_MA_W_Any": 0.0,
            "LevelShift_Breakpoints": "",
            "Pettitt_Cycle": "",
            "Pettitt_p_value": np.nan,
            "Seasonal_SupF": np.nan,
            "Seasonal_p_value": np.nan,
            "Residual_AR1": np.nan,
            "LjungBox_p_lag6": np.nan,
            "MK_Tau_Deseas": np.nan,
            "MK_p_Deseas": np.nan,
            "Sen_Slope_Per_Decade": np.nan,
            "MK_Trend_Direction": "Insufficient_Data",
            "y": y, "y_deseas": y, "trend": np.full(n, np.nan), "seasonal": np.full(n, np.nan),
            "remainder": np.full(n, np.nan), "trend_bps": [], "lvl_bps": [], "lvl_trend": np.full(n, np.nan), "p_cp_win_slope": np.zeros(n),
            "p_cp_win_level": np.zeros(n), "segments": [],
        }

    t = np.asarray(dec_years, dtype=float) - float(dec_years[0])
    ang = 2.0 * np.pi * np.asarray(doy, dtype=float) / 365.25
    X_trend = np.column_stack([np.ones(n), t])
    X_seas = np.column_stack([np.sin(ang), np.cos(ang)])

    _, b0 = _ols_sse(X_trend, y)
    T_hat = X_trend @ b0
    _, g0 = _ols_sse(X_seas, y - T_hat)
    S_hat = X_seas @ g0

    trend_bps: list[int] = []
    seas_bps: list[int] = []
    f_t = p_t = f_s = p_s = np.nan
    bma_t = {"map_bps": [], "prob_any_break": 0.0, "expected_breaks": 0.0, "p_cp": np.zeros(n), "p_cp_window": np.zeros(n), "n_eff": float(n_valid)}
    phi_t = 0.0
    trend_segs: list[dict] = []

    for _ in range(max_iter):
        prev_t, prev_s = list(trend_bps), list(seas_bps)
        y_deseas = y - S_hat
        f_t, p_t, bp1_t = _sup_f_test(X_trend, y_deseas, min_seg=min_seg, n_boot=n_boot, seed=seed)
        phi_t = _estimate_split_ar1(X_trend, y_deseas, bp1_t)
        bma_t = _beast_bma_breakpoints_dp(X_trend, y_deseas, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_t)
        trend_bps = bma_t["map_bps"] if p_t < alpha_sig else []

        bounds_t = [0] + trend_bps + [n]
        T_hat = np.empty(n, dtype=float)
        trend_segs = []
        for si in range(len(bounds_t) - 1):
            s0, s1 = bounds_t[si], bounds_t[si + 1]
            _, beta = _ols_sse(X_trend[s0:s1], y_deseas[s0:s1])
            T_hat[s0:s1] = X_trend[s0:s1] @ beta
            step_ch = float(T_hat[s0] - T_hat[s0 - 1]) if s0 > 0 else np.nan
            trend_segs.append({
                "Series": series_name,
                "Segment": si + 1,
                "Start_Cycle_ID": str(cycle_ids.iloc[s0]),
                "End_Cycle_ID": str(cycle_ids.iloc[s1 - 1]),
                "Start_Date": dates.iloc[s0].strftime("%Y-%m"),
                "End_Date": dates.iloc[s1 - 1].strftime("%Y-%m"),
                "Cycles": int(s1 - s0),
                "Observed_Cycles": int(np.isfinite(y[s0:s1]).sum()),
                "Start_Level": float(T_hat[s0]),
                "End_Level": float(T_hat[s1 - 1]),
                "Step_Change_At_Start": step_ch,
                "Slope_Per_Year": float(beta[1]),
                "Slope_Per_Decade": float(beta[1] * 10.0),
            })

        y_detrend = y - T_hat
        f_s, p_s, bp1_s = _sup_f_test(X_seas, y_detrend, min_seg=min_seg, n_boot=n_boot, seed=seed)
        phi_s = _estimate_split_ar1(X_seas, y_detrend, bp1_s)
        bma_s = _beast_bma_breakpoints_dp(X_seas, y_detrend, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_s)
        seas_bps = bma_s["map_bps"] if p_s < alpha_sig else []

        bounds_s = [0] + seas_bps + [n]
        S_hat = np.empty(n, dtype=float)
        for si in range(len(bounds_s) - 1):
            s0, s1 = bounds_s[si], bounds_s[si + 1]
            _, gamma = _ols_sse(X_seas[s0:s1], y_detrend[s0:s1])
            S_hat[s0:s1] = X_seas[s0:s1] @ gamma

        if trend_bps == prev_t and seas_bps == prev_s:
            break

    y_deseas_final = y - S_hat
    rem = y - T_hat - S_hat
    rem_acf1, lb_p6 = _ljung_box_p(rem, max_lag=6)

    # Supplementary intercept-only Level-Shift BFAST & Pettitt test on deseasonalized cycles
    X_lvl = np.ones((n, 1), dtype=float)
    f_l, p_l, bp1_l = _sup_f_test(X_lvl, y_deseas_final, min_seg=min_seg, n_boot=n_boot, seed=seed)
    phi_l = _estimate_split_ar1(X_lvl, y_deseas_final, bp1_l)
    bma_l = _beast_bma_breakpoints_dp(X_lvl, y_deseas_final, min_seg=min_seg, max_breaks=max_breaks, phi_ar=phi_l)
    lvl_bps = bma_l["map_bps"] if p_l < alpha_sig else []
    bounds_l = [0] + lvl_bps + [n]
    lvl_trend = np.full(n, np.nan, dtype=float)
    for si_l in range(len(bounds_l) - 1):
        s0_l, s1_l = bounds_l[si_l], bounds_l[si_l + 1]
        sub_l = y_deseas_final[s0_l:s1_l]
        if np.any(np.isfinite(sub_l)):
            lvl_trend[s0_l:s1_l] = float(np.nanmean(sub_l))
    pet_idx, _, pet_p = _pettitt_test(y_deseas_final)
    pet_label = f"{cycle_ids.iloc[pet_idx]} ({dates.iloc[pet_idx].strftime('%Y-%m')})" if pet_idx >= 0 else ""

    span_dec = max((float(dec_years[-1]) - float(dec_years[0])) / 10.0, 0.1)
    mk = mann_kendall_theil_sen(y_deseas_final, steps_per_decade=(n - 1) / span_dec)

    bp_str = "; ".join(f"{cycle_ids.iloc[i]} ({dates.iloc[i].strftime('%Y-%m')})" for i in trend_bps)
    lvl_bp_str = "; ".join(f"{cycle_ids.iloc[i]} ({dates.iloc[i].strftime('%Y-%m')})" for i in lvl_bps)

    return {
        "Series": series_name,
        "Transform": "log" if log_transform else "linear",
        "Status": "Success",
        "Cycles_Valid": n_valid,
        "Cycles_Total": n,
        "Min_Segment_Cycles": min_seg,
        "Trend_Breakpoint_Count": len(trend_bps),
        "Trend_Breakpoints": bp_str,
        "Trend_SupF": float(f_t),
        "Trend_p_value": float(p_t),
        "Break_Decision_Status": (
            "Significant_Break_Confirmed" if (p_t < alpha_sig and len(trend_bps) > 0)
            else ("SupF_Sig_BIC_Prefers_ZeroBreaks" if (p_t < alpha_sig and len(trend_bps) == 0)
                  else "No_Significant_Break (SupF_NS)")
        ),
        "BIC_MA_Weight_Any_Break": float(bma_t["prob_any_break"]),
        "BIC_MA_Expected_Breaks": float(bma_t["expected_breaks"]),
        "LevelShift_SupF": float(f_l),
        "LevelShift_p_value": float(p_l),
        "LevelShift_BIC_MA_W_Any": float(bma_l["prob_any_break"]),
        "LevelShift_Breakpoints": lvl_bp_str,
        "Pettitt_Cycle": pet_label,
        "Pettitt_p_value": float(pet_p) if np.isfinite(pet_p) else np.nan,
        "Seasonal_SupF": float(f_s),
        "Seasonal_p_value": float(p_s),
        "Residual_AR1": float(rem_acf1) if np.isfinite(rem_acf1) else float(phi_t),
        "LjungBox_p_lag6": float(lb_p6) if np.isfinite(lb_p6) else np.nan,
        "MK_Tau_Deseas": mk["MK_Tau"],
        "MK_p_Deseas": mk["MK_p_value"],
        "Sen_Slope_Per_Decade": mk["Sen_Slope_Per_Decade"],
        "MK_Trend_Direction": mk["Trend_Direction"],
        "y": y,
        "y_deseas": y_deseas_final,
        "trend": T_hat,
        "seasonal": S_hat,
        "remainder": rem,
        "trend_bps": trend_bps,
        "lvl_bps": lvl_bps,
        "lvl_trend": lvl_trend,
        "p_cp_win_slope": bma_t["p_cp_window"],
        "p_cp_win_level": bma_l["p_cp_window"],
        "segments": trend_segs,
    }



def _plot_single_cycle(
    river_name: str,
    row: dict,
    cyc_df: pd.DataFrame,
    dd_df: pd.DataFrame,
    q_fit_exp: np.ndarray | None,
    q_fit_nl: np.ndarray | None,
    raw_env_dates,
    raw_env_fit: np.ndarray | None,
    output_dir: Path,
    export_pdf: bool = False,
) -> None:
    """Save one clean, uncluttered v17-style figure for a single hydrological recession cycle."""
    d_pk, d_tr, d_end = row["Start_Peak_Date"], row["Trough_Date"], row["End_Peak_Date"]
    fig, ax = plt.subplots(figsize=(9.5, 4.7))

    ax.plot(cyc_df["Date"], cyc_df["Streamflow"], color="0.72", lw=1.0, label="Daily streamflow", zorder=2)
    ax.fill_between(cyc_df["Date"], 0.0, cyc_df["Q_Base_Eckhardt"], color="teal", alpha=0.12, zorder=1)
    ax.plot(cyc_df["Date"], cyc_df["Q_Base_Eckhardt"], color="teal", lw=1.35, ls="-.", alpha=0.90, label="Eckhardt baseflow", zorder=3)
    ax.axvspan(d_pk, d_tr, color="#fff3cd", alpha=0.38, zorder=0, label="Drawdown limb (peak → trough)")
    ax.plot(dd_df["Date"], dd_df["Q_Base_Eckhardt"], color="navy", lw=2.3, label="Baseflow drawdown", zorder=4)

    if q_fit_exp is not None:
        ax.plot(
            dd_df["Date"], q_fit_exp, color="crimson", ls="--", lw=1.9,
            label=f"Exp fit (α={row['Alpha_Cycle_Eckhardt']:.4f}/d, R²={row['R2_Cycle_Eckhardt']:.2f})",
            zorder=5,
        )

    ax.scatter([d_pk], [row["Q_Base_Peak"]], color="crimson", marker="^", s=46, zorder=7)
    ax.scatter([d_tr], [row["Q_Base_Trough"]], color="darkgreen", marker="v", s=46, zorder=7)

    q_max_cyc = float(cyc_df["Streamflow"].max()) if not cyc_df.empty else 1.0
    y_cap = float(min(q_max_cyc * 1.15, max(row["Q_Base_Peak"] * 2.2, row["Q_Base_Peak"] * 1.25 + 1e-4)))
    if not np.isfinite(y_cap) or y_cap <= 0:
        y_cap = max(q_max_cyc * 1.15, 1.0)
    ax.set_ylim(0.0, y_cap)
    ax.set_xlim(cyc_df["Date"].min(), cyc_df["Date"].max())
    ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")
    ax.set_xlabel("Date")
    ax.set_title(
        f"{river_name} – {row['Cycle_ID']} ({row['Quality']} Fit)\n"
        f"{d_pk.strftime('%d %b %Y')} → {d_tr.strftime('%d %b %Y')} → {d_end.strftime('%d %b %Y')} "
        f"({row['Drawdown_Days']} d drawdown / {row['Cycle_Days']} d total)",
        fontsize=10.5, fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))

    a_ets = row["Alpha_Cycle_ETS_GW"]
    hl_ets = float(np.log(2.0) / a_ets) if (np.isfinite(a_ets) and a_ets > 0) else np.nan
    a_ets_s = f"{a_ets:.4f}/d (t½={hl_ets:.1f} d)" if np.isfinite(a_ets) else "N/A"
    bf_m = row["Mean_Cycle_Baseflow_Eckhardt"]
    bf_str = f"{bf_m:.2f}" if bf_m < 1.0 else f"{bf_m:.1f}"
    box_txt = (
        f"Non-circular ETS α_GW = {a_ets_s}\n"
        f"Drawdown α = {row['Alpha_Cycle_Eckhardt']:.4f}/d (t½={row['HalfLife_Eckhardt_Days']:.1f} d, R²={row['R2_Cycle_Eckhardt']:.2f})\n"
        f"Eckhardt Baseflow = {bf_str} {DISCHARGE_UNIT} | Cycle BF% = {row['Cycle_BFI_Eckhardt_%']:.1f}%"
    )
    ax.text(
        0.015, 0.96, box_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.9,
        bbox={"facecolor": "white", "edgecolor": "0.55", "alpha": 0.94, "pad": 3.0}, zorder=8,
    )
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    fname_base = f"{row['Cycle_ID']}_{d_pk.strftime('%Y-%m-%d')}"
    fig.tight_layout()
    fig.savefig(output_dir / f"{fname_base}.png", dpi=CYCLE_DPI)
    if export_pdf:
        fig.savefig(output_dir / f"{fname_base}.pdf", dpi=300)
    plt.close(fig)


def _plot_cycles_overview_summary(
    daily: pd.DataFrame,
    cdf: pd.DataFrame,
    river_name: str,
    cycles_summary_dir: Path,
    export_pdf: bool = False,
) -> None:
    """Save 01_Recession_Cycles.png: full-record continuous cycles, peaks, troughs, and limb durations."""
    if daily.empty or cdf.empty:
        return
    smooth_w = CYCLE_BFAST_CONFIG.cycle_smoothing_days
    qb_sm = pd.Series(daily["Q_Base_Eckhardt"].to_numpy(dtype=float)).rolling(
        smooth_w, center=True, min_periods=max(5, smooth_w // 3)
    ).mean().to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    d_min, d_max = pd.to_datetime(daily["Date"]).min(), pd.to_datetime(daily["Date"]).max()

    ax0 = axes[0]
    ax0.plot(daily["Date"], daily["Q_Base_Eckhardt"], color="0.72", lw=0.8, label="Daily Eckhardt baseflow")
    ax0.plot(daily["Date"], qb_sm, color="navy", lw=1.4, label=f"{smooth_w}-day smoothed baseflow")
    colors = ("#dbe9f6", "#e8f4ea")
    for idx, row in cdf.iterrows():
        ax0.axvspan(row["Start_Peak_Date"], row["End_Peak_Date"], color=colors[idx % 2], alpha=0.45, zorder=0)
    ax0.scatter(cdf["Start_Peak_Date"], cdf["Q_Base_Peak"], color="crimson", marker="^", s=34, zorder=4, label="Cycle peak")
    ax0.scatter(cdf["Trough_Date"], cdf["Q_Base_Trough"], color="darkgreen", marker="v", s=34, zorder=4, label="Cycle trough")
    ax0.set_xlim(d_min, d_max)
    ax0.set_ylabel(f"Baseflow Discharge ({DISCHARGE_UNIT})")
    ax0.set_title(
        f"{river_name} – Continuous Hydrological Recession Cycles (n = {len(cdf)} cycles, {int(cdf['Quality'].eq('Good').sum())} Good R²≥0.70)",
        fontsize=12.0, fontweight="bold",
    )
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.94)

    ax1 = axes[1]
    x_d = pd.to_datetime(cdf["Start_Peak_Date"])
    ax1.bar(x_d, cdf["Drawdown_Days"], width=55, color="steelblue", alpha=0.85, label="Drawdown limb (peak → trough)")
    ax1.bar(x_d, cdf["Recharge_Days"], bottom=cdf["Drawdown_Days"], width=55, color="lightcoral", alpha=0.72, label="Recharge limb (trough → next peak)")
    ax1.axhline(365, color="black", ls="--", lw=1.1, alpha=0.7, label="1-year reference (365 d)")
    ax1.set_xlim(d_min, d_max)
    ax1.set_xlabel("Cycle Start Peak Date")
    ax1.set_ylabel("Cycle Duration (days)")
    ax1.set_title("Cycle Duration: Drawdown vs. Recharge Limb Length", fontsize=10.5, pad=28)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), fontsize=8.5, ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(cycles_summary_dir / "01_Recession_Cycles.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig.savefig(cycles_summary_dir / "01_Recession_Cycles.pdf", dpi=300)
    plt.close(fig)


def _plot_cycle_gallery(
    cdf: pd.DataFrame,
    daily: pd.DataFrame,
    river_name: str,
    cycles_summary_dir: Path,
    export_pdf: bool = False,
) -> None:
    """Save 06_Cycles_Gallery_Representative.png: 6 representative clean v17-style cycles."""
    if cdf.empty or daily.empty:
        return
    good = cdf[cdf["Quality"].eq("Good")].copy()
    pool = good if len(good) >= 6 else cdf.copy()
    if pool.empty:
        return

    picks = []
    used = set()
    order = pool.sort_values("Start_Peak_Date").reset_index(drop=True)
    idxs = np.unique(np.linspace(0, len(order) - 1, min(6, len(order)), dtype=int))
    for i in idxs:
        r = order.iloc[int(i)]
        if r["Cycle_ID"] not in used:
            picks.append(r)
            used.add(r["Cycle_ID"])
    if not picks:
        return

    n_p = len(picks)
    ncols = 3
    nrows = int(np.ceil(n_p / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.4 * nrows), squeeze=False)
    flat = axes.ravel()

    for idx_p, row in enumerate(picks):
        ax = flat[idx_p]
        d0, d_tr, d1 = row["Start_Peak_Date"], row["Trough_Date"], row["End_Peak_Date"]
        sub_c = daily[(daily["Date"] >= d0) & (daily["Date"] <= d1)]
        sub_dd = daily[(daily["Date"] >= d0) & (daily["Date"] <= d_tr)]
        if sub_c.empty or sub_dd.empty:
            ax.axis("off")
            continue

        ax.plot(sub_c["Date"], sub_c["Streamflow"], color="0.72", lw=0.95, zorder=2)
        ax.fill_between(sub_c["Date"], 0.0, sub_c["Q_Base_Eckhardt"], color="teal", alpha=0.12, zorder=1)
        ax.plot(sub_c["Date"], sub_c["Q_Base_Eckhardt"], color="teal", lw=1.15, ls="-.", alpha=0.85, zorder=3)
        ax.axvspan(d0, d_tr, color="#fff3cd", alpha=0.38, zorder=0)
        ax.plot(sub_dd["Date"], sub_dd["Q_Base_Eckhardt"], color="navy", lw=2.0, zorder=4)

        t_dd = (sub_dd["Date"] - d0).dt.days.to_numpy(dtype=float)
        qb_dd = sub_dd["Q_Base_Eckhardt"].to_numpy(dtype=float)
        m = np.isfinite(qb_dd) & (qb_dd > EPSILON)
        if int(m.sum()) >= 10:
            slp, icp = np.polyfit(t_dd[m], np.log(qb_dd[m]), 1)
            if slp < -1e-6:
                ax.plot(sub_dd["Date"], np.exp(icp + slp * t_dd), color="crimson", ls="--", lw=1.7, zorder=5)

        q_max_s = float(sub_c["Streamflow"].max())
        y_cap = float(min(q_max_s * 1.15, max(row["Q_Base_Peak"] * 2.1, row["Q_Base_Peak"] * 1.25 + 1e-4)))
        ax.set_ylim(0.0, y_cap)
        ax.set_xlim(sub_c["Date"].min(), sub_c["Date"].max())
        ax.set_title(
            f"{row['Cycle_ID']} ({row['Quality']}) | {d0.strftime('%d %b %Y')} → {d_tr.strftime('%d %b %Y')} ({row['Drawdown_Days']} d DD / {row['Cycle_Days']} d)",
            fontsize=8.6, fontweight="bold",
        )
        if idx_p % ncols == 0:
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT})", fontsize=8.4)
        ax.grid(True, alpha=0.28)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.tick_params(axis="both", labelsize=7.5)

        ets_s = f"{row['Alpha_Cycle_ETS_GW']:.4f}/d" if np.isfinite(row["Alpha_Cycle_ETS_GW"]) else "N/A"
        txt = (
            f"α_ETS = {ets_s}\n"
            f"α_DD = {row['Alpha_Cycle_Eckhardt']:.4f}/d (R²={row['R2_Cycle_Eckhardt']:.2f})\n"
            f"Eckhardt BF% = {row['Cycle_BFI_Eckhardt_%']:.1f}%"
        )
        ax.text(
            0.97, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            bbox={"facecolor": "white", "edgecolor": "0.6", "alpha": 0.92, "pad": 2.2}, zorder=7,
        )

    for idx_u in range(n_p, len(flat)):
        flat[idx_u].axis("off")

    from matplotlib.patches import Patch
    handles = [
        Line2D([0], [0], color="0.72", lw=1.0, label="Daily streamflow"),
        Line2D([0], [0], color="teal", ls="-.", lw=1.2, label="Eckhardt baseflow"),
        Patch(facecolor="#fff3cd", alpha=0.55, edgecolor="none", label="Drawdown limb (peak→trough)"),
        Line2D([0], [0], color="navy", lw=2.0, label="Baseflow drawdown"),
        Line2D([0], [0], color="crimson", ls="--", lw=1.7, label="Exponential fit"),
    ]
    fig.suptitle(
        f"{river_name} – Representative Continuous Hydrological Recession Cycles (Unclipped Across Boundaries)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=8.2, frameon=True, framealpha=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    fig.savefig(cycles_summary_dir / "06_Cycles_Gallery_Representative.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig.savefig(cycles_summary_dir / "06_Cycles_Gallery_Representative.pdf", dpi=300)
    plt.close(fig)


def _draw_bfast_panel_pair(
    axL,
    axR,
    dates_c: pd.Series,
    res: dict,
    ylbl: str,
    title_l: str,
    is_bfi: bool = False,
    ref_break_dates: list[pd.Timestamp] | None = None,
) -> None:
    """Render one clean v17-style (BFAST trend + BIC-MA weight) row without clutter."""
    y_raw = res["y"]
    y_des = res["y_deseas"]
    axL.plot(dates_c, y_raw, "o", color="0.72", ms=3.5, alpha=0.65)
    axL.plot(dates_c, y_des, "o-", color="#1f4e78", lw=1.2, ms=3.9, alpha=0.90)

    trend_bps = res.get("trend_bps", [])
    lvl_bps = res.get("lvl_bps", [])
    mk_p = res.get("MK_p_Deseas", np.nan)
    mk_sig = np.isfinite(mk_p) and mk_p < 0.05
    has_sig = bool(trend_bps or mk_sig)
    tr_color = "crimson" if has_sig else "#34495e"
    tr_ls = "-" if has_sig else "--"
    tr_lw = 2.4 if has_sig else 2.2

    bounds = [0] + trend_bps + [len(dates_c)]
    for si in range(len(bounds) - 1):
        s0, s1 = bounds[si], bounds[si + 1]
        axL.plot(dates_c.iloc[s0:s1], res["trend"][s0:s1], color=tr_color, ls=tr_ls, lw=tr_lw, zorder=5)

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

    for bp in trend_bps:
        axL.axvline(dates_c.iloc[bp], color="crimson", ls="--", lw=1.5, zorder=4)
        axR.axvline(dates_c.iloc[bp], color="crimson", ls="--", lw=1.3, zorder=4)
        axL.text(
            dates_c.iloc[bp], float(np.nanmax(y_des)),
            f" Break: {dates_c.iloc[bp].strftime('%Y-%m')}",
            va="top", ha="left", fontsize=7.8, fontweight="bold", color="crimson",
            bbox={"facecolor": "#fdedec", "alpha": 0.92, "edgecolor": "crimson", "lw": 0.6, "pad": 1.2},
        )

    if lvl_bps:
        bounds_l = [0] + lvl_bps + [len(dates_c)]
        for si_l in range(len(bounds_l) - 1):
            s0_l, s1_l = bounds_l[si_l], bounds_l[si_l + 1]
            axL.plot(dates_c.iloc[s0_l:s1_l], res["lvl_trend"][s0_l:s1_l], color="#d35400", ls="--", lw=2.1, zorder=5)
        for lbp in lvl_bps:
            axL.axvline(dates_c.iloc[lbp], color="#d35400", ls=":", lw=1.5, zorder=4)
            axR.axvline(dates_c.iloc[lbp], color="#d35400", ls=":", lw=1.3, zorder=4)
            y_lbl = float(np.nanmin(y_des)) if trend_bps else float(np.nanmax(y_des))
            va_lbl = "bottom" if trend_bps else "top"
            axL.text(
                dates_c.iloc[lbp], y_lbl,
                f" Step: {dates_c.iloc[lbp].strftime('%Y-%m')}",
                va=va_lbl, ha="left", fontsize=7.8, fontweight="bold", color="#b03a2e",
                bbox={"facecolor": "#fef5e7", "alpha": 0.90, "edgecolor": "#d35400", "lw": 0.6, "pad": 1.2},
            )

    for rd in [d for d in (ref_break_dates or []) if pd.notna(d)]:
        axL.axvline(rd, color="#7d3c98", ls="--", lw=1.0, alpha=0.65)
        axR.axvline(rd, color="#7d3c98", ls="--", lw=1.0, alpha=0.65)

    tags = [f"MK τ={res['MK_Tau_Deseas']:+.2f} (p={mk_p:.4f})"]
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

    axR.fill_between(dates_c, 0, res["p_cp_win_level"], color="darkorange", alpha=0.30)
    axR.plot(dates_c, res["p_cp_win_level"], color="darkorange", lw=1.5)
    axR.plot(dates_c, res["p_cp_win_slope"], color="navy", lw=1.25, ls="--")
    axR.set_ylim(0, 1.05)
    axR.set_ylabel("BIC-MA CP Wt.", fontsize=8.3)
    axR.set_title(
        f"W_any: Lvl={res['LevelShift_BIC_MA_W_Any']:.2f} | Slp={res['BIC_MA_Weight_Any_Break']:.2f} | Pettitt p={res['Pettitt_p_value']:.3f}",
        fontsize=8.6, loc="left", fontweight="bold",
    )
    axR.grid(True, alpha=0.3)


def _bfast_legend_handles(ref_break_dates: list[pd.Timestamp] | None = None):
    from matplotlib.patches import Patch
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.72", ms=4.5, label="Raw cycle value"),
        Line2D([0], [0], color="#1f4e78", marker="o", ms=4.0, lw=1.2, label="Season-adjusted (DOY removed)"),
        Line2D([0], [0], color="crimson", lw=2.0, label="Significant BFAST trend / break"),
        Line2D([0], [0], color="#34495e", ls="--", lw=2.2, label="BFAST trend — stationary (p≥0.05)"),
        Line2D([0], [0], color="#d35400", ls="--", lw=2.1, label="Confirmed Level-Shift step (p<0.05)"),
        Patch(facecolor="darkorange", alpha=0.35, edgecolor="darkorange", label="Level-Shift BIC-MA wt (±3 cyc)"),
        Line2D([0], [0], color="navy", ls="--", lw=1.3, label="Slope+Level BIC-MA wt"),
    ]
    ref_valid = [d for d in (ref_break_dates or []) if pd.notna(d)]
    if ref_valid:
        ref_lbl = ", ".join(d.strftime("%Y-%m") for d in ref_valid)
        handles.append(Line2D([0], [0], color="#7d3c98", ls="--", lw=1.1, label=f"Monthly α_Med ref ({ref_lbl})"))
    return handles


def _plot_alpha_and_baseflow_bfast(
    cdf: pd.DataFrame,
    bfast_map: dict[str, dict],
    river_name: str,
    cycles_summary_dir: Path,
    ref_break_dates: list[pd.Timestamp] | None = None,
    export_pdf: bool = False,
) -> None:
    """
    Save TWO clean v17-parity figures (no seasonal marker split):
      - 02_Alpha_BFAST.png    (physical-unit alpha changes + BFAST on ETS_GW & Drawdown)
      - 03_Baseflow_BFAST.png (drought-safe Eckhardt Cycle_BFI_% & Mean_Baseflow BFAST)
    """
    if cdf.empty:
        return
    dates_c = pd.to_datetime(cdf["Start_Peak_Date"])
    d_lo, d_hi = dates_c.min(), dates_c.max()
    leg_handles = _bfast_legend_handles(ref_break_dates)

    # FIGURE 02: 02_Alpha_BFAST.png
    alpha_rows = [
        ("Alpha_Cycle_ETS_GW", r"Log $\alpha_{\mathrm{GW}}$ ($\ln\ \mathrm{d}^{-1}$)", "B. BFAST on Non-Circular ETS Groundwater α_GW (Log-Space)"),
        ("Alpha_Cycle_Eckhardt", r"Log $\alpha_{\mathrm{DD}}$ ($\ln\ \mathrm{d}^{-1}$)", "C. BFAST on Cycle Drawdown α_Drawdown (Log-Space)"),
    ]
    valid_a = [s for s in alpha_rows if s[0] in bfast_map and bfast_map[s[0]].get("Status") == "Success"]
    n_bf_a = len(valid_a)
    fig_a = plt.figure(figsize=(15.0, 3.6 + 2.95 * max(n_bf_a, 1)))
    gs_a = fig_a.add_gridspec(1 + max(n_bf_a, 1), 2, width_ratios=[2.25, 1.0], height_ratios=[1.15] + [1.0] * max(n_bf_a, 1), hspace=0.40, wspace=0.18)

    ax_top = fig_a.add_subplot(gs_a[0, :])
    ax_top.plot(dates_c, cdf["Alpha_Cycle_ETS_GW"], "o-", color="#c0392b", lw=1.6, ms=4.5, label=f"Non-circular ETS α_GW (median = {cdf['Alpha_Cycle_ETS_GW'].median():.4f}/d)")
    ax_top.plot(dates_c, cdf["Alpha_Cycle_Eckhardt"], "s-", color="#1f4e78", lw=1.6, ms=4.3, label=f"Cycle Drawdown α (median = {cdf['Alpha_Cycle_Eckhardt'].median():.4f}/d)")
    if cdf["Alpha_Cycle_ETS_GW"].notna().any():
        ax_top.axhline(float(cdf["Alpha_Cycle_ETS_GW"].median()), color="#c0392b", ls=":", lw=1.1, alpha=0.65)
    if cdf["Alpha_Cycle_Eckhardt"].notna().any():
        ax_top.axhline(float(cdf["Alpha_Cycle_Eckhardt"].median()), color="#1f4e78", ls=":", lw=1.1, alpha=0.65)
    for rd in [d for d in (ref_break_dates or []) if pd.notna(d)]:
        ax_top.axvline(rd, color="#7d3c98", ls="--", lw=1.0, alpha=0.65)
    ax_top.set_xlim(d_lo, d_hi)
    a_max = float(np.nanmax(np.concatenate([cdf["Alpha_Cycle_ETS_GW"].to_numpy(dtype=float), cdf["Alpha_Cycle_Eckhardt"].to_numpy(dtype=float)])))
    if np.isfinite(a_max) and a_max > 0:
        ax_top.set_ylim(0.0, a_max * 1.22)
    ax_top.set_ylabel("Recession Rate α (1/day)")
    ax_top.set_title("A. Recession Rate (α) Across Hydrological Cycles (Physical Units)", fontsize=9.8, loc="left", fontweight="bold")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(loc="upper right", fontsize=8.4, ncol=2, framealpha=0.94)

    if valid_a:
        for idx_r, (col, ylbl, title_l) in enumerate(valid_a, start=1):
            axL = fig_a.add_subplot(gs_a[idx_r, 0])
            axR = fig_a.add_subplot(gs_a[idx_r, 1])
            _draw_bfast_panel_pair(axL, axR, dates_c, bfast_map[col], ylbl, title_l, is_bfi=False, ref_break_dates=ref_break_dates)
            axL.set_xlim(d_lo, d_hi)
            axR.set_xlim(d_lo, d_hi)
            if idx_r == len(valid_a):
                axL.set_xlabel("Cycle Start Peak Date")
                axR.set_xlabel("Cycle Start Peak Date")
        fig_a.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=7.9, frameon=True, framealpha=0.95)
    else:
        ax_msg = fig_a.add_subplot(gs_a[1, :])
        ax_msg.axis("off")
        ax_msg.text(0.5, 0.5, "Insufficient cycles for BFAST breakpoint detection (requires ≥ 16 cycles).", ha="center", va="center", fontsize=10.5, color="0.4")

    fig_a.suptitle(
        f"{river_name} – Recession Rate (α) Changes Across Cycles & Irregular-Time BFAST (n = {len(cdf)} Cycles)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig_a.subplots_adjust(left=0.07, right=0.98, top=0.88 if valid_a else 0.91, bottom=0.07)
    fig_a.savefig(cycles_summary_dir / "02_Alpha_BFAST.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig_a.savefig(cycles_summary_dir / "02_Alpha_BFAST.pdf", dpi=300)
    plt.close(fig_a)

    # FIGURE 03: 03_Baseflow_BFAST.png (Eckhardt — immune to backward-filter drought pinning!)
    bf_rows = [
        ("Cycle_BFI_Eckhardt_%", "Cycle BF% (%)", "A. Baseflow Contribution (Eckhardt BF%) Across Cycles & BFAST", True),
        ("Mean_Cycle_Baseflow_Eckhardt", r"Log Baseflow ($\ln\ \mathrm{m}^3/\mathrm{s}$)", "B. Mean Cycle Baseflow Discharge (Eckhardt, Log-Space) & BFAST", False),
    ]
    valid_b = [s for s in bf_rows if s[0] in bfast_map and bfast_map[s[0]].get("Status") == "Success"]
    if valid_b:
        fig_b, axes_b = plt.subplots(len(valid_b), 2, figsize=(15.0, 3.25 * len(valid_b) + 1.1), sharex=True, gridspec_kw={"width_ratios": [2.25, 1.0]}, squeeze=False)
        for r_i, (col, ylbl, title_l, is_bfi) in enumerate(valid_b):
            _draw_bfast_panel_pair(axes_b[r_i, 0], axes_b[r_i, 1], dates_c, bfast_map[col], ylbl, title_l, is_bfi=is_bfi, ref_break_dates=ref_break_dates)
            axes_b[r_i, 0].set_xlim(d_lo, d_hi)
            axes_b[r_i, 1].set_xlim(d_lo, d_hi)
        axes_b[-1, 0].set_xlabel("Cycle Start Peak Date")
        axes_b[-1, 1].set_xlabel("Cycle Start Peak Date")
        fig_b.suptitle(
            f"{river_name} – Baseflow Contribution (BF%) & Discharge Changes Across Cycles + BFAST (n = {len(cdf)} Cycles)",
            fontsize=11.8, fontweight="bold", y=0.985,
        )
        fig_b.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, fontsize=7.9, frameon=True, framealpha=0.95)
        fig_b.tight_layout(rect=[0, 0, 1, 0.875])
    else:
        fig_b, axes_b = plt.subplots(2, 1, figsize=(13.5, 6.2), sharex=True)
        axes_b[0].plot(dates_c, cdf["Cycle_BFI_Eckhardt_%"], "o-", color="#1f4e78", lw=1.6, ms=4.5, label=f"Eckhardt Cycle BF% (median = {cdf['Cycle_BFI_Eckhardt_%'].median():.1f}%)")
        axes_b[0].set_ylim(0, 100)
        axes_b[0].set_ylabel("Cycle BF% (%)")
        axes_b[0].set_title("A. Cycle Baseflow Contribution (Eckhardt BF% — Insufficient Cycles for BFAST)", fontsize=9.8, loc="left", fontweight="bold")
        axes_b[0].grid(True, alpha=0.3)
        axes_b[0].legend(loc="lower right", fontsize=8.5)
        axes_b[1].plot(dates_c, cdf["Mean_Cycle_Baseflow_Eckhardt"], "s-", color="teal", lw=1.6, ms=4.3, label=f"Mean Cycle Baseflow (median = {cdf['Mean_Cycle_Baseflow_Eckhardt'].median():.2f} {DISCHARGE_UNIT})")
        axes_b[1].set_ylabel(f"Mean Baseflow ({DISCHARGE_UNIT})")
        axes_b[1].set_xlabel("Cycle Start Peak Date")
        axes_b[1].set_title("B. Mean Cycle Baseflow Discharge (Eckhardt)", fontsize=9.8, loc="left", fontweight="bold")
        axes_b[1].grid(True, alpha=0.3)
        axes_b[1].legend(loc="upper right", fontsize=8.5)
        fig_b.suptitle(f"{river_name} – Cycle Baseflow Contribution (BF%) & Mean Baseflow (n = {len(cdf)} Cycles)", fontsize=11.8, fontweight="bold")
        fig_b.tight_layout()

    fig_b.savefig(cycles_summary_dir / "03_Baseflow_BFAST.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig_b.savefig(cycles_summary_dir / "03_Baseflow_BFAST.pdf", dpi=300)
    plt.close(fig_b)


def _plot_cycle_mrc_and_bootstrap(
    mrc_all: dict,
    ets_dd: pd.DataFrame,
    pct_stats: dict,
    boot_gw: np.ndarray,
    gw_pct: tuple[float, float],
    gw_bc: tuple[float, float],
    q75_river: float,
    q_min_obs: float,
    river_name: str,
    cycles_summary_dir: Path,
    export_pdf: bool = False,
) -> None:
    """
    Save TWO clean v17-parity figures (unified, NO seasonal split!):
      - 04_Cycle_MRC.png     (Matching-Strip All Good Cycles + Non-Circular ETS GW MRC)
      - 05_Bootstrap_CI.png  (2,000-Iteration Cycle-Block Bootstrap CIs for alpha_GW & alpha_MRC)
    """
    def _clip_to_floor(arr: np.ndarray, fl: float) -> np.ndarray:
        out = arr.copy()
        idx_b = np.where(out < fl)[0]
        if len(idx_b):
            out[idx_b[0]] = fl
            out[idx_b[0] + 1:] = np.nan
        return out

    q_fl = max(float(q_min_obs), EPSILON) if np.isfinite(q_min_obs) else EPSILON
    q_min_lbl = f"Observed Q_min = {q_min_obs:.2f} {DISCHARGE_UNIT}" if q_min_obs < 1.0 else f"Observed Q_min = {q_min_obs:.1f} {DISCHARGE_UNIT}"

    # FIGURE 04: 04_Cycle_MRC.png
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))
    fig.suptitle(f"{river_name} – Cycle-Scale Master Recession Curves (MRC)", fontsize=12.2, fontweight="bold", y=0.98)

    ax0 = axes[0]
    if mrc_all.get("valid"):
        ms = mrc_all["ms"]
        for i, (ts, qs) in enumerate(ms["aligned_segments"]):
            ax0.plot(ts, qs, color="#5dade2", alpha=0.30, lw=1.0, label=f"Aligned good cycles (n={mrc_all['n']})" if i == 0 else None)
        t_max_p = min(max(float(np.max(ms["aligned_t"])), 100.0), 365.0)
        t_g = np.linspace(0.0, t_max_p, 250)
        q0_m = float(ms["q_ref"])
        a_m = float(ms["alpha_time"])
        bc_m = mrc_all["bc_ci_90"]
        q_mrc = _clip_to_floor(q0_m * np.exp(-a_m * t_g), q_fl)
        if np.isfinite(bc_m[0]) and np.isfinite(bc_m[1]):
            ok = np.isfinite(q_mrc)
            ax0.fill_between(
                t_g[ok],
                np.maximum(q0_m * np.exp(-bc_m[1] * t_g[ok]), q_fl),
                np.maximum(q0_m * np.exp(-bc_m[0] * t_g[ok]), q_fl),
                color="crimson", alpha=0.18,
                label=f"90% cycle-block BC CI [{bc_m[0]:.4f}, {bc_m[1]:.4f}]",
            )
        ax0.plot(
            t_g, q_mrc, color="crimson", lw=2.5,
            label=f"Matching-Strip MRC: α={a_m:.4f}/d (t½={np.log(2)/a_m:.1f} d, R²_log={ms['r2_log']:.2f})",
        )
        ax0.set_xlim(0, t_max_p)
        ax0.set_ylim(0, q0_m * 1.08)

    if np.isfinite(q_min_obs) and q_min_obs > 0:
        ax0.axhline(q_min_obs, color="0.45", ls=":", lw=1.1, label=q_min_lbl)
    ax0.set_xlabel("Master Cycle Recession Time (days)")
    ax0.set_ylabel(f"Baseflow Discharge ({DISCHARGE_UNIT})")
    ax0.set_title("A. Matching-Strip Cycle MRC (All Good Cycles)", fontsize=10.3, fontweight="bold")
    ax0.grid(True, alpha=0.3)
    _safe_legend(ax0, loc="upper right", fontsize=8.2, framealpha=0.94)

    ax1 = axes[1]
    a_gw_pt = pct_stats[25][0] if 25 in pct_stats else np.nan
    if 25 in pct_stats and np.isfinite(a_gw_pt) and a_gw_pt > 0:
        q_start_s = float(q75_river)
        t_hor = float(np.log(max(q_start_s / q_fl, 1.1)) / max(a_gw_pt, 1e-4))
        t_max_s = min(max(t_hor * 1.15, 45.0), 365.0)
        t_s = np.linspace(0.0, t_max_s, 250)

        c25 = _clip_to_floor(q_start_s * np.exp(-pct_stats[25][0] * t_s), q_fl)
        c50 = _clip_to_floor(q_start_s * np.exp(-pct_stats[50][0] * t_s), q_fl) if 50 in pct_stats else None
        c75 = _clip_to_floor(q_start_s * np.exp(-pct_stats[75][0] * t_s), q_fl) if 75 in pct_stats else None
        _, bna25, bnb25, bnr2_25 = pct_stats[25]
        q_nl25 = _clip_to_floor(integrate_power_law_mrc(q_start_s, bna25, bnb25, t_s, q_floor=max(q_fl * 0.5, EPSILON)), q_fl)

        if c75 is not None:
            m25 = np.isfinite(c25)
            ax1.fill_between(
                t_s[m25],
                np.where(np.isfinite(c75[m25]), c75[m25], q_fl),
                c25[m25],
                color="steelblue", alpha=0.22, label="P25–P75 interquartile band",
            )
        ax1.plot(t_s, c25, color="crimson", lw=2.5, label=f"P25 Groundwater MRC (α={a_gw_pt:.4f}/d, t½={np.log(2)/a_gw_pt:.1f} d)")
        if c50 is not None:
            a50 = pct_stats[50][0]
            ax1.plot(t_s, c50, color="navy", ls="--", lw=1.8, label=f"P50 Median MRC (α={a50:.4f}/d, t½={np.log(2)/a50:.1f} d)")
        if np.any(np.isfinite(q_nl25)) and np.isfinite(bnr2_25) and bnr2_25 >= 0.70:
            ax1.plot(t_s, q_nl25, color="black", ls="-.", lw=1.6, label=f"Nonlinear P25 Wittenberg (b={bnb25:.2f}, R²={bnr2_25:.2f})")
        ax1.axhline(q_fl, color="0.45", ls=":", lw=1.1, label=q_min_lbl)
        ax1.set_xlim(0, t_max_s)
        ax1.set_ylim(max(0.0, q_fl * 0.75), q_start_s * 1.06)

    ax1.set_xlabel("Cycle Drawdown Time (days)")
    ax1.set_ylabel(f"Raw Streamflow Discharge ({DISCHARGE_UNIT})")
    ax1.set_title(rf"B. Non-Circular ETS Groundwater MRC ($n={len(ets_dd)}$, $Q \leq Q_{{75}}$)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, loc="upper right", fontsize=8.2, framealpha=0.94)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cycles_summary_dir / "04_Cycle_MRC.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig.savefig(cycles_summary_dir / "04_Cycle_MRC.pdf", dpi=300)
    plt.close(fig)

    # FIGURE 05: 05_Bootstrap_CI.png (2,000-Iteration Cycle-Block Bootstrap CIs)
    boot_mrc = mrc_all.get("boots", np.array([], dtype=float)) if mrc_all.get("valid") else np.array([], dtype=float)
    mrc_pt = float(mrc_all["ms"]["alpha_time"]) if mrc_all.get("valid") else np.nan
    mrc_pct = mrc_all.get("pct_ci_90", (np.nan, np.nan)) if mrc_all.get("valid") else (np.nan, np.nan)
    mrc_bc = mrc_all.get("bc_ci_90", (np.nan, np.nan)) if mrc_all.get("valid") else (np.nan, np.nan)

    fig_b, axes_b = plt.subplots(1, 2, figsize=(13.8, 5.0))
    panels = [
        (axes_b[0], boot_gw, a_gw_pt, gw_pct, gw_bc, r"ETS Groundwater $\alpha_{\mathrm{GW}}$ (Cycle-Block Bootstrap)", "teal"),
        (axes_b[1], boot_mrc, mrc_pt, mrc_pct, mrc_bc, r"Matching-Strip $\alpha_{\mathrm{MRC}}$ (Cycle-Block Bootstrap)", "steelblue"),
    ]
    for ax, arr, pt, pct_ci, bc_ci, title, color in panels:
        valid = arr[np.isfinite(arr)] if len(arr) else np.array([])
        if len(valid) < 20 or not np.isfinite(pt):
            ax.set_title(f"{title} (Insufficient Cycles)")
            continue
        ax.hist(valid, bins=35, color=color, alpha=0.82, edgecolor="white", linewidth=0.4)
        hl_s = f", $t_{{1/2}}$={np.log(2)/pt:.1f} d" if pt > 0 else ""
        ax.axvline(pt, color="crimson", lw=2.3, label=f"Point est: {pt:.4f}/d{hl_s}")
        ax.axvline(pct_ci[0], color="black", ls="--", lw=1.4, label=f"90% Pct CI: [{pct_ci[0]:.4f}, {pct_ci[1]:.4f}]")
        ax.axvline(pct_ci[1], color="black", ls="--", lw=1.4)
        if np.isfinite(bc_ci[0]) and np.isfinite(bc_ci[1]):
            ax.axvline(bc_ci[0], color="darkorange", ls="-.", lw=1.6, label=f"90% BC CI: [{bc_ci[0]:.4f}, {bc_ci[1]:.4f}]")
            ax.axvline(bc_ci[1], color="darkorange", ls="-.", lw=1.6)
        ax.set_xlabel("Recession Coefficient α (1/day)")
        ax.set_ylabel("Bootstrap Frequency")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

    fig_b.suptitle(
        f"{river_name} – Cycle-Block Bootstrap Uncertainty (n = {CYCLE_RECESSION_CONFIG.cycle_bootstrap_iterations:,} Iterations)",
        fontsize=12.0, fontweight="bold",
    )
    fig_b.tight_layout()
    fig_b.savefig(cycles_summary_dir / "05_Bootstrap_CI.png", dpi=FIGURE_DPI)
    if export_pdf:
        fig_b.savefig(cycles_summary_dir / "05_Bootstrap_CI.pdf", dpi=300)
    plt.close(fig_b)

def process_cycle_recession_analysis(
    river_name: str,
    results_directory: Path,
    wy_start_month: int = 10,
    generate_plots: bool = True,
    plot_individual_cycles: bool = CYCLE_RECESSION_CONFIG.plot_individual_cycles,
    export_pdf: bool = PLOTTING_CONFIG.export_vector_pdf,
) -> dict:
    """
    Stage 7B entry point: compute continuous cycle-level alpha & 7-method BF%,
    Cycle-Scale MRCs (time-based matching-strip + non-circular ETS state-based),
    and Irregular-Time Cycle BFAST.
    """
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures"
    summary_fig_dir = figures_directory / "02_Recession_Cycles"
    cycles_fig_dir = summary_fig_dir / "Individual_Cycles"
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    summary_fig_dir.mkdir(parents=True, exist_ok=True)
    if generate_plots and plot_individual_cycles:
        cycles_fig_dir.mkdir(parents=True, exist_ok=True)

    daily_path = tables_directory / "daily_baseflow_separation.csv"
    macro_path = tables_directory / "macro_baseflow_cycles.csv"
    if not daily_path.exists() or not macro_path.exists():
        print("⚠ Stage 7B skipped: daily_baseflow_separation.csv or macro_baseflow_cycles.csv missing.")
        return {"Status": "Skipped_Missing_Inputs", "Cycles_Analyzed": 0}

    daily = pd.read_csv(daily_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    mbc = pd.read_csv(macro_path)
    if mbc.empty or daily.empty:
        print("⚠ Stage 7B skipped: zero macro baseflow cycles detected.")
        return {"Status": "No_Macro_Cycles", "Cycles_Analyzed": 0}

    for dc in ("Start_Peak_Date", "Trough_Date", "End_Peak_Date"):
        mbc[dc] = pd.to_datetime(mbc[dc], errors="coerce")

    for col in (
        "Streamflow", "Q_Base_RecCurve_Linear", "Q_Base_Wittenberg_Nonlinear",
        "Q_Base_Eckhardt", "Q_Base_LH_RecCal", "Q_Base_ChapmanMaxwell",
        "Q_Base_UKIH", "Q_Base_LyneHollick",
    ):
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")

    q_pos = daily["Streamflow"].dropna()
    q_pos = q_pos[q_pos > 0]
    if len(q_pos) < 30:
        return {"Status": "Insufficient_Streamflow", "Cycles_Analyzed": 0}

    q75_river = float(q_pos.quantile(0.75))
    q50_river = float(q_pos.quantile(0.50))
    q_min_obs = float(q_pos.min())

    daily["DOW"] = daily["Date"].dt.dayofweek
    daily["Is_Weekend"] = daily["DOW"].isin([5, 6])
    day_diff = daily["Date"].diff().dt.days.to_numpy(dtype=float)
    q_arr = daily["Streamflow"].to_numpy(dtype=float)
    daily["dQ"] = np.where(day_diff == 1.0, np.diff(q_arr, prepend=np.nan), np.nan)

    ets_all = extract_full_record_ets_pairs_dated(daily["Date"], q_arr)

    # 1. Cycle-level alpha (4 estimators) & 7-method BF%
    cycle_rows = []
    for _, row in mbc.iterrows():
        d_pk, d_tr, d_end = row["Start_Peak_Date"], row["Trough_Date"], row["End_Peak_Date"]
        if pd.isna(d_pk) or pd.isna(d_tr) or pd.isna(d_end):
            continue
        cyc = daily[(daily["Date"] >= d_pk) & (daily["Date"] <= d_end)]
        dd = daily[(daily["Date"] >= d_pk) & (daily["Date"] <= d_tr)]
        if len(cyc) < 10 or len(dd) < 5:
            continue

        q_tot_sum = float(cyc["Streamflow"].sum())
        if q_tot_sum <= 0:
            continue

        def _bfi_col(frame: pd.DataFrame, cname: str, denom: float) -> float:
            if cname not in frame.columns or denom <= 0:
                return np.nan
            return float(100.0 * frame[cname].sum() / denom)

        bfi_rec = _bfi_col(cyc, "Q_Base_RecCurve_Linear", q_tot_sum)
        bfi_witt = _bfi_col(cyc, "Q_Base_Wittenberg_Nonlinear", q_tot_sum)
        bfi_eck = _bfi_col(cyc, "Q_Base_Eckhardt", q_tot_sum)
        bfi_lhcal = _bfi_col(cyc, "Q_Base_LH_RecCal", q_tot_sum)
        bfi_cm = _bfi_col(cyc, "Q_Base_ChapmanMaxwell", q_tot_sum)
        bfi_ukih = _bfi_col(cyc, "Q_Base_UKIH", q_tot_sum)
        bfi_lh = _bfi_col(cyc, "Q_Base_LyneHollick", q_tot_sum)
        bfi_ens = float(np.nanmean([bfi_rec, bfi_witt, bfi_eck, bfi_lhcal, bfi_cm, bfi_ukih, bfi_lh]))

        q_dd_sum = float(dd["Streamflow"].sum())
        dd_bfi_rec = _bfi_col(dd, "Q_Base_RecCurve_Linear", q_dd_sum)
        dd_bfi_eck = _bfi_col(dd, "Q_Base_Eckhardt", q_dd_sum)

        # Alpha #1 & #2: Eckhardt drawdown exponential & nonlinear Wittenberg fits
        t_dd = (dd["Date"] - d_pk).dt.days.to_numpy(dtype=float)
        qb_dd = dd["Q_Base_Eckhardt"].to_numpy(dtype=float)
        v_dd = np.isfinite(qb_dd) & (qb_dd > 0)
        q_fit_exp_c = q_fit_nl_c = None
        if int(v_dd.sum()) >= 5 and np.std(t_dd[v_dd]) > 0:
            lq_dd = np.log(np.clip(qb_dd[v_dd], EPSILON, None))
            sl_e, ic_e = np.polyfit(t_dd[v_dd], lq_dd, 1)
            alpha_eck = float(-sl_e)
            ss_tot = float(np.sum((lq_dd - np.mean(lq_dd)) ** 2))
            r2_eck = float(1.0 - np.sum((lq_dd - (ic_e + sl_e * t_dd[v_dd])) ** 2) / ss_tot) if ss_tot > 0 else np.nan
            err_eck = compute_error_metrics(qb_dd[v_dd], np.exp(ic_e + sl_e * t_dd[v_dd]))
            q_fit_exp_c = np.exp(ic_e + sl_e * t_dd)
            witt_a, witt_b, r2_nl, rmse_nl, q_fit_nl_c = _fit_cycle_wittenberg(t_dd, qb_dd, max(alpha_eck, 1e-4), log_q0_init=ic_e)
        else:
            alpha_eck = r2_eck = witt_a = witt_b = r2_nl = rmse_nl = np.nan
            err_eck = {"RMSE": np.nan, "NSE": np.nan, "KGE": np.nan}

        # Alpha #3: Non-circular Raw-Streamflow Lower-Envelope fit
        bin_d = CYCLE_RECESSION_CONFIG.raw_env_long_bin_days if len(dd) >= CYCLE_RECESSION_CONFIG.raw_env_long_threshold_days else CYCLE_RECESSION_CONFIG.raw_env_short_bin_days
        s_raw = dd.set_index("Date")["Streamflow"].resample(f"{bin_d}D").min().dropna()
        s_raw = s_raw[s_raw > 0]
        alpha_raw = r2_raw = np.nan
        raw_env_d_c = raw_env_fit_c = None
        if len(s_raw) >= 3:
            td_r = (s_raw.index - s_raw.index[0]).days.to_numpy(dtype=float)
            if np.std(td_r) > 0:
                lq_r = np.log(s_raw.to_numpy(dtype=float))
                sl_r, ic_r = np.polyfit(td_r, lq_r, 1)
                if sl_r < 0:
                    alpha_raw = float(-sl_r)
                    ss_r = float(np.sum((lq_r - np.mean(lq_r)) ** 2))
                    r2_raw = float(1.0 - np.sum((lq_r - (ic_r + sl_r * td_r)) ** 2) / ss_r) if ss_r > 0 else np.nan
                    raw_env_d_c = s_raw.index
                    raw_env_fit_c = np.exp(ic_r + sl_r * td_r)

        # Alpha #4: Non-circular Raw ETS P25 & Median alpha inside cycle
        ets_c = ets_all[(ets_all["Date"] >= d_pk) & (ets_all["Date"] <= d_end)] if not ets_all.empty else pd.DataFrame()
        if not ets_c.empty:
            ets_dom = ets_c[ets_c["Q_Mid"] <= q75_river]
            alpha_ets_gw = float(np.percentile(ets_dom["Alpha_Step"], 25)) if len(ets_dom) >= 5 else (float(np.percentile(ets_c["Alpha_Step"], 25)) if len(ets_c) >= 5 else np.nan)
            alpha_ets_med = float(np.median(ets_c["Alpha_Step"])) if len(ets_c) >= 5 else np.nan
            n_ets_c = int(len(ets_c))
        else:
            alpha_ets_gw = alpha_ets_med = np.nan
            n_ets_c = 0

        # Cycle-level low-flow regulation attribution
        cyc_low = cyc[(cyc["Streamflow"] > 0) & (cyc["Streamflow"] <= q50_river)]
        wk_c = cyc_low.loc[~cyc_low["Is_Weekend"], "Streamflow"]
        we_c = cyc_low.loc[cyc_low["Is_Weekend"], "Streamflow"]
        we_drop_c = float((we_c.median() / wk_c.median() - 1.0) * 100.0) if (len(wk_c) >= 5 and len(we_c) >= 5 and wk_c.median() > 0) else np.nan
        low_rbi_c = float(np.nansum(np.abs(cyc_low["dQ"])) / cyc_low["Streamflow"].sum()) if (len(cyc_low) >= 5 and cyc_low["Streamflow"].sum() > 0) else np.nan

        # Check whether drawdown crosses the Water-Year boundary
        wy_bound = pd.Timestamp(year=d_pk.year if d_pk.month < wy_start_month else d_pk.year + 1, month=wy_start_month, day=1)
        crosses_wy = bool(d_pk < wy_bound < d_tr)

        regime_season = "Spring_Summer" if d_pk.month in (3, 4, 5, 6, 7, 8) else "Autumn_Winter"
        quality = (
            "Good" if (np.isfinite(r2_eck) and r2_eck >= CYCLE_RECESSION_CONFIG.good_fit_r2_threshold)
            else ("Moderate" if (np.isfinite(r2_eck) and r2_eck >= CYCLE_RECESSION_CONFIG.moderate_fit_r2_threshold) else "Poor")
        )

        cycle_rows.append({
            "Cycle_ID": str(row["Cycle_ID"]),
            "Start_Peak_Date": d_pk,
            "Trough_Date": d_tr,
            "End_Peak_Date": d_end,
            "Decimal_Year": float(d_pk.year + (d_pk.dayofyear - 1) / 365.25),
            "Peak_DOY": int(d_pk.dayofyear),
            "Start_Season": str(row.get("Start_Season", "")),
            "Regime_Season": regime_season,
            "Duration_Class": str(row.get("Duration_Class", "")),
            "Crosses_WY_Boundary": crosses_wy,
            "Cycle_Days": int(row["Cycle_Days"]),
            "Drawdown_Days": int(row["Drawdown_Days"]),
            "Recharge_Days": int(row["Recharge_Days"]),
            "Mean_Streamflow": float(cyc["Streamflow"].mean()),
            "Mean_Cycle_Baseflow_RecCurve": float(cyc["Q_Base_RecCurve_Linear"].mean()) if "Q_Base_RecCurve_Linear" in cyc.columns else np.nan,
            "Mean_Cycle_Baseflow_Eckhardt": float(cyc["Q_Base_Eckhardt"].mean()),
            "Drawdown_Mean_Baseflow_Eckhardt": float(dd["Q_Base_Eckhardt"].mean()),
            "Total_Flow_Volume_Mm3": float(q_tot_sum * 86400.0 / 1e6),
            "Baseflow_Volume_RecCurve_Mm3": float(cyc["Q_Base_RecCurve_Linear"].sum() * 86400.0 / 1e6) if "Q_Base_RecCurve_Linear" in cyc.columns else np.nan,
            "Q_Base_Peak": float(row["Q_Base_Peak"]),
            "Q_Base_Trough": float(row["Q_Base_Trough"]),
            "Drawdown_Fraction": float(row["Drawdown_Fraction"]),
            "Cycle_BFI_RecCurve_%": bfi_rec,
            "Cycle_BFI_Wittenberg_%": bfi_witt,
            "Cycle_BFI_Eckhardt_%": bfi_eck,
            "Cycle_BFI_LH_RecCal_%": bfi_lhcal,
            "Cycle_BFI_ChapmanMaxwell_%": bfi_cm,
            "Cycle_BFI_UKIH_%": bfi_ukih,
            "Cycle_BFI_LyneHollick_%": bfi_lh,
            "Cycle_BFI_Ensemble7_%": bfi_ens,
            "Drawdown_BFI_RecCurve_%": dd_bfi_rec,
            "Drawdown_BFI_Eckhardt_%": dd_bfi_eck,
            "Alpha_Cycle_Eckhardt": alpha_eck,
            "HalfLife_Eckhardt_Days": float(np.log(2.0) / alpha_eck) if (np.isfinite(alpha_eck) and alpha_eck > 0) else np.nan,
            "R2_Cycle_Eckhardt": r2_eck,
            "RMSE_Cycle_Eckhardt": err_eck["RMSE"],
            "NSE_Cycle_Eckhardt": err_eck["NSE"],
            "Wittenberg_a_Cycle": witt_a,
            "Wittenberg_b_Cycle": witt_b,
            "R2_Cycle_Nonlinear": r2_nl,
            "RMSE_Cycle_Nonlinear": rmse_nl,
            "Alpha_Cycle_RawEnv": alpha_raw,
            "R2_Cycle_RawEnv": r2_raw,
            "Cycle_ETS_Pairs": n_ets_c,
            "Alpha_Cycle_ETS_GW": alpha_ets_gw,
            "Alpha_Cycle_ETS_Med": alpha_ets_med,
            "Cycle_WE_Drop_%": we_drop_c,
            "Cycle_LowFlow_RBI": low_rbi_c,
            "Quality": quality,
        })
        if generate_plots and plot_individual_cycles:
            _plot_single_cycle(
                river_name=river_name,
                row=cycle_rows[-1],
                cyc_df=cyc,
                dd_df=dd,
                q_fit_exp=q_fit_exp_c,
                q_fit_nl=q_fit_nl_c,
                raw_env_dates=raw_env_d_c,
                raw_env_fit=raw_env_fit_c,
                output_dir=cycles_fig_dir,
                export_pdf=export_pdf,
            )

    cdf = pd.DataFrame(cycle_rows)
    cdf.to_csv(tables_directory / "recession_cycles_analysis.csv", index=False, encoding="utf-8-sig")
    if cdf.empty:
        return {"Status": "No_Valid_Cycles", "Cycles_Analyzed": 0}

    # 2. Cycle-Scale MRC (Matching-Strip Time-Based + Non-Circular Cycle-Drawdown ETS)
    def _build_ms_pack(sub_df: pd.DataFrame) -> dict:
        if len(sub_df) < CYCLE_RECESSION_CONFIG.min_cycles_for_season_mrc:
            return {"valid": False, "n": len(sub_df)}
        segs = []
        for _, r in sub_df.iterrows():
            dd = daily[(daily["Date"] >= r["Start_Peak_Date"]) & (daily["Date"] <= r["Trough_Date"])]
            qb = dd["Q_Base_Eckhardt"].to_numpy(dtype=float)
            qb = qb[np.isfinite(qb) & (qb > 0)]
            if len(qb) >= 10:
                segs.append(qb)
        if len(segs) < 2:
            return {"valid": False, "n": len(segs)}
        ms = fit_matching_strip_mrc(segs, epsilon=EPSILON)
        if not ms.get("valid", False):
            return {"valid": False, "n": len(segs)}
        boots = _bootstrap_cycle_matching_strip(segs)
        p5, p95 = tuple(float(v) for v in np.percentile(boots, [5, 95])) if len(boots) >= 20 else (np.nan, np.nan)
        bc5, bc95 = _bias_corrected_ci(boots, ms["alpha_time"], (0.05, 0.95))
        return {"valid": True, "n": len(segs), "ms": ms, "boots": boots, "pct_ci_90": (p5, p95), "bc_ci_90": (bc5, bc95)}

    good_all = cdf[cdf["Quality"].eq("Good")]
    mrc_src_df = good_all if len(good_all) >= CYCLE_RECESSION_CONFIG.min_cycles_for_season_mrc else cdf
    mrc_all = _build_ms_pack(mrc_src_df)
    mrc_spr = _build_ms_pack(mrc_src_df[mrc_src_df["Regime_Season"].eq("Spring_Summer")])
    mrc_aut = _build_ms_pack(mrc_src_df[mrc_src_df["Regime_Season"].eq("Autumn_Winter")])

    # Non-circular ETS pairs strictly inside cycle drawdown limbs
    dd_mask = np.zeros(len(ets_all), dtype=bool)
    cyc_pair_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    if not ets_all.empty:
        ets_d = ets_all["Date"].to_numpy()
        ets_qm = ets_all["Q_Mid"].to_numpy(dtype=float)
        ets_dq = ets_all["Neg_dQ_dt"].to_numpy(dtype=float)
        for _, r in cdf.iterrows():
            m_c = (ets_d >= r["Start_Peak_Date"].to_datetime64()) & (ets_d <= r["Trough_Date"].to_datetime64())
            dd_mask |= m_c
            m_low = m_c & (ets_qm <= q75_river) if np.isfinite(q75_river) else m_c
            sel = m_low if int(m_low.sum()) >= 3 else m_c
            ok_p = sel & np.isfinite(ets_qm) & np.isfinite(ets_dq) & (ets_qm > EPSILON) & (ets_dq > EPSILON)
            if int(ok_p.sum()) > 0:
                cyc_pair_blocks.append((ets_qm[ok_p], ets_dq[ok_p]))
    ets_dd = ets_all[dd_mask & (ets_all["Q_Mid"] <= q75_river)].copy() if not ets_all.empty else pd.DataFrame()
    if len(ets_dd) < 15 and not ets_all.empty:
        ets_dd = ets_all[dd_mask].copy()

    pct_stats = {}
    if len(ets_dd) >= 15:
        q_m = ets_dd["Q_Mid"].to_numpy(dtype=float)
        dq_m = ets_dd["Neg_dQ_dt"].to_numpy(dtype=float)
        for p in ANALYSIS_CONFIG.mrc_percentile_levels:
            ap, bna, bnb, bnr2, _, _ = _fit_quantile_envelope(
                q_m, dq_m, quantile=p / 100.0,
                n_bins=CYCLE_RECESSION_CONFIG.ets_n_bins,
                min_bin_count=CYCLE_RECESSION_CONFIG.ets_min_bin_count,
            )
            pct_stats[int(p)] = (ap, bna, bnb, bnr2)

    a_gw_pt = pct_stats[25][0] if 25 in pct_stats else np.nan
    boot_gw = _bootstrap_ets_cycle_blocks(cyc_pair_blocks, quantile=0.25) if np.isfinite(a_gw_pt) else np.array([], dtype=float)
    gw_pct = tuple(float(v) for v in np.percentile(boot_gw, [5, 95])) if len(boot_gw) >= 20 else (np.nan, np.nan)
    gw_bc = _bias_corrected_ci(boot_gw, a_gw_pt, (0.05, 0.95)) if np.isfinite(a_gw_pt) else (np.nan, np.nan)

    mrc_param_row = {
        "Cycles_Total": int(len(cdf)),
        "Cycles_Good_R2ge070": int(cdf["Quality"].eq("Good").sum()),
        "Cycles_Spring_Summer": int(cdf["Regime_Season"].eq("Spring_Summer").sum()),
        "Cycles_Autumn_Winter": int(cdf["Regime_Season"].eq("Autumn_Winter").sum()),
        "Cycles_Crossing_WY_Boundary": int(cdf["Crosses_WY_Boundary"].sum()),
        "Cycle_MRC_All_N": mrc_all.get("n", 0),
        "Cycle_MRC_All_Alpha": mrc_all["ms"]["alpha_time"] if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_All_HalfLife_Days": float(np.log(2.0) / mrc_all["ms"]["alpha_time"]) if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_All_BC_CI_5": mrc_all["bc_ci_90"][0] if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_All_BC_CI_95": mrc_all["bc_ci_90"][1] if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_All_R2_Log": mrc_all["ms"]["r2_log"] if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_All_NSE": mrc_all["ms"]["NSE"] if mrc_all.get("valid") else np.nan,
        "Cycle_MRC_Spring_N": mrc_spr.get("n", 0),
        "Cycle_MRC_Spring_Alpha": mrc_spr["ms"]["alpha_time"] if mrc_spr.get("valid") else np.nan,
        "Cycle_MRC_Spring_BC_CI_5": mrc_spr["bc_ci_90"][0] if mrc_spr.get("valid") else np.nan,
        "Cycle_MRC_Spring_BC_CI_95": mrc_spr["bc_ci_90"][1] if mrc_spr.get("valid") else np.nan,
        "Cycle_MRC_Spring_NSE": mrc_spr["ms"]["NSE"] if mrc_spr.get("valid") else np.nan,
        "Cycle_MRC_Autumn_N": mrc_aut.get("n", 0),
        "Cycle_MRC_Autumn_Alpha": mrc_aut["ms"]["alpha_time"] if mrc_aut.get("valid") else np.nan,
        "Cycle_MRC_Autumn_BC_CI_5": mrc_aut["bc_ci_90"][0] if mrc_aut.get("valid") else np.nan,
        "Cycle_MRC_Autumn_BC_CI_95": mrc_aut["bc_ci_90"][1] if mrc_aut.get("valid") else np.nan,
        "Cycle_MRC_Autumn_NSE": mrc_aut["ms"]["NSE"] if mrc_aut.get("valid") else np.nan,
        "Cycle_ETS_DD_Pairs": int(len(ets_dd)),
        "Cycle_ETS_P25_Alpha_GW": pct_stats[25][0] if 25 in pct_stats else np.nan,
        "Cycle_ETS_GW_Boot_Pct_CI_5": gw_pct[0],
        "Cycle_ETS_GW_Boot_Pct_CI_95": gw_pct[1],
        "Cycle_ETS_GW_Boot_BC_CI_5": gw_bc[0],
        "Cycle_ETS_GW_Boot_BC_CI_95": gw_bc[1],
        "Cycle_ETS_P25_BN_a": pct_stats[25][1] if 25 in pct_stats else np.nan,
        "Cycle_ETS_P25_BN_b": (
            pct_stats[25][2]
            if (25 in pct_stats and np.isfinite(pct_stats[25][3]) and pct_stats[25][3] >= 0.50 and np.isfinite(pct_stats[25][2]) and pct_stats[25][2] > 0)
            else np.nan
        ),
        "Cycle_ETS_P25_BN_b_Raw": pct_stats[25][2] if 25 in pct_stats else np.nan,
        "Cycle_ETS_P25_BN_R2": pct_stats[25][3] if 25 in pct_stats else np.nan,
        "Cycle_ETS_P25_BN_Reliability": (
            "Reliable"
            if (25 in pct_stats and np.isfinite(pct_stats[25][3]) and pct_stats[25][3] >= 0.50 and np.isfinite(pct_stats[25][2]) and pct_stats[25][2] > 0)
            else "Unreliable_Masked"
        ),
        "Cycle_ETS_P50_Alpha": pct_stats[50][0] if 50 in pct_stats else np.nan,
    }
    pd.DataFrame([mrc_param_row]).to_csv(tables_directory / "recession_cycles_mrc_parameters.csv", index=False, encoding="utf-8-sig")

    # 3. Irregular-Time Cycle BFAST across 8 cycle metrics
    bfast_specs = [
        ("Alpha_Cycle_ETS_GW", True),
        ("Alpha_Cycle_ETS_Med", True),
        ("Alpha_Cycle_Eckhardt", True),
        ("Alpha_Cycle_RawEnv", True),
        ("Mean_Cycle_Baseflow_RecCurve", True),
        ("Mean_Cycle_Baseflow_Eckhardt", True),
        ("Cycle_BFI_RecCurve_%", False),
        ("Cycle_BFI_Eckhardt_%", False),
        ("Drawdown_Days", True),
        ("Q_Base_Peak", True),
    ]
    bfast_map: dict[str, dict] = {}
    bfast_rows, seg_rows = [], []
    for col, do_log in bfast_specs:
        res = run_irregular_cycle_bfast(
            cycle_ids=cdf["Cycle_ID"],
            dec_years=cdf["Decimal_Year"].to_numpy(dtype=float),
            doy=cdf["Peak_DOY"].to_numpy(dtype=float),
            dates=cdf["Start_Peak_Date"],
            values=cdf[col].to_numpy(dtype=float),
            series_name=col,
            log_transform=do_log,
        )
        bfast_map[col] = res
        bfast_rows.append({
            k: v for k, v in res.items()
            if k not in ("y", "y_deseas", "trend", "seasonal", "remainder", "trend_bps", "lvl_bps", "lvl_trend", "p_cp_win_slope", "p_cp_win_level", "segments")
        })
        seg_rows.extend(res["segments"])

    pd.DataFrame(bfast_rows).to_csv(tables_directory / "recession_cycles_bfast_summary.csv", index=False, encoding="utf-8-sig")
    seg_cols_c = ["Series", "Segment", "Start_Cycle_ID", "End_Cycle_ID", "Start_Date", "End_Date", "Cycles", "Observed_Cycles", "Start_Level", "End_Level", "Step_Change_At_Start", "Slope_Per_Year", "Slope_Per_Decade"]
    pd.DataFrame(seg_rows if seg_rows else [], columns=seg_cols_c).to_csv(tables_directory / "recession_cycles_bfast_segments.csv", index=False, encoding="utf-8-sig")

    # Check if Stage 7 monthly BFAST found an Alpha_Median_Monthly breakpoint (for visual reference)
    ref_bp_dates: list[pd.Timestamp] = []
    bf_m_sum_path = tables_directory / "bfast_summary.csv"
    if bf_m_sum_path.exists():
        try:
            bfs = pd.read_csv(bf_m_sum_path)
            am = bfs[bfs["Series"].eq("Alpha_Median_Monthly")]
            if not am.empty and pd.notna(am["Trend_Breakpoints"].iloc[0]) and str(am["Trend_Breakpoints"].iloc[0]).strip():
                for tok in str(am["Trend_Breakpoints"].iloc[0]).split(";"):
                    tok = tok.strip()
                    if tok:
                        dt_v = pd.to_datetime(tok + "-01", errors="coerce")
                        if pd.notna(dt_v):
                            ref_bp_dates.append(dt_v)
        except Exception:
            ref_bp_dates = []

    # 4. Categorized Summary_Figures/ (01..04 matching v16.2) + Gallery in Figures/
    if generate_plots:
        _plot_cycles_overview_summary(daily, cdf, river_name, summary_fig_dir, export_pdf=export_pdf)
        if CYCLE_RECESSION_CONFIG.plot_cycle_bfast or CYCLE_RECESSION_CONFIG.plot_cycle_timeline:
            _plot_alpha_and_baseflow_bfast(cdf, bfast_map, river_name, summary_fig_dir, ref_break_dates=ref_bp_dates, export_pdf=export_pdf)
        if CYCLE_RECESSION_CONFIG.plot_cycle_mrc:
            _plot_cycle_mrc_and_bootstrap(
                mrc_all=mrc_all, ets_dd=ets_dd, pct_stats=pct_stats,
                boot_gw=boot_gw, gw_pct=gw_pct, gw_bc=gw_bc,
                q75_river=q75_river, q_min_obs=q_min_obs,
                river_name=river_name, cycles_summary_dir=summary_fig_dir, export_pdf=export_pdf,
            )
        if CYCLE_RECESSION_CONFIG.plot_cycle_gallery:
            _plot_cycle_gallery(cdf, daily, river_name, summary_fig_dir, export_pdf=export_pdf)

    ets_gw_bf = bfast_map.get("Alpha_Cycle_ETS_GW", {})
    ets_med_bf = bfast_map.get("Alpha_Cycle_ETS_Med", {})
    eck_bf = bfast_map.get("Alpha_Cycle_Eckhardt", {})
    bf_eck_bf = bfast_map.get("Mean_Cycle_Baseflow_Eckhardt", {})
    bfi_eck_bf = bfast_map.get("Cycle_BFI_Eckhardt_%", {})
    bf_q_bf = bfast_map.get("Mean_Cycle_Baseflow_RecCurve", {})
    bfi_rc_bf = bfast_map.get("Cycle_BFI_RecCurve_%", {})
    pinned_cycles = int((cdf["Cycle_BFI_RecCurve_%"] < cdf["Cycle_BFI_Eckhardt_%"] - 20.0).sum()) if not cdf.empty else 0
    backward_pinning_warn = bool(pinned_cycles > 0)

    print(
        f"✔ Cycle-based recession analysis (Stage 7B): {len(cdf)} cycles ({mrc_param_row['Cycles_Good_R2ge070']} Good, "
        f"{mrc_param_row['Cycles_Crossing_WY_Boundary']} crossing WY boundary) | "
        f"Cycle MRC α={mrc_param_row['Cycle_MRC_All_Alpha']:.4f}/d "
        f"(Spring={mrc_param_row['Cycle_MRC_Spring_Alpha']:.4f}, Autumn={mrc_param_row['Cycle_MRC_Autumn_Alpha']:.4f}) | "
        f"Cycle ETS P25 α_GW={mrc_param_row['Cycle_ETS_P25_Alpha_GW']:.4f}/d (b={mrc_param_row['Cycle_ETS_P25_BN_b']:.2f}) | "
        f"Cycle MK: ETS_GW={ets_gw_bf.get('MK_Trend_Direction', 'N/A')}, Macro_Eck={eck_bf.get('MK_Trend_Direction', 'N/A')}"
    )

    return {
        "Status": "Success",
        "Cycles_Analyzed": int(len(cdf)),
        "Cycles_Good": int(mrc_param_row["Cycles_Good_R2ge070"]),
        "Cycles_Crossing_WY_Boundary": int(mrc_param_row["Cycles_Crossing_WY_Boundary"]),
        "Median_Cycle_Alpha_Eckhardt": float(cdf["Alpha_Cycle_Eckhardt"].median()),
        "Median_Cycle_Alpha_RawEnv": float(cdf["Alpha_Cycle_RawEnv"].median()),
        "Median_Cycle_Alpha_ETS_GW": float(cdf["Alpha_Cycle_ETS_GW"].median()),
        "Median_Cycle_BFI_RecCurve_%": float(cdf["Cycle_BFI_RecCurve_%"].median()),
        "Median_Cycle_BFI_Eckhardt_%": float(cdf["Cycle_BFI_Eckhardt_%"].median()),
        "Cycle_MRC_All_Alpha": mrc_param_row["Cycle_MRC_All_Alpha"],
        "Cycle_MRC_Boot_BC_CI_5": mrc_param_row["Cycle_MRC_All_BC_CI_5"],
        "Cycle_MRC_Boot_BC_CI_95": mrc_param_row["Cycle_MRC_All_BC_CI_95"],
        "Cycle_ETS_GW_Boot_BC_CI_5": mrc_param_row["Cycle_ETS_GW_Boot_BC_CI_5"],
        "Cycle_ETS_GW_Boot_BC_CI_95": mrc_param_row["Cycle_ETS_GW_Boot_BC_CI_95"],
        "Cycle_MRC_All_R2_Log": mrc_param_row["Cycle_MRC_All_R2_Log"],
        "Cycle_MRC_All_NSE": mrc_param_row["Cycle_MRC_All_NSE"],
        "Cycle_MRC_Spring_Alpha": mrc_param_row["Cycle_MRC_Spring_Alpha"],
        "Cycle_MRC_Spring_NSE": mrc_param_row["Cycle_MRC_Spring_NSE"],
        "Cycle_MRC_Autumn_Alpha": mrc_param_row["Cycle_MRC_Autumn_Alpha"],
        "Cycle_MRC_Autumn_NSE": mrc_param_row["Cycle_MRC_Autumn_NSE"],
        "Cycle_ETS_P25_Alpha_GW": mrc_param_row["Cycle_ETS_P25_Alpha_GW"],
        "Cycle_ETS_P25_BN_b": mrc_param_row["Cycle_ETS_P25_BN_b"],
        "Cycle_ETS_P25_BN_R2": mrc_param_row["Cycle_ETS_P25_BN_R2"],
        "Cycle_ETS_P25_BN_Reliability": mrc_param_row["Cycle_ETS_P25_BN_Reliability"],
        "Summary_Figures_Dir": str(summary_fig_dir),
        "Recession_Cycles_Dir": str(cycles_fig_dir),
        "Cycle_BFAST_ETS_GW_MK_Trend": ets_gw_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_ETS_GW_MK_p": ets_gw_bf.get("MK_p_Deseas", np.nan),
        "Cycle_BFAST_ETS_GW_Pettitt_p": ets_gw_bf.get("Pettitt_p_value", np.nan),
        "Cycle_BFAST_ETS_Med_MK_Trend": ets_med_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_ETS_Med_Pettitt_p": ets_med_bf.get("Pettitt_p_value", np.nan),
        "Cycle_BFAST_Macro_Eck_MK_Trend": eck_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_ETS_GW_LvlStep": ets_gw_bf.get("LevelShift_Breakpoints", ""),
        "Cycle_BFAST_ETS_Med_LvlStep": ets_med_bf.get("LevelShift_Breakpoints", ""),
        "Pinned_Cycles_Count": pinned_cycles,
        "Backward_Pinning_Warning": backward_pinning_warn,
        "Cycle_BFAST_Baseflow_Eckhardt_LvlStep": bf_eck_bf.get("LevelShift_Breakpoints", ""),
        "Cycle_BFAST_Baseflow_Eckhardt_MK_Trend": bf_eck_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_BFI_Eckhardt_MK_Trend": bfi_eck_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_Baseflow_RecCurve_LvlStep": bf_q_bf.get("LevelShift_Breakpoints", ""),
        "Cycle_BFAST_Baseflow_RecCurve_MK_Trend": bf_q_bf.get("MK_Trend_Direction", ""),
        "Cycle_BFAST_BFI_RecCurve_MK_Trend": bfi_rc_bf.get("MK_Trend_Direction", ""),
    }
