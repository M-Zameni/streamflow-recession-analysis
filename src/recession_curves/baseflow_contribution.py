"""
Stage 6: Ephemeral-Safe Full-Year Baseflow Separation (7-Method Modern Ensemble),
Xie et al. (2020) / baseflowx Strict-Baseflow Ranking, Parametric/Structural CI,
and Objective Non-Circular Recession Classification (v14).

Methods (all strictly enforcing 0 <= Q_b(t) <= Q(t) on Q > 0 runs; Q_b = 0 on dry days):
  1. RecCurve_Linear      — Collischonn & Fan (2013) linear backward recession curve (b=1;
                            linear special case of Wittenberg 1999) + 90% k_GW CI
  2. Wittenberg_Nonlinear — True nonlinear Wittenberg (1999, Hydrol. Process. 13:715–726)
                            backward recession separation (-dQ/dt = a_env * Q^b_env)
  3. Eckhardt             — Eckhardt (2005) filter with coupled Q>0 Collischonn–Fan BFI_max + CI
  4. Chapman_Maxwell      — Chapman & Maxwell (1996) filter using k_GW
  5. LyneHollick_RecCal   — Recession-Calibrated Lyne–Hollick (3-pass β* solved so slowflow
                            AR(1) decay matches catchment ETS k_GW; cf. Lyne & Hollick 1979)
  6. UKIH                 — Institute of Hydrology (1980) 5-day smoothed-minima graphical method
  7. Lyne_Hollick         — Lyne & Hollick (1979) 3-pass recursive digital filter (beta = 0.925)
  (+ uncoupled Eckhardt_Fixed_BFImax080 diagnostic reference)
"""

from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from .alpha_estimation import compute_error_metrics
from .config import ANALYSIS_CONFIG, INPUT_CONFIG, PLOTTING_CONFIG, SEPARATION_CONFIG

DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


FIGURE_DPI = PLOTTING_CONFIG.figure_dpi
FIT_QUALITY_R2_THRESHOLD = ANALYSIS_CONFIG.fit_quality_r2_threshold


def _safe_legend(ax, **kwargs) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(**kwargs)


def integrate_trapezoid(values, dx: float = 1.0) -> float:
    arr = np.asarray(values, dtype=float)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(arr, dx=dx))
    return float(np.trapz(arr, dx=dx))


def _continuous_strictly_positive_runs(dates: pd.Series, flow: pd.Series) -> list[np.ndarray]:
    """
    Contiguous daily segments with finite, STRICTLY POSITIVE Q > 0.
    Splitting at Q == 0 ensures dry days in intermittent/ephemeral rivers stay Q_b = 0
    without propagating zeros backward across the preceding wet season.
    """
    d_arr = pd.to_datetime(dates, errors="coerce").to_numpy()
    q_arr = pd.to_numeric(flow, errors="coerce").to_numpy(dtype=float)
    valid = pd.notna(dates).to_numpy() & np.isfinite(q_arr) & (q_arr > 0)

    runs, cur = [], []
    for i in range(len(q_arr)):
        if not valid[i]:
            if cur:
                runs.append(np.asarray(cur, dtype=int))
                cur = []
            continue
        if cur and (pd.Timestamp(d_arr[i]).date() - pd.Timestamp(d_arr[cur[-1]]).date()).days != 1:
            runs.append(np.asarray(cur, dtype=int))
            cur = []
        cur.append(i)
    if cur:
        runs.append(np.asarray(cur, dtype=int))
    return runs


def identify_strict_baseflow_days(dates: pd.Series, q: np.ndarray) -> np.ndarray:
    """Xie et al. (2020, JoH 583:124628) objective strict baseflow day identification."""
    q = np.asarray(q, dtype=float)
    n = len(q)
    strict = np.zeros(n, dtype=bool)
    d_ser = pd.to_datetime(dates, errors="coerce")
    d_arr = d_ser.to_numpy()
    valid = np.isfinite(q) & (q > 0) & d_ser.notna().to_numpy()
    if int(valid.sum()) < 20:
        return strict

    q90 = float(np.percentile(q[valid], 90))
    for i in range(3, n - 1):
        if not (valid[i - 3] and valid[i - 2] and valid[i - 1] and valid[i] and valid[i + 1]):
            continue
        if (pd.Timestamp(d_arr[i + 1]).date() - pd.Timestamp(d_arr[i - 3]).date()).days != 4:
            continue
        if q[i] > q90:
            continue
        if q[i - 2] <= q[i - 3] * 1.01 and q[i - 1] <= q[i - 2] * 1.01 and q[i] <= q[i - 1] * 1.01:
            drop_prev = (q[i - 1] - q[i]) / max(q[i - 1], 1e-9)
            drop_next = (q[i] - q[i + 1]) / max(q[i], 1e-9)
            rise_next = (q[i + 1] - q[i]) / max(q[i], 1e-9)
            if drop_prev <= 0.10 and drop_next <= 0.10 and rise_next <= 0.15:
                strict[i] = True
    return strict


def backward_recession_linear_1d(q: np.ndarray, a: float, warmup: int = 30) -> np.ndarray:
    """Collischonn & Fan (2013) linear backward recession-curve separation (b=1 case of Wittenberg 1999)."""
    q = np.asarray(q, dtype=float)
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    if not (0.0 < a < 1.0):
        return np.clip(q.copy(), 0.0, None)
    pad = min(warmup, n - 1)
    if pad > 0:
        right_end = n - 2 - pad
        right_pad = q[n - 2:right_end:-1] if right_end >= 0 else q[n - 2::-1]
        q_pad = np.concatenate([q, right_pad])
    else:
        q_pad = q.copy()
    b_pad = np.empty(len(q_pad), dtype=float)
    b_pad[-1] = max(0.0, q_pad[-1])
    for i in range(len(q_pad) - 2, -1, -1):
        b_pad[i] = min(q_pad[i], b_pad[i + 1] / a)
    return np.clip(b_pad[:n], 0.0, q)


def wittenberg_nonlinear_1d(q: np.ndarray, a_nl: float, b_nl: float, warmup: int = 30) -> np.ndarray:
    """
    Nonlinear Wittenberg (1999, Hydrol. Process. 13:715–726) backward recession separation.
    Storage-discharge form S = c * Q^d with dS/dt = -Q gives -dQ/dt = (1/(c*d)) * Q^(2-d) = a_nl * Q^b_nl,
    so b_nl = 2 - d and c = 1 / (a_nl * (2 - b_nl)). Integrating 1 day backward yields
    Q_b(t-1) = [Q_b(t)^(1 - b_nl) - a_nl * (b_nl - 1)]^(1 / (1 - b_nl)), algebraically identical to Wittenberg Eq. (7).
    """
    q = np.asarray(q, dtype=float)
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    if not (np.isfinite(a_nl) and np.isfinite(b_nl) and a_nl > 0):
        return np.clip(q.copy(), 0.0, None)
    if abs(b_nl - 1.0) < 1e-3:
        return backward_recession_linear_1d(q, float(np.clip(np.exp(-a_nl), 0.50, 0.999)), warmup=warmup)
    b_eff = float(np.clip(b_nl, 0.50, 1.95))
    p = 1.0 - b_eff

    pad = min(warmup, n - 1)
    if pad > 0:
        right_end = n - 2 - pad
        right_pad = q[n - 2:right_end:-1] if right_end >= 0 else q[n - 2::-1]
        q_pad = np.concatenate([q, right_pad])
    else:
        q_pad = q.copy()

    b_pad = np.empty(len(q_pad), dtype=float)
    b_pad[-1] = max(1e-6, q_pad[-1])
    for i in range(len(q_pad) - 2, -1, -1):
        val = (max(b_pad[i + 1], 1e-6) ** p) - a_nl * (b_eff - 1.0)
        b_prev = q_pad[i] if val <= 1e-12 else (val ** (1.0 / p))
        b_pad[i] = min(q_pad[i], max(0.0, b_prev))
    return np.clip(b_pad[:n], 0.0, q)


def eckhardt_filter_1d(q: np.ndarray, a: float, bfi_max: float, warmup: int = 30) -> np.ndarray:
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    pad = min(warmup, n - 1)
    q_pad = np.concatenate([q[pad:0:-1], q]) if pad > 0 else q
    b_pad = np.empty(len(q_pad), dtype=float)
    b_pad[0] = min(q_pad[0], q_pad[0] * bfi_max)
    denom = 1.0 - a * bfi_max
    c1 = (1.0 - bfi_max) * a / denom
    c2 = (1.0 - a) * bfi_max / denom
    for i in range(1, len(q_pad)):
        b_pad[i] = min(q_pad[i], max(0.0, c1 * b_pad[i - 1] + c2 * q_pad[i]))
    return np.clip(b_pad[pad:], 0.0, q)


def chapman_maxwell_filter_1d(q: np.ndarray, a: float, warmup: int = 30) -> np.ndarray:
    """
    Chapman & Maxwell (1996) one-parameter recursive digital baseflow filter:
        Q_b(t) = (a / (2 - a)) * Q_b(t - 1) + ((1 - a) / (2 - a)) * Q(t)
    Algebraically equivalent to Eckhardt (2005) with BFI_max = 0.50; exactly tracks
    pure exponential decay Q(t) = a * Q(t - 1) when initialized on the recession curve.
    """
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    pad = min(warmup, n - 1)
    q_pad = np.concatenate([q[pad:0:-1], q]) if pad > 0 else q
    b_pad = np.empty(len(q_pad), dtype=float)
    b_pad[0] = min(q_pad[0], 0.5 * q_pad[0])
    denom = 2.0 - a
    c1 = a / denom
    c2 = (1.0 - a) / denom
    for i in range(1, len(q_pad)):
        b_pad[i] = min(q_pad[i], max(0.0, c1 * b_pad[i - 1] + c2 * q_pad[i]))
    return np.clip(b_pad[pad:], 0.0, q)


def lyne_hollick_filter_1d(
    q: np.ndarray,
    beta: float = SEPARATION_CONFIG.lyne_hollick_alpha,
    passes: int = SEPARATION_CONFIG.lyne_hollick_passes,
    warmup: int = 30,
) -> np.ndarray:
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    pad = min(warmup, n - 1)
    if pad > 0:
        left_pad = q[pad:0:-1]
        right_end = n - 2 - pad
        right_pad = q[n - 2:right_end:-1] if right_end >= 0 else q[n - 2::-1]
        q_pad = np.concatenate([left_pad, q, right_pad])
    else:
        q_pad = q.copy()

    b = q_pad.copy()
    for p in range(passes):
        qf = np.zeros(len(b), dtype=float)
        if p % 2 == 0:
            for i in range(1, len(b)):
                qf[i] = max(0.0, beta * qf[i - 1] + 0.5 * (1.0 + beta) * (b[i] - b[i - 1]))
        else:
            for i in range(len(b) - 2, -1, -1):
                qf[i] = max(0.0, beta * qf[i + 1] + 0.5 * (1.0 + beta) * (b[i] - b[i + 1]))
        b = np.clip(b - qf, 0.0, q_pad)
    return np.clip(b[pad:pad + n], 0.0, q)


def lyne_hollick_reccal_1d(
    q: np.ndarray,
    k_target: float,
    passes: int = SEPARATION_CONFIG.lh_reccal_passes,
    warmup: int = 30,
) -> tuple[np.ndarray, float]:
    """Recession-calibrated 3-pass Lyne–Hollick (1979) filter: solves β* so slowflow AR(1) decay matches ETS k_GW."""
    q = np.asarray(q, dtype=float)
    if len(q) < 10 or not (0.50 < k_target < 0.999):
        return lyne_hollick_filter_1d(q, beta=SEPARATION_CONFIG.lyne_hollick_alpha, passes=passes, warmup=warmup), SEPARATION_CONFIG.lyne_hollick_alpha

    lo_b, hi_b = SEPARATION_CONFIG.lh_reccal_beta_bounds

    def objective(alpha_vl: float) -> float:
        b = lyne_hollick_filter_1d(q, beta=float(alpha_vl), passes=passes, warmup=warmup)
        dec = (b[1:] < b[:-1]) & (b[:-1] > 1e-6)
        if int(dec.sum()) < 5:
            return 1.0
        k_est = float(np.median(b[1:][dec] / b[:-1][dec]))
        return (k_est - k_target) ** 2

    res = minimize_scalar(objective, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-3})
    alpha_opt = float(res.x)
    b_opt = lyne_hollick_filter_1d(q, beta=alpha_opt, passes=passes, warmup=warmup)
    return np.clip(b_opt, 0.0, q), alpha_opt


def ukih_filter_1d(q: np.ndarray, block: int = SEPARATION_CONFIG.ukih_block_days) -> np.ndarray:
    n = len(q)
    if n == 0:
        return np.array([], dtype=float)
    n_blocks = n // block
    if n_blocks < 3:
        return np.minimum(q, float(np.min(q)))

    mins_idx = [k * block + int(np.argmin(q[k * block:(k + 1) * block])) for k in range(n_blocks)]
    mins_val = [float(q[idx]) for idx in mins_idx]
    tp_idx, tp_val = [], []
    for k in range(1, len(mins_val) - 1):
        if 0.9 * mins_val[k] <= mins_val[k - 1] and 0.9 * mins_val[k] <= mins_val[k + 1]:
            tp_idx.append(mins_idx[k])
            tp_val.append(mins_val[k])
    if len(tp_idx) < 2:
        tp_idx, tp_val = mins_idx, mins_val
    return np.clip(np.interp(np.arange(n, dtype=float), tp_idx, tp_val), 0.0, q)


def run_full_record_separation(
    working: pd.DataFrame,
    alpha_gw: float,
    alpha_ci_5: float | None = None,
    alpha_ci_95: float | None = None,
    gw_bn_a: float | None = None,
    gw_bn_b: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    n = len(working)
    pos_runs = _continuous_strictly_positive_runs(working["Date"], working["Streamflow"])
    q_full = working["Streamflow"].to_numpy(dtype=float)
    zero_mask = np.isfinite(q_full) & (q_full == 0)

    if not np.isfinite(alpha_gw) or alpha_gw <= 0:
        alpha_gw = SEPARATION_CONFIG.fallback_alpha_per_day
    a_main = float(np.clip(np.exp(-alpha_gw), 0.50, 0.999))
    a_low = float(np.clip(np.exp(-alpha_ci_95), 0.50, 0.999)) if (alpha_ci_95 is not None and np.isfinite(alpha_ci_95) and alpha_ci_95 > 0) else a_main
    a_high = float(np.clip(np.exp(-alpha_ci_5), 0.50, 0.999)) if (alpha_ci_5 is not None and np.isfinite(alpha_ci_5) and alpha_ci_5 > 0) else a_main

    warmup = SEPARATION_CONFIG.filter_warmup_days

    def _global_cf_bfi_max(a_val: float) -> float:
        if not pos_runs or not (0.0 < a_val < 1.0):
            return SEPARATION_CONFIG.eckhardt_bfi_max_fallback
        num_b = den_q = 0.0
        for r_idx in pos_runs:
            q_s = q_full[r_idx]
            if len(q_s) < 2:
                continue
            b_bk = backward_recession_linear_1d(q_s, a_val, warmup=warmup)
            num_b += float(np.sum(b_bk))
            den_q += float(np.sum(q_s))
        return float(np.clip(num_b / den_q, 0.05, 0.95)) if den_q > 0 else SEPARATION_CONFIG.eckhardt_bfi_max_fallback

    if SEPARATION_CONFIG.eckhardt_bfi_max_method == "collischonn_fan" and pos_runs:
        bfi_max = _global_cf_bfi_max(a_main)
        bfi_max_at_a_low = _global_cf_bfi_max(a_low)
        bfi_max_at_a_high = _global_cf_bfi_max(a_high)
    else:
        bfi_max = bfi_max_at_a_low = bfi_max_at_a_high = SEPARATION_CONFIG.eckhardt_bfi_max_fallback

    delta = SEPARATION_CONFIG.eckhardt_bfi_max_sensitivity_delta
    bfi_max_env_low = float(np.clip(min(bfi_max_at_a_low, bfi_max_at_a_high) - delta, 0.05, 0.95))
    bfi_max_env_high = float(np.clip(max(bfi_max_at_a_low, bfi_max_at_a_high) + delta, 0.05, 0.95))
    bfi_max_fixed = SEPARATION_CONFIG.eckhardt_bfi_max_fallback

    has_nl = (gw_bn_a is not None and gw_bn_b is not None and np.isfinite(gw_bn_a) and np.isfinite(gw_bn_b) and gw_bn_a > 0)

    out_keys = [
        "Q_Base_RecCurve_Linear", "Q_Base_RecCurve_Linear_Low", "Q_Base_RecCurve_Linear_High",
        "Q_Base_Wittenberg_Nonlinear",
        "Q_Base_Eckhardt", "Q_Base_Eckhardt_Low", "Q_Base_Eckhardt_High", "Q_Base_Eckhardt_Fixed080",
        "Q_Base_ChapmanMaxwell", "Q_Base_LH_RecCal", "Q_Base_LyneHollick", "Q_Base_UKIH",
    ]
    out = {k: np.full(n, np.nan, dtype=float) for k in out_keys}
    if zero_mask.any():
        for k in out_keys:
            out[k][zero_mask] = 0.0

    lh_reccal_beta_star = SEPARATION_CONFIG.lyne_hollick_alpha
    if pos_runs:
        longest_run = max(pos_runs, key=len)
        if len(longest_run) >= 15:
            _, lh_reccal_beta_star = lyne_hollick_reccal_1d(q_full[longest_run], k_target=a_main, warmup=warmup)

    for idx in pos_runs:
        q_seg = q_full[idx]
        w_main = backward_recession_linear_1d(q_seg, a_main, warmup=warmup)
        w_c1 = backward_recession_linear_1d(q_seg, a_low, warmup=warmup)
        w_c2 = backward_recession_linear_1d(q_seg, a_high, warmup=warmup)
        out["Q_Base_RecCurve_Linear"][idx] = w_main
        out["Q_Base_RecCurve_Linear_Low"][idx] = np.minimum.reduce([w_main, w_c1, w_c2])
        out["Q_Base_RecCurve_Linear_High"][idx] = np.maximum.reduce([w_main, w_c1, w_c2])

        out["Q_Base_Wittenberg_Nonlinear"][idx] = (
            wittenberg_nonlinear_1d(q_seg, float(gw_bn_a), float(gw_bn_b), warmup=warmup) if has_nl else w_main
        )

        eck_main = eckhardt_filter_1d(q_seg, a_main, bfi_max, warmup=warmup)
        out["Q_Base_Eckhardt"][idx] = eck_main
        corners = [
            eck_main,
            eckhardt_filter_1d(q_seg, a_low, bfi_max_at_a_low, warmup=warmup),
            eckhardt_filter_1d(q_seg, a_high, bfi_max_at_a_high, warmup=warmup),
            eckhardt_filter_1d(q_seg, a_high, bfi_max_env_low, warmup=warmup),
            eckhardt_filter_1d(q_seg, a_low, bfi_max_env_low, warmup=warmup),
            eckhardt_filter_1d(q_seg, a_high, bfi_max_env_high, warmup=warmup),
            eckhardt_filter_1d(q_seg, a_low, bfi_max_env_high, warmup=warmup),
        ]
        out["Q_Base_Eckhardt_Low"][idx] = np.minimum.reduce(corners)
        out["Q_Base_Eckhardt_High"][idx] = np.maximum.reduce(corners)
        out["Q_Base_Eckhardt_Fixed080"][idx] = eckhardt_filter_1d(q_seg, a_main, bfi_max_fixed, warmup=warmup)

        out["Q_Base_ChapmanMaxwell"][idx] = chapman_maxwell_filter_1d(q_seg, a_main, warmup=warmup)
        out["Q_Base_LH_RecCal"][idx] = lyne_hollick_filter_1d(q_seg, beta=lh_reccal_beta_star, passes=SEPARATION_CONFIG.lh_reccal_passes, warmup=warmup)
        out["Q_Base_LyneHollick"][idx] = lyne_hollick_filter_1d(q_seg, warmup=warmup)
        out["Q_Base_UKIH"][idx] = ukih_filter_1d(q_seg)

    sep_df = pd.DataFrame({
        "Date": working["Date"],
        "Year": pd.to_datetime(working["Date"], errors="coerce").dt.year,
        "Streamflow": q_full,
        **out,
    })
    sep_df["Q_Quick_RecCurve_Linear"] = sep_df["Streamflow"] - sep_df["Q_Base_RecCurve_Linear"]
    sep_df["Q_Quick_Eckhardt"] = sep_df["Streamflow"] - sep_df["Q_Base_Eckhardt"]

    meta = {
        "a_recession": a_main, "bfi_max_estimated": bfi_max,
        "a_ci_low": a_low, "a_ci_high": a_high,
        "lh_reccal_beta_star": lh_reccal_beta_star,
        "gw_bn_a": float(gw_bn_a) if has_nl else np.nan,
        "gw_bn_b": float(gw_bn_b) if has_nl else np.nan,
    }
    return sep_df, meta


def plot_recession_fit(
    dates_rec, q_rec, q_base_rec, dates_late, q_late, alpha, alpha_se, log_q0, fit_r2, rmse, bf_percent, interval_id, river_name, output_directory,
) -> None:
    t_late = np.arange(len(q_late), dtype=float)
    q_fit = np.exp(log_q0 - alpha * t_late)
    safe_id = str(interval_id).replace(os.sep, "_")
    scales = ("linear", "log") if PLOTTING_CONFIG.include_log_plots else ("linear",)
    for scale in scales:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        ax.plot(dates_rec, q_rec, color="gray", linewidth=1.3, label="Observed recession")
        ax.plot(dates_rec, q_base_rec, color="seagreen", linewidth=1.6, linestyle="-.", label="Eckhardt baseflow")
        ax.plot(dates_late, q_late, color="navy", linewidth=2.3, label="Recession window")
        ax.plot(dates_late, q_fit, color="crimson", linestyle="--", linewidth=1.8, label="Exponential fit")
        ax.axvline(dates_late.iloc[0], color="red", ls=":", lw=1.1)
        ax.axvline(dates_late.iloc[-1], color="purple", ls=":", lw=1.1)
        if scale == "log":
            ax.set_yscale("log")
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT}, log scale)")
        else:
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")
        ax.set_xlabel("Date")
        ax.set_title(f"{river_name} – Recession Curve {interval_id} ({scale.capitalize()})")
        ax.grid(True, which="both", alpha=0.35)
        _safe_legend(ax, loc="upper right", fontsize=8.2)
        se_str = f" ± {alpha_se:.4f}" if np.isfinite(alpha_se) else ""
        ax.text(0.02, 0.05, f"$\\alpha$ = {alpha:.4f}{se_str} d$^{{-1}}$\n$R^2_{{log}}$ = {fit_r2:.3f} | RMSE = {rmse:.2f} {DISCHARGE_UNIT}\nEvent BF% = {bf_percent:.1f}%",
                transform=ax.transAxes, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.6"}, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(Path(output_directory) / f"Recession_{safe_id}_{scale}.png", dpi=FIGURE_DPI)
        plt.close(fig)


_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _assign_wy_series(dates: pd.Series, wy_start_month: int) -> pd.Series:
    dt = pd.to_datetime(dates, errors="coerce")
    if wy_start_month == 1:
        return dt.dt.year
    return pd.Series(np.where(dt.dt.month >= wy_start_month, dt.dt.year + 1, dt.dt.year), index=dates.index)


def plot_annual_baseflow(
    annual_df: pd.DataFrame,
    river_name: str,
    figures_directory: Path,
    wy_start_month: int = 10,
) -> None:
    if annual_df.empty:
        return
    plot_df = annual_df[annual_df["Complete_Water_Year"]].copy() if ("Complete_Water_Year" in annual_df.columns and annual_df["Complete_Water_Year"].any()) else annual_df.copy()
    x_col = "Water_Year" if "Water_Year" in plot_df.columns else "Year"
    fig, ax = plt.subplots(figsize=(12, 5.5))
    if "BFI_RecCurve_Linear_%" in plot_df.columns:
        ax.fill_between(plot_df[x_col], plot_df["BFI_RecCurve_Linear_Low_%"], plot_df["BFI_RecCurve_Linear_High_%"], color="steelblue", alpha=0.16, label="Linear RecCurve 90% k_GW CI")
        ax.plot(plot_df[x_col], plot_df["BFI_RecCurve_Linear_%"], "o-", color="navy", lw=2.1, label="Linear RecCurve (Collischonn–Fan 2013)")
    if "BFI_Wittenberg_Nonlinear_%" in plot_df.columns:
        ax.plot(plot_df[x_col], plot_df["BFI_Wittenberg_Nonlinear_%"], "p--", color="#8b0000", lw=1.4, alpha=0.85, label="Nonlinear Wittenberg (1999)")
    ax.fill_between(plot_df[x_col], plot_df["BFI_Eckhardt_Low_%"], plot_df["BFI_Eckhardt_High_%"], color="forestgreen", alpha=0.12, label="Eckhardt parametric CI")
    ax.plot(plot_df[x_col], plot_df["BFI_Eckhardt_%"], "s-", color="darkgreen", lw=1.8, label="Eckhardt (2005)")
    if "BFI_LH_RecCal_%" in plot_df.columns:
        ax.plot(plot_df[x_col], plot_df["BFI_LH_RecCal_%"], "D-", color="purple", lw=1.5, alpha=0.88, label="LH-Cal (Recession-Calibrated β*)")
    ax.plot(plot_df[x_col], plot_df["BFI_ChapmanMaxwell_%"], "^--", color="teal", lw=1.3, alpha=0.80, label="Chapman–Maxwell (1996)")
    ax.plot(plot_df[x_col], plot_df["BFI_UKIH_%"], "v:", color="darkorange", lw=1.3, alpha=0.85, label="UKIH (1980)")
    ax.plot(plot_df[x_col], plot_df["BFI_LyneHollick_%"], "x-.", color="slategray", lw=1.2, alpha=0.80, label="Lyne–Hollick (1979)")
    m_lbl = _MONTH_NAMES[wy_start_month - 1]
    ax.set_xlabel(f"Water Year (Starts {m_lbl} 1)")
    ax.set_ylabel("Baseflow Index (BF%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{river_name} – Water-Year Baseflow Contribution (7-Method Modern Ensemble)")
    ax.grid(True, alpha=0.3)
    _safe_legend(ax, loc="best", fontsize=7.8, ncol=3)
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "BF_%.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_baseflow_separation_sample(sep_df: pd.DataFrame, river_name: str, figures_directory: Path) -> None:
    valid = sep_df.dropna(subset=["Date", "Streamflow", "Q_Base_RecCurve_Linear"]).copy()
    if valid.empty:
        return
    end_date = valid["Date"].max()
    start_date = max(valid["Date"].min(), end_date - pd.Timedelta(days=365 * 3))
    sub = valid[(valid["Date"] >= start_date) & (valid["Date"] <= end_date)]
    if len(sub) < 10:
        sub = valid

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True)
    ax0 = axes[0]
    ax0.plot(sub["Date"], sub["Streamflow"], color="black", lw=0.9, label="Total streamflow")
    ax0.fill_between(sub["Date"], 0, sub["Q_Base_RecCurve_Linear"], color="steelblue", alpha=0.22, label="Linear RecCurve baseflow (Collischonn–Fan 2013)")
    ax0.fill_between(sub["Date"], sub["Q_Base_RecCurve_Linear_Low"], sub["Q_Base_RecCurve_Linear_High"], color="navy", alpha=0.16, label="90% k_GW CI")
    ax0.plot(sub["Date"], sub["Q_Base_RecCurve_Linear"], color="navy", lw=1.35)
    ax0.plot(sub["Date"], sub["Q_Base_Wittenberg_Nonlinear"], color="#8b0000", ls=":", lw=1.25, label="Nonlinear Wittenberg (1999)")
    ax0.plot(sub["Date"], sub["Q_Base_LH_RecCal"], color="purple", ls="--", lw=1.25, alpha=0.85, label="LH-Cal (Recession-Calibrated β*)")
    q_max_sub = float(sub["Streamflow"].max()) if not sub["Streamflow"].empty else 1.0
    if np.isfinite(q_max_sub) and q_max_sub > 0:
        ax0.set_ylim(0.0, q_max_sub * 1.24)
    ax0.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")
    ax0.set_title(f"{river_name} – Full-Year Recession-Curve & Adaptive Baseflow Separation ({start_date.year}–{end_date.year})")
    ax0.grid(True, alpha=0.3)
    _safe_legend(ax0, loc="upper right", fontsize=8.0, ncol=2, framealpha=0.94)

    ax1 = axes[1]
    pos = sub[sub["Streamflow"] >= 0]
    ax1.plot(pos["Date"], pos["Streamflow"], color="0.70", lw=0.9, label="Total streamflow")
    ax1.plot(pos["Date"], pos["Q_Base_RecCurve_Linear"], color="navy", lw=1.3, label="Linear RecCurve")
    ax1.plot(pos["Date"], pos["Q_Base_Wittenberg_Nonlinear"], color="#8b0000", lw=1.15, ls=":", label="Wittenberg NL (1999)")
    ax1.plot(pos["Date"], pos["Q_Base_LH_RecCal"], color="purple", lw=1.2, ls="--", label="LH-Cal (β*)")
    ax1.plot(pos["Date"], pos["Q_Base_Eckhardt"], color="darkgreen", lw=1.2, ls="-.", label="Eckhardt (2005)")
    ax1.plot(pos["Date"], pos["Q_Base_ChapmanMaxwell"], color="teal", lw=1.1, ls=":", label="Chapman–Maxwell")
    ax1.plot(pos["Date"], pos["Q_Base_UKIH"], color="darkorange", lw=1.1, ls=":", label="UKIH (1980)")
    ax1.plot(pos["Date"], pos["Q_Base_LyneHollick"], color="slategray", lw=1.0, ls="-.", label="Lyne–Hollick")
    if PLOTTING_CONFIG.include_log_plots:
        ax1.set_yscale("log")
        ax1.set_ylabel(f"Discharge ({DISCHARGE_UNIT}, log scale)")
    else:
        ax1.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")
    ax1.set_xlabel("Date")
    if np.isfinite(q_max_sub) and q_max_sub > 0:
        ax1.set_ylim(0.0, q_max_sub * 1.18)
    ax1.set_title("7-Method Inter-Methodological Comparison (Linear Scale)")
    ax1.grid(True, which="both", alpha=0.3)
    _safe_legend(ax1, loc="upper right", fontsize=8.0, ncol=4, framealpha=0.94)
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Baseflow_Separation_Hydrograph.png", dpi=FIGURE_DPI)
    plt.close(fig)


def process_baseflow_contribution(
    river_name: str,
    data: pd.DataFrame,
    results_directory: Path,
    mrc_summary: dict | None = None,
    wy_start_month: int = 10,
    plot_recessions: bool = PLOTTING_CONFIG.plot_recession_curves,
    max_event_plots: int | None = PLOTTING_CONFIG.max_event_plots_per_river,
) -> dict:
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    shared_figures_dir = results_directory / "Figures" / "01_Shared_Figures"
    wy_figures_dir = results_directory / "Figures" / "03_Water_Year_Analysis"
    shared_figures_dir.mkdir(parents=True, exist_ok=True)
    wy_figures_dir.mkdir(parents=True, exist_ok=True)
    recession_figures_dir = shared_figures_dir / "Individual_Events" / "Recession_Curves"
    tables_directory.mkdir(parents=True, exist_ok=True)
    if plot_recessions:
        recession_figures_dir.mkdir(parents=True, exist_ok=True)

    alpha_file = tables_directory / "alpha_estimates.csv"
    intervals_file = tables_directory / "recession_intervals.csv"
    if not alpha_file.exists():
        raise FileNotFoundError(f"Alpha estimates file not found: {alpha_file}")
    if not intervals_file.exists():
        raise FileNotFoundError(f"Recession intervals file not found: {intervals_file}")

    alpha_df = pd.read_csv(alpha_file)
    intervals_df = pd.read_csv(intervals_file)

    working = data.reset_index(drop=True).copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")

    valid_alpha = (
        alpha_df[alpha_df["Status"].eq("Success")].copy()
        if (not alpha_df.empty and "Status" in alpha_df.columns)
        else pd.DataFrame()
    )

    alpha_gw = alpha_ci_5 = alpha_ci_95 = gw_bn_a = gw_bn_b = np.nan
    alpha_source_label = "Fallback"
    if mrc_summary:
        gw_a = mrc_summary.get("Alpha_GW_LowerEnvelope", np.nan)
        if np.isfinite(gw_a) and gw_a > 0:
            alpha_gw = float(gw_a)
            alpha_ci_5 = mrc_summary.get("GW_CI_5_percent", np.nan)
            alpha_ci_95 = mrc_summary.get("GW_CI_95_percent", np.nan)
            gw_bn_a = mrc_summary.get("GW_BN_a", np.nan)
            gw_bn_b = mrc_summary.get("GW_BN_b", np.nan)
            alpha_source_label = str(mrc_summary.get("GW_Envelope_Method", "BN_ETS_LowerEnvelope"))
        else:
            alpha_gw = mrc_summary.get("Alpha_MRC_TimeBased", np.nan)
            alpha_ci_5 = mrc_summary.get("CI_5_percent", np.nan)
            alpha_ci_95 = mrc_summary.get("CI_95_percent", np.nan)
            alpha_source_label = str(mrc_summary.get("MRC_Source", "Event_MRC"))
    if not np.isfinite(alpha_gw) and not valid_alpha.empty:
        alpha_gw = float(valid_alpha["Alpha"].median())
        alpha_source_label = "Median_Event_Alpha"
    if not np.isfinite(alpha_gw):
        alpha_gw = SEPARATION_CONFIG.fallback_alpha_per_day
        alpha_source_label = "Config_Fallback"

    sep_df, sep_meta = run_full_record_separation(
        working=working, alpha_gw=alpha_gw, alpha_ci_5=alpha_ci_5, alpha_ci_95=alpha_ci_95,
        gw_bn_a=gw_bn_a, gw_bn_b=gw_bn_b,
    )
    sep_df.insert(2, "Water_Year", _assign_wy_series(sep_df["Date"], wy_start_month))
    daily_sep_file = tables_directory / "daily_baseflow_separation.csv"
    sep_df.to_csv(daily_sep_file, index=False, encoding="utf-8-sig")

    q_valid_series = working["Streamflow"].dropna()
    q_valid_series = q_valid_series[q_valid_series > 0]
    q50_river = float(q_valid_series.quantile(SEPARATION_CONFIG.flow_state_low_quantile)) if not q_valid_series.empty else np.nan
    q75_river = float(q_valid_series.quantile(SEPARATION_CONFIG.flow_state_moderate_quantile)) if not q_valid_series.empty else np.nan

    strict_bf_mask = identify_strict_baseflow_days(working["Date"], working["Streamflow"].to_numpy(dtype=float))
    strict_bf_count = int(strict_bf_mask.sum())

    method_cols = [
        ("RecCurve_Linear", "Q_Base_RecCurve_Linear", "Collischonn & Fan (2013) / Linear Wittenberg"),
        ("Wittenberg_Nonlinear", "Q_Base_Wittenberg_Nonlinear", "Wittenberg (1999) Nonlinear"),
        ("Eckhardt", "Q_Base_Eckhardt", "Eckhardt (2005) + Q>0 CF BFI_max"),
        ("Chapman_Maxwell", "Q_Base_ChapmanMaxwell", "Chapman & Maxwell (1996)"),
        ("LyneHollick_RecCal", "Q_Base_LH_RecCal", "Lyne–Hollick (1979) Recession-Calibrated β*"),
        ("UKIH", "Q_Base_UKIH", "UKIH (1980) Smoothed Minima"),
        ("Lyne_Hollick", "Q_Base_LyneHollick", "Lyne & Hollick (1979) 3-Pass"),
        ("Eckhardt_Fixed_BFImax080", "Q_Base_Eckhardt_Fixed080", "Eckhardt (2005) Fixed BFI_max=0.80 Ref"),
    ]

    method_rows, method_bfi_values, method_kge_values = [], {}, {}
    valid_q_mask = sep_df["Streamflow"].notna() & (sep_df["Streamflow"] >= 0)
    total_q_vol = float(sep_df.loc[valid_q_mask, "Streamflow"].sum())
    q99_river = float(q_valid_series.quantile(0.99)) if not q_valid_series.empty else np.nan
    flood_q99_mask = valid_q_mask & (sep_df["Streamflow"] >= q99_river) if np.isfinite(q99_river) else np.zeros(len(sep_df), dtype=bool)

    for method_name, col, citation in method_cols:
        mask = valid_q_mask & sep_df[col].notna()
        q_sum = float(sep_df.loc[mask, "Streamflow"].sum())
        b_sum = float(sep_df.loc[mask, col].sum())
        bfi_pct = float(100.0 * b_sum / q_sum) if q_sum > 0 else np.nan
        method_bfi_values[method_name] = bfi_pct

        eval_mask = strict_bf_mask & mask.to_numpy()
        if int(eval_mask.sum()) >= 10:
            q_bf = sep_df.loc[eval_mask, "Streamflow"].to_numpy(dtype=float)
            b_bf = sep_df.loc[eval_mask, col].to_numpy(dtype=float)
            match_ratio = float(np.sum(b_bf) / np.sum(q_bf)) if np.sum(q_bf) > 0 else np.nan
            bf_err = compute_error_metrics(q_bf, b_bf)
        else:
            match_ratio = np.nan
            bf_err = {"RMSE": np.nan, "NRMSE_%": np.nan, "NSE": np.nan, "KGE": np.nan}
        method_kge_values[method_name] = bf_err["KGE"]

        param_note = np.nan
        if method_name in ("RecCurve_Linear", "Eckhardt", "Eckhardt_Fixed_BFImax080", "Chapman_Maxwell"):
            param_note = sep_meta["a_recession"]
        elif method_name == "LyneHollick_RecCal":
            param_note = sep_meta["lh_reccal_beta_star"]

        method_rows.append({
            "Method": method_name, "Reference": citation, "BFI_%": bfi_pct,
            "Filter_Parameter": param_note,
            "BFI_Max": (
                sep_meta["bfi_max_estimated"] if method_name == "Eckhardt"
                else (SEPARATION_CONFIG.eckhardt_bfi_max_fallback if method_name == "Eckhardt_Fixed_BFImax080" else np.nan)
            ),
            "Strict_BF_Days": strict_bf_count,
            "Strict_BF_Match_Ratio": match_ratio,
            "Strict_BF_RMSE": bf_err["RMSE"],
            "Strict_BF_NRMSE_%": bf_err["NRMSE_%"],
            "Strict_BF_NSE": bf_err["NSE"],
            "Strict_BF_KGE": bf_err["KGE"],
            "Flood_Top1Pct_Max_Ratio": (
                float((sep_df.loc[flood_q99_mask & mask, col] / sep_df.loc[flood_q99_mask & mask, "Streamflow"]).max())
                if int((flood_q99_mask & mask).sum()) > 0 else np.nan
            ),
            "Flood_Top1Pct_Overshoot80_Days": (
                int(((sep_df.loc[flood_q99_mask & mask, col] / sep_df.loc[flood_q99_mask & mask, "Streamflow"]) >= 0.80).sum())
                if int((flood_q99_mask & mask).sum()) > 0 else 0
            ),
        })

    witt_low_mask = valid_q_mask & sep_df["Q_Base_RecCurve_Linear_Low"].notna()
    witt_high_mask = valid_q_mask & sep_df["Q_Base_RecCurve_Linear_High"].notna()
    bfi_reclin_low = float(100.0 * sep_df.loc[witt_low_mask, "Q_Base_RecCurve_Linear_Low"].sum() / total_q_vol) if total_q_vol > 0 else np.nan
    bfi_reclin_high = float(100.0 * sep_df.loc[witt_high_mask, "Q_Base_RecCurve_Linear_High"].sum() / total_q_vol) if total_q_vol > 0 else np.nan

    eck_low_mask = valid_q_mask & sep_df["Q_Base_Eckhardt_Low"].notna()
    eck_high_mask = valid_q_mask & sep_df["Q_Base_Eckhardt_High"].notna()
    bfi_eck_low = float(100.0 * sep_df.loc[eck_low_mask, "Q_Base_Eckhardt_Low"].sum() / total_q_vol) if total_q_vol > 0 else np.nan
    bfi_eck_high = float(100.0 * sep_df.loc[eck_high_mask, "Q_Base_Eckhardt_High"].sum() / total_q_vol) if total_q_vol > 0 else np.nan

    distinct_methods = (
        "RecCurve_Linear", "Wittenberg_Nonlinear", "Eckhardt",
        "Chapman_Maxwell", "LyneHollick_RecCal", "UKIH", "Lyne_Hollick",
    )
    bfi_arr = np.asarray([method_bfi_values[m] for m in distinct_methods if np.isfinite(method_bfi_values[m])], dtype=float)
    bfi_ens_mean = float(np.mean(bfi_arr)) if len(bfi_arr) else np.nan
    bfi_ens_std = float(np.std(bfi_arr, ddof=1)) if len(bfi_arr) > 1 else np.nan
    bfi_ens_spread = float(np.max(bfi_arr) - np.min(bfi_arr)) if len(bfi_arr) else np.nan

    kge_ranked = sorted(
        [(m, method_kge_values[m]) for m in distinct_methods if np.isfinite(method_kge_values[m])],
        key=lambda x: x[1], reverse=True,
    )
    best_strict_method = kge_ranked[0][0] if kge_ranked else "RecCurve_Linear"
    best_strict_kge = kge_ranked[0][1] if kge_ranked else np.nan
    rank_map = {m: idx + 1 for idx, (m, _) in enumerate(kge_ranked)}

    method_summary_df = pd.DataFrame(method_rows)
    method_summary_df["Strict_BF_KGE_Rank"] = method_summary_df["Method"].map(rank_map)
    ci_low_map = {"RecCurve_Linear": bfi_reclin_low, "Eckhardt": bfi_eck_low}
    ci_high_map = {"RecCurve_Linear": bfi_reclin_high, "Eckhardt": bfi_eck_high}
    ci_basis_map = {
        "RecCurve_Linear": "90% WY-Block Bootstrap k_GW",
        "Eckhardt": "Coupled k_GW CI & CF BFI_max ±0.05",
    }
    method_summary_df["Parametric_CI_Low_%"] = method_summary_df["Method"].map(ci_low_map)
    method_summary_df["Parametric_CI_High_%"] = method_summary_df["Method"].map(ci_high_map)
    method_summary_df["Parametric_CI_Basis"] = method_summary_df["Method"].map(ci_basis_map).fillna("")
    method_summary_df["Included_In_7Method_Summary"] = method_summary_df["Method"].isin(distinct_methods)
    method_summary_df.to_csv(tables_directory / "baseflow_method_summary.csv", index=False, encoding="utf-8-sig")

    interval_lookup = (
        intervals_df.set_index("Interval_ID")
        if (not intervals_df.empty and "Interval_ID" in intervals_df.columns)
        else pd.DataFrame()
    )

    records, plotted = [], 0
    q_valid_arr = q_valid_series.to_numpy(dtype=float)

    for _, row in valid_alpha.iterrows():
        interval_id = row["Interval_ID"]
        bf_start = int(float(row["Baseflow_Start_Index"]))
        bf_end = int(float(row["Baseflow_End_Index"]))

        if interval_id in interval_lookup.index:
            interval_row = interval_lookup.loc[interval_id]
            if isinstance(interval_row, pd.DataFrame):
                interval_row = interval_row.iloc[0]
            rec_start = int(float(interval_row["Start_Index"]))
        else:
            rec_start = max(0, bf_start - 2)

        rec_seg = sep_df.iloc[rec_start:bf_end + 1]
        late_seg = sep_df.iloc[bf_start:bf_end + 1]
        q_rec, qb_rec, q_late = rec_seg["Streamflow"], rec_seg["Q_Base_Eckhardt"], late_seg["Streamflow"]
        if q_rec.isna().any() or qb_rec.isna().any() or q_late.isna().any() or len(q_rec) < 2 or len(q_late) < 2:
            continue

        area_total = integrate_trapezoid(q_rec.to_numpy(dtype=float), dx=1.0)
        area_base_eck = integrate_trapezoid(qb_rec.to_numpy(dtype=float), dx=1.0)
        area_late = integrate_trapezoid(q_late.to_numpy(dtype=float), dx=1.0)
        event_bf_pct = float(100.0 * area_base_eck / area_total) if area_total > 0 else np.nan
        late_vol_pct = float(100.0 * area_late / area_total) if area_total > 0 else np.nan

        qb_late = late_seg["Q_Base_Eckhardt"].to_numpy(dtype=float)
        q_late_arr = q_late.to_numpy(dtype=float)
        bf_start_ratio = float(qb_late[0] / q_late_arr[0]) if q_late_arr[0] > 0 else np.nan
        bf_mean_ratio = float(np.sum(qb_late) / np.sum(q_late_arr)) if np.sum(q_late_arr) > 0 else np.nan
        clamped_frac = float(np.mean(np.isclose(qb_late, q_late_arr, rtol=1e-6, atol=1e-9)))

        alpha = float(row["Alpha"])
        half_life = float(np.log(2.0) / alpha) if alpha > 0 else np.nan
        q_start_val = float(q_late_arr[0])
        q_start_pct = float(100.0 * np.mean(q_valid_arr <= q_start_val)) if len(q_valid_arr) else np.nan
        q_over_q50 = float(q_start_val / q50_river) if (np.isfinite(q50_river) and q50_river > 0) else np.nan

        alpha_se = float(row["Alpha_SE_HAC"]) if "Alpha_SE_HAC" in row and pd.notna(row["Alpha_SE_HAC"]) else np.nan
        log_q0 = float(row["Log_Q0"])
        fit_r2 = float(row["Fit_R2"]) if pd.notna(row["Fit_R2"]) else np.nan
        rmse = float(row["RMSE"]) if "RMSE" in row and pd.notna(row["RMSE"]) else np.nan

        if np.isfinite(q50_river) and q_start_val <= q50_river:
            flow_state = "Low"
        elif np.isfinite(q75_river) and q_start_val <= q75_river:
            flow_state = "Moderate"
        else:
            flow_state = "High"

        if np.isfinite(half_life) and half_life >= SEPARATION_CONFIG.recession_slow_min_half_life_days:
            recession_dynamics = "Slow"
        elif np.isfinite(half_life) and half_life >= SEPARATION_CONFIG.recession_intermediate_min_half_life_days:
            recession_dynamics = "Intermediate"
        else:
            recession_dynamics = "Fast"

        recession_class = f"{flow_state}-Q / {recession_dynamics}"

        records.append({
            "Interval_ID": interval_id,
            "Detection_Method": row.get("Detection_Method", "PeakInterval_Physical"),
            "Year": int(row["Year"]),
            "Water_Year": int(row["Water_Year"]) if ("Water_Year" in row and pd.notna(row["Water_Year"])) else int(_assign_wy_series(pd.Series([late_seg["Date"].iloc[0]]), wy_start_month).iloc[0]),
            "Flow_State": flow_state,
            "Recession_Dynamics": recession_dynamics,
            "Recession_Class": recession_class,
            "Regime_Discontinuity_Flag": bool(row.get("Regime_Discontinuity_Flag", False)) if pd.notna(row.get("Regime_Discontinuity_Flag", False)) else False,
            "Recession_Start_Date": rec_seg["Date"].iloc[0],
            "Baseflow_Start_Date": late_seg["Date"].iloc[0],
            "Baseflow_End_Date": late_seg["Date"].iloc[-1],
            "Recession_Days": len(rec_seg),
            "Baseflow_Days": len(late_seg),
            "Q_Start": q_start_val,
            "Q_Start_Percentile": q_start_pct,
            "Q_Start_Over_Q50": q_over_q50,
            "Half_Life_Days": half_life,
            "Eckhardt_Clamped_Frac": clamped_frac,
            "Baseflow_Start_Ratio": bf_start_ratio,
            "Baseflow_Mean_Ratio": bf_mean_ratio,
            "Area_Total": area_total,
            "Area_Baseflow_Eckhardt": area_base_eck,
            "Baseflow_%": event_bf_pct,
            "Late_Window_Volume_%": late_vol_pct,
            "Alpha": alpha,
            "Alpha_SE_HAC": alpha_se,
            "Fit_R2": fit_r2,
            "RMSE": rmse,
            "NSE": row.get("NSE", np.nan),
            "KGE": row.get("KGE", np.nan),
            "LinearReservoir_Slope": row.get("LinearReservoir_Slope", np.nan),
            "LinearReservoir_R2": row.get("LinearReservoir_R2", np.nan),
            "Quality": row.get("Quality", None),
        })

        if plot_recessions and np.isfinite(event_bf_pct) and (max_event_plots is None or plotted < max_event_plots):
            plot_recession_fit(
                dates_rec=rec_seg["Date"], q_rec=q_rec, q_base_rec=qb_rec, dates_late=late_seg["Date"], q_late=q_late,
                alpha=alpha, alpha_se=alpha_se, log_q0=log_q0, fit_r2=fit_r2, rmse=rmse, bf_percent=event_bf_pct,
                interval_id=interval_id, river_name=river_name, output_directory=recession_figures_dir,
            )
            plotted += 1

    contributions_df = pd.DataFrame(records)
    contrib_file = tables_directory / "baseflow_contributions.csv"
    contributions_df.to_csv(contrib_file, index=False, encoding="utf-8-sig")

    if not contributions_df.empty and not alpha_df.empty:
        sync_cols = ["Flow_State", "Recession_Dynamics", "Recession_Class", "Q_Start", "Q_Start_Percentile", "Q_Start_Over_Q50", "Eckhardt_Clamped_Frac", "Baseflow_Start_Ratio", "Baseflow_Mean_Ratio"]
        class_map = contributions_df.set_index("Interval_ID")[sync_cols]
        for col_name in sync_cols:
            alpha_df[col_name] = alpha_df["Interval_ID"].map(class_map[col_name])
        alpha_df.to_csv(alpha_file, index=False, encoding="utf-8-sig")

    annual_rows = []
    for wy_yr, grp in sep_df.dropna(subset=["Water_Year", "Streamflow"]).groupby("Water_Year", sort=True):
        q_sum = float(grp["Streamflow"].sum())
        if q_sum <= 0:
            continue
        obs_days = int(len(grp))
        row_y = {
            "Water_Year": int(wy_yr),
            "WY_Start_Month": int(wy_start_month),
            "Observed_Days": obs_days,
            "Complete_Water_Year": bool(obs_days >= 300),
            "Mean_Streamflow": float(grp["Streamflow"].mean()),
            "BFI_RecCurve_Linear_%": float(100.0 * grp["Q_Base_RecCurve_Linear"].sum() / q_sum),
            "BFI_RecCurve_Linear_Low_%": float(100.0 * grp["Q_Base_RecCurve_Linear_Low"].sum() / q_sum),
            "BFI_RecCurve_Linear_High_%": float(100.0 * grp["Q_Base_RecCurve_Linear_High"].sum() / q_sum),
            "BFI_Wittenberg_Nonlinear_%": float(100.0 * grp["Q_Base_Wittenberg_Nonlinear"].sum() / q_sum),
            "BFI_Eckhardt_%": float(100.0 * grp["Q_Base_Eckhardt"].sum() / q_sum),
            "BFI_Eckhardt_Low_%": float(100.0 * grp["Q_Base_Eckhardt_Low"].sum() / q_sum),
            "BFI_Eckhardt_High_%": float(100.0 * grp["Q_Base_Eckhardt_High"].sum() / q_sum),
            "BFI_ChapmanMaxwell_%": float(100.0 * grp["Q_Base_ChapmanMaxwell"].sum() / q_sum),
            "BFI_LH_RecCal_%": float(100.0 * grp["Q_Base_LH_RecCal"].sum() / q_sum),
            "BFI_UKIH_%": float(100.0 * grp["Q_Base_UKIH"].sum() / q_sum),
            "BFI_LyneHollick_%": float(100.0 * grp["Q_Base_LyneHollick"].sum() / q_sum),
        }
        row_y["BFI_Ensemble_Mean_%"] = float(np.nanmean([
            row_y["BFI_RecCurve_Linear_%"], row_y["BFI_Wittenberg_Nonlinear_%"],
            row_y["BFI_Eckhardt_%"], row_y["BFI_ChapmanMaxwell_%"],
            row_y["BFI_LH_RecCal_%"], row_y["BFI_UKIH_%"], row_y["BFI_LyneHollick_%"],
        ]))
        annual_rows.append(row_y)

    annual_df = pd.DataFrame(annual_rows)
    if not annual_df.empty and not contributions_df.empty:
        ev_annual = (
            contributions_df.groupby("Water_Year", as_index=False)
            .agg(
                Recession_Events=("Interval_ID", "count"),
                Mean_Alpha=("Alpha", "mean"),
                Median_Alpha=("Alpha", "median"),
                Mean_Event_BF_Percent=("Baseflow_%", "mean"),
                Mean_Fit_R2=("Fit_R2", "mean"),
                Mean_RMSE=("RMSE", "mean"),
            )
            .rename(columns={"Mean_Event_BF_Percent": "Event_Baseflow_%"})
        )
        annual_df = annual_df.merge(ev_annual, on="Water_Year", how="left")
    elif not annual_df.empty:
        for c in ("Recession_Events", "Mean_Alpha", "Median_Alpha", "Event_Baseflow_%", "Mean_Fit_R2", "Mean_RMSE"):
            annual_df[c] = 0 if c == "Recession_Events" else np.nan

    annual_file = tables_directory / "annual_recession_summary.csv"
    annual_df.to_csv(annual_file, index=False, encoding="utf-8-sig")

    plot_annual_baseflow(annual_df, river_name, wy_figures_dir, wy_start_month=wy_start_month)
    plot_baseflow_separation_sample(sep_df, river_name, shared_figures_dir)

    bfi_reclin = method_bfi_values["RecCurve_Linear"]
    bfi_witt_nl = method_bfi_values["Wittenberg_Nonlinear"]
    bfi_eck = method_bfi_values["Eckhardt"]
    bfi_lh_reccal = method_bfi_values["LyneHollick_RecCal"]

    print(
        f"✔ Baseflow separation [{alpha_source_label}, k_GW={sep_meta['a_recession']:.4f}]: "
        f"LinearRec={bfi_reclin:.2f}% (CI [{bfi_reclin_low:.2f}%, {bfi_reclin_high:.2f}%]), "
        f"WittNL={bfi_witt_nl:.2f}%, Eckhardt={bfi_eck:.2f}%, LH-Cal={bfi_lh_reccal:.2f}% (β*={sep_meta['lh_reccal_beta_star']:.3f}), "
        f"7-Method Ensemble={bfi_ens_mean:.2f}% ± {bfi_ens_std:.2f}% | "
        f"Top Recession-Tail Consistency (Strict-BF KGE): {best_strict_method} (KGE={best_strict_kge:.3f})"
    )

    return {
        "River": river_name,
        "BFI_RecCurve_Linear_%": bfi_reclin,
        "BFI_RecCurve_Linear_CI_Low_%": bfi_reclin_low,
        "BFI_RecCurve_Linear_CI_High_%": bfi_reclin_high,
        "BFI_Wittenberg_Nonlinear_%": bfi_witt_nl,
        "BFI_Eckhardt_%": bfi_eck,
        "BFI_Eckhardt_CI_Low_%": bfi_eck_low,
        "BFI_Eckhardt_CI_High_%": bfi_eck_high,
        "BFI_ChapmanMaxwell_%": method_bfi_values["Chapman_Maxwell"],
        "BFI_LH_RecCal_%": bfi_lh_reccal,
        "LH_RecCal_Beta_Star": sep_meta["lh_reccal_beta_star"],
        "BFI_UKIH_%": method_bfi_values["UKIH"],
        "BFI_LyneHollick_%": method_bfi_values["Lyne_Hollick"],
        "BFI_Ensemble_Mean_%": bfi_ens_mean,
        "BFI_Ensemble_Std_%": bfi_ens_std,
        "BFI_Method_Spread_%": bfi_ens_spread,
        "Best_StrictBF_Method": best_strict_method,
        "Best_StrictBF_KGE": best_strict_kge,
        "Strict_BF_Days": strict_bf_count,
        "Eckhardt_BFI_Max": sep_meta["bfi_max_estimated"],
        "Eckhardt_Recession_a": sep_meta["a_recession"],
        "Contribution_Events": len(contributions_df),
        "Slow_Recessions": int(contributions_df["Recession_Dynamics"].eq("Slow").sum()) if not contributions_df.empty else 0,
        "Intermediate_Recessions": int(contributions_df["Recession_Dynamics"].eq("Intermediate").sum()) if not contributions_df.empty else 0,
        "Fast_Recessions": int(contributions_df["Recession_Dynamics"].eq("Fast").sum()) if not contributions_df.empty else 0,
        "LowQ_Slow_Recessions": int((contributions_df["Flow_State"].eq("Low") & contributions_df["Recession_Dynamics"].eq("Slow")).sum()) if not contributions_df.empty else 0,
        "Annual_Records": len(annual_df),
        "Mean_Event_Baseflow_%": float(contributions_df["Baseflow_%"].mean()) if not contributions_df.empty else np.nan,
        "Median_Event_Baseflow_%": float(contributions_df["Baseflow_%"].median()) if not contributions_df.empty else np.nan,
        "Table_Path": str(contrib_file),
        "Annual_Table_Path": str(annual_file),
        "Daily_Separation_Path": str(daily_sep_file),
    }
