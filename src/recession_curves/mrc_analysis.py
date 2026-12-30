"""
Stage 5: Full-Record ETS Lower-Envelope Groundwater Constant (k_GW),
McMahon, Nathan, & George (2026) Probabilistic Percentile-Family MRCs,
Trotter et al. (2024) Non-Stationary Rolling 2-Year Recession Tracking,
and Matching-Strip Event MRC with Block-Bootstrap Uncertainty (v12).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from .alpha_estimation import compute_error_metrics, extract_ets_recession_pairs
from .config import ANALYSIS_CONFIG, BASEFLOW_CONFIG, INPUT_CONFIG, PLOTTING_CONFIG

DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


DISCHARGE_EPSILON = BASEFLOW_CONFIG.discharge_epsilon
DEEP_DROUGHT_LENGTH = BASEFLOW_CONFIG.deep_drought_length_days
BOOTSTRAP_ITERATIONS = ANALYSIS_CONFIG.bootstrap_iterations
RANDOM_SEED = ANALYSIS_CONFIG.random_seed
MRC_N_BINS = ANALYSIS_CONFIG.mrc_n_bins
MRC_MIN_BIN_COUNT = ANALYSIS_CONFIG.mrc_min_bin_count
MRC_MIN_TIER_WINDOWS = ANALYSIS_CONFIG.mrc_min_tier_windows
MRC_LOW_FLOW_QUANTILE = ANALYSIS_CONFIG.mrc_low_flow_quantile
MRC_GOOD_QUALITY_ONLY = ANALYSIS_CONFIG.mrc_good_quality_only
MRC_EXCLUDE_DISCONTINUITIES = ANALYSIS_CONFIG.mrc_exclude_discontinuities
MRC_BINNING_METHOD = ANALYSIS_CONFIG.mrc_binning_method
DEEP_DROUGHT_MAX_Q0_PCT = BASEFLOW_CONFIG.deep_drought_max_start_percentile
FIGURE_DPI = PLOTTING_CONFIG.figure_dpi



def _assign_wy_array(dates: pd.Series, wy_start_month: int) -> np.ndarray:
    dt = pd.to_datetime(dates, errors="coerce")
    if wy_start_month == 1:
        return dt.dt.year.to_numpy(dtype=int)
    return np.where(dt.dt.month.to_numpy() >= wy_start_month, dt.dt.year.to_numpy() + 1, dt.dt.year.to_numpy()).astype(int)


def _safe_legend(ax, **kwargs) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(**kwargs)


def extract_full_record_ets_pairs_dated(
    dates: pd.Series,
    q: np.ndarray,
    trim_days: int = ANALYSIS_CONFIG.gw_lower_envelope_trim_days,
    min_run_days: int = ANALYSIS_CONFIG.gw_lower_envelope_min_run_days,
    min_rel_drop: float = ANALYSIS_CONFIG.gw_ets_min_relative_drop,
) -> pd.DataFrame:
    """
    Extract noise-reduced adaptive dated (Date, Q_Mid, Neg_dQ_dt, Alpha_Step) recession pairs
    across the full daily record using Exponential Time Stepping (Roques et al., 2017).
    """
    q = np.asarray(q, dtype=float)
    d_ser = pd.to_datetime(dates, errors="coerce")
    d_arr = d_ser.to_numpy()
    n = len(q)
    valid = np.isfinite(q) & (q > 0) & d_ser.notna().to_numpy()

    q_mids, neg_dqs, pair_dates = [], [], []
    i = 0
    while i < n - 1:
        if (
            valid[i]
            and valid[i + 1]
            and (pd.Timestamp(d_arr[i + 1]).date() - pd.Timestamp(d_arr[i]).date()).days == 1
            and q[i + 1] < q[i]
        ):
            j = i + 1
            while (
                j < n - 1
                and valid[j + 1]
                and (pd.Timestamp(d_arr[j + 1]).date() - pd.Timestamp(d_arr[j]).date()).days == 1
                and q[j + 1] <= q[j]
            ):
                j += 1
            run_len = j - i + 1
            eff_trim = max(trim_days, min(15, int(round(0.05 * run_len)))) if run_len >= 30 else trim_days
            if run_len >= eff_trim + min_run_days:
                seg = q[i + eff_trim:j + 1]
                dseg = d_arr[i + eff_trim:j + 1]
                idx = 0
                while idx < len(seg) - 1:
                    dt = 1
                    while idx + dt < len(seg):
                        drop = seg[idx] - seg[idx + dt]
                        if drop > 0 and (drop / max(seg[idx], DISCHARGE_EPSILON) >= min_rel_drop or (idx + dt == len(seg) - 1)):
                            qm = 0.5 * (seg[idx] + seg[idx + dt])
                            ndq = drop / float(dt)
                            if qm > DISCHARGE_EPSILON and ndq > 1e-4 * qm:
                                q_mids.append(qm)
                                neg_dqs.append(ndq)
                                pair_dates.append(pd.Timestamp(dseg[idx]))
                            break
                        dt += 1
                    idx += dt
            i = j + 1
        else:
            i += 1

    qm_a = np.asarray(q_mids, dtype=float)
    dq_a = np.asarray(neg_dqs, dtype=float)
    return pd.DataFrame({
        "Date": pd.to_datetime(pair_dates),
        "Q_Mid": qm_a,
        "Neg_dQ_dt": dq_a,
        "Alpha_Step": np.where(qm_a > 0, dq_a / np.maximum(qm_a, DISCHARGE_EPSILON), np.nan),
    })


def extract_full_record_ets_pairs(
    dates: pd.Series,
    q: np.ndarray,
    trim_days: int = ANALYSIS_CONFIG.gw_lower_envelope_trim_days,
    min_run_days: int = ANALYSIS_CONFIG.gw_lower_envelope_min_run_days,
    min_rel_drop: float = ANALYSIS_CONFIG.gw_ets_min_relative_drop,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract noise-reduced adaptive (Q_mid, -dQ/dt, year) recession pairs across the entire daily
    streamflow record using Exponential Time Stepping (Roques et al., 2017) on raw
    post-peak declining segments.
    """
    q = np.asarray(q, dtype=float)
    d_ser = pd.to_datetime(dates, errors="coerce")
    d_arr = d_ser.to_numpy()
    yrs = d_ser.dt.year.to_numpy()
    n = len(q)
    valid = np.isfinite(q) & (q > 0) & d_ser.notna().to_numpy()

    q_mids, neg_dqs, pair_yrs = [], [], []
    i = 0
    while i < n - 1:
        if (
            valid[i]
            and valid[i + 1]
            and (pd.Timestamp(d_arr[i + 1]).date() - pd.Timestamp(d_arr[i]).date()).days == 1
            and q[i + 1] < q[i]
        ):
            j = i + 1
            while (
                j < n - 1
                and valid[j + 1]
                and (pd.Timestamp(d_arr[j + 1]).date() - pd.Timestamp(d_arr[j]).date()).days == 1
                and q[j + 1] <= q[j]
            ):
                j += 1
            seg_len = j - i + 1
            eff_trim = max(trim_days, min(15, int(round(0.05 * seg_len)))) if seg_len >= 30 else trim_days
            if seg_len >= eff_trim + min_run_days:
                seg = q[i + eff_trim:j + 1]
                yr_seg = yrs[i + eff_trim:j + 1]
                m_len = len(seg)
                idx = 0
                while idx < m_len - 1:
                    dt = 1
                    while idx + dt < m_len:
                        drop = seg[idx] - seg[idx + dt]
                        if drop > 0 and (drop / max(seg[idx], DISCHARGE_EPSILON) >= min_rel_drop or (idx + dt == m_len - 1)):
                            qm = 0.5 * (seg[idx] + seg[idx + dt])
                            ndq = drop / float(dt)
                            if qm > DISCHARGE_EPSILON and ndq > 1e-4 * qm:
                                q_mids.append(qm)
                                neg_dqs.append(ndq)
                                pair_yrs.append(int(yr_seg[idx]))
                            break
                        dt += 1
                    idx += dt
            i = j + 1
        else:
            i += 1

    return (
        np.asarray(q_mids, dtype=float),
        np.asarray(neg_dqs, dtype=float),
        np.asarray(pair_yrs, dtype=int),
    )


def _bias_corrected_ci(boot_vals: np.ndarray, point_est: float, levels: tuple[float, float] = (0.05, 0.95)) -> tuple[float, float]:
    """Efron (1987) Bias-Corrected (BC) bootstrap confidence interval for skewed order-statistic estimators."""
    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) < 20 or not np.isfinite(point_est):
        return (np.nan, np.nan)
    prop_lt = float(np.clip(np.mean(valid < point_est), 1.0 / (len(valid) + 1.0), len(valid) / (len(valid) + 1.0)))
    z0 = float(stats.norm.ppf(prop_lt))
    adj_q = [float(np.clip(stats.norm.cdf(2.0 * z0 + stats.norm.ppf(lv)), 0.001, 0.999)) for lv in levels]
    lo, hi = np.quantile(valid, adj_q)
    return float(lo), float(hi)


def _fit_quantile_envelope_log(
    lq: np.ndarray,
    ldq: np.ndarray,
    quantile: float,
    n_bins: int,
    min_bin_count: int,
) -> tuple[float, float, float]:
    """Fast O(n log n) bootstrap inner loop with equal-frequency quantile binning (or equal-width fallback)."""
    q_pct = 100.0 * quantile
    n_pts = len(lq)
    lo, hi = float(lq.min()), float(lq.max())
    if hi <= lo or n_pts < 3 * max(min_bin_count, 1):
        a_lin = float(np.exp(np.percentile(ldq - lq, q_pct)))
        return a_lin, 1.0, np.nan

    b_lq, b_ldq = [], []
    if MRC_BINNING_METHOD == "quantile":
        n_eff_bins = max(3, min(n_bins, n_pts // max(min_bin_count, 1)))
        order = np.argsort(lq)
        for s in np.array_split(order, n_eff_bins):
            if len(s) >= min_bin_count:
                b_lq.append(float(np.median(lq[s])))
                b_ldq.append(float(np.percentile(ldq[s], q_pct)))
    else:
        bin_idx = np.clip(((lq - lo) / (hi - lo) * n_bins).astype(int), 0, n_bins - 1)
        for b in range(n_bins):
            m = bin_idx == b
            if int(m.sum()) >= min_bin_count:
                b_lq.append(float(np.median(lq[m])))
                b_ldq.append(float(np.percentile(ldq[m], q_pct)))

    if len(b_lq) < 3:
        a_lin = float(np.exp(np.percentile(ldq - lq, q_pct)))
        return a_lin, 1.0, np.nan
    bx = np.asarray(b_lq, dtype=float)
    by = np.asarray(b_ldq, dtype=float)
    alpha_lin = float(np.exp(float(np.median(by - bx))))
    vx = float(np.sum((bx - bx.mean()) ** 2))
    b_sl = float(np.sum((bx - bx.mean()) * (by - by.mean())) / vx) if vx > 1e-12 else 1.0
    return alpha_lin, b_sl, np.nan


def _fit_quantile_envelope(
    qm_a: np.ndarray,
    dq_a: np.ndarray,
    quantile: float,
    n_bins: int,
    min_bin_count: int,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    lq = np.log(np.clip(qm_a, DISCHARGE_EPSILON, None))
    ldq = np.log(np.clip(dq_a, 1e-12, None))
    q_pct = 100.0 * quantile
    n_pts = len(lq)
    b_lq, b_ldq = [], []
    if MRC_BINNING_METHOD == "quantile" and n_pts >= 3 * max(min_bin_count, 1):
        n_eff_bins = max(3, min(n_bins, n_pts // max(min_bin_count, 1)))
        order = np.argsort(lq)
        for s in np.array_split(order, n_eff_bins):
            if len(s) >= min_bin_count:
                b_lq.append(float(np.median(lq[s])))
                b_ldq.append(float(np.percentile(ldq[s], q_pct)))
    else:
        edges = np.linspace(float(lq.min()), float(lq.max()), n_bins + 1)
        for b in range(n_bins):
            m = (lq >= edges[b]) & (lq < edges[b + 1] if b < n_bins - 1 else lq <= edges[b + 1])
            if int(m.sum()) >= min_bin_count:
                b_lq.append(float(np.median(lq[m])))
                b_ldq.append(float(np.percentile(ldq[m], q_pct)))

    if len(b_lq) < 3:
        a_lin = float(np.percentile(dq_a / np.maximum(qm_a, DISCHARGE_EPSILON), q_pct))
        return a_lin, a_lin, 1.0, np.nan, np.array([]), np.array([])
    bx, by = np.asarray(b_lq, dtype=float), np.asarray(b_ldq, dtype=float)
    alpha_lin = float(np.exp(float(np.median(by - bx))))
    b_sl, log_a = np.polyfit(bx, by, 1)
    ss_tot = float(np.sum((by - np.mean(by)) ** 2))
    r2 = float(1.0 - np.sum((by - (log_a + b_sl * bx)) ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return alpha_lin, float(np.exp(log_a)), float(b_sl), r2, np.exp(bx), np.exp(by)


def fit_ets_lower_envelope_and_percentile_family(
    dates: pd.Series,
    q: np.ndarray,
    wy_start_month: int = 10,
    quantile: float = ANALYSIS_CONFIG.gw_lower_envelope_quantile,
    percentile_levels: tuple[int, ...] = ANALYSIS_CONFIG.mrc_percentile_levels,
    n_bins: int = ANALYSIS_CONFIG.gw_lower_envelope_n_bins,
    min_bin_count: int = ANALYSIS_CONFIG.gw_lower_envelope_min_bin_count,
    q_upper_quantile: float = ANALYSIS_CONFIG.gw_lower_envelope_q_upper_quantile,
    n_boot: int = BOOTSTRAP_ITERATIONS,
    seed: int = RANDOM_SEED,
) -> dict:
    q = np.asarray(q, dtype=float)
    valid = np.isfinite(q) & (q > 0) & pd.to_datetime(dates, errors="coerce").notna().to_numpy()
    if int(valid.sum()) < 30:
        return {"valid": False}

    ets_dated = extract_full_record_ets_pairs_dated(dates, q)
    if len(ets_dated) < 20:
        return {"valid": False}
    q_mids = ets_dated["Q_Mid"].to_numpy(dtype=float)
    neg_dqs = ets_dated["Neg_dQ_dt"].to_numpy(dtype=float)
    pair_years = _assign_wy_array(ets_dated["Date"], wy_start_month)

    q_cap = float(np.nanpercentile(q[valid], 100.0 * q_upper_quantile))
    q_min_obs_river = float(np.nanmin(q[valid]))
    dom_mask = q_mids <= q_cap
    if int(dom_mask.sum()) >= 30:
        qm_dom, dq_dom, yr_dom = q_mids[dom_mask], neg_dqs[dom_mask], pair_years[dom_mask]
    else:
        qm_dom, dq_dom, yr_dom = q_mids, neg_dqs, pair_years

    alpha_gw, a_env, b_env, r2_env, bin_q, bin_dq = _fit_quantile_envelope(
        qm_dom, dq_dom, quantile=quantile, n_bins=n_bins, min_bin_count=min_bin_count
    )
    if not (np.isfinite(alpha_gw) and alpha_gw > 0):
        return {"valid": False}

    percentile_family = {}
    for pct in percentile_levels:
        a_p, bn_a_p, bn_b_p, r2_p, bq_p, bdq_p = _fit_quantile_envelope(
            qm_dom, dq_dom, quantile=pct / 100.0, n_bins=n_bins, min_bin_count=min_bin_count
        )
        percentile_family[int(pct)] = {
            "Percentile": int(pct),
            "Alpha_Per_Day": a_p,
            "Recession_Constant_k": float(np.exp(-a_p)) if np.isfinite(a_p) else np.nan,
            "Half_Life_Days": float(np.log(2.0) / a_p) if (np.isfinite(a_p) and a_p > 0) else np.nan,
            "BN_a": bn_a_p,
            "BN_b": bn_b_p,
            "BN_R2": r2_p,
            "bin_q": bq_p,
            "bin_dq": bdq_p,
        }

    uniq_yrs = np.unique(yr_dom)
    lq_dom = np.log(np.clip(qm_dom, DISCHARGE_EPSILON, None))
    ldq_dom = np.log(np.clip(dq_dom, 1e-12, None))
    by_yr = {int(yr): (lq_dom[yr_dom == yr], ldq_dom[yr_dom == yr]) for yr in uniq_yrs}
    rng = np.random.default_rng(seed)
    boot_gw = np.full(n_boot, np.nan, dtype=float)

    if len(uniq_yrs) >= 3:
        for it in range(n_boot):
            chosen = rng.choice(uniq_yrs, size=len(uniq_yrs), replace=True)
            lq_b = np.concatenate([by_yr[int(y)][0] for y in chosen])
            ldq_b = np.concatenate([by_yr[int(y)][1] for y in chosen])
            a_b, _, _ = _fit_quantile_envelope_log(lq_b, ldq_b, quantile=quantile, n_bins=n_bins, min_bin_count=min_bin_count)
            if np.isfinite(a_b) and a_b > 0:
                boot_gw[it] = a_b
    else:
        n_p = len(qm_dom)
        blk = min(10, max(2, n_p // 5))
        n_blks = max(1, int(np.ceil(n_p / blk)))
        for it in range(n_boot):
            starts = rng.integers(0, max(1, n_p - blk + 1), size=n_blks)
            idxs = np.concatenate([np.arange(s, min(n_p, s + blk)) for s in starts])[:n_p]
            a_b, _, _ = _fit_quantile_envelope_log(lq_dom[idxs], ldq_dom[idxs], quantile=quantile, n_bins=n_bins, min_bin_count=min_bin_count)
            if np.isfinite(a_b) and a_b > 0:
                boot_gw[it] = a_b

    valid_b = boot_gw[np.isfinite(boot_gw)]
    gw_mean = float(np.mean(valid_b)) if len(valid_b) else alpha_gw
    gw_std = float(np.std(valid_b, ddof=1)) if len(valid_b) > 1 else np.nan
    gw_ci_5, gw_ci_95 = tuple(float(v) for v in np.percentile(valid_b, [5, 95])) if len(valid_b) else (np.nan, np.nan)
    gw_ci_2_5, gw_ci_97_5 = tuple(float(v) for v in np.percentile(valid_b, [2.5, 97.5])) if len(valid_b) else (np.nan, np.nan)
    gw_bc_ci_5, gw_bc_ci_95 = _bias_corrected_ci(valid_b, alpha_gw, (0.05, 0.95))
    gw_bc_ci_2_5, gw_bc_ci_97_5 = _bias_corrected_ci(valid_b, alpha_gw, (0.025, 0.975))

    all_valid_dates = pd.to_datetime(dates, errors="coerce")[valid]
    wy_all_arr = _assign_wy_array(all_valid_dates, wy_start_month)
    wy_obs_counts = pd.Series(wy_all_arr).value_counts()
    complete_wys = sorted(wy_obs_counts[wy_obs_counts >= 300].index.astype(int).tolist())

    return {
        "valid": True,
        "complete_wys": complete_wys,
        "alpha_gw": alpha_gw,
        "k_gw": float(np.exp(-alpha_gw)),
        "half_life_gw": float(np.log(2.0) / alpha_gw),
        "gw_boot": boot_gw,
        "gw_mean": gw_mean,
        "gw_std": gw_std,
        "gw_ci_5": gw_ci_5,
        "gw_ci_95": gw_ci_95,
        "gw_ci_2_5": gw_ci_2_5,
        "gw_ci_97_5": gw_ci_97_5,
        "gw_bc_ci_5": gw_bc_ci_5,
        "gw_bc_ci_95": gw_bc_ci_95,
        "gw_bc_ci_2_5": gw_bc_ci_2_5,
        "gw_bc_ci_97_5": gw_bc_ci_97_5,
        "a_env": a_env,
        "b_env": b_env,
        "r2_env": r2_env,
        "quantile_pct": int(round(100.0 * quantile)),
        "q_cap": q_cap,
        "q_min_obs": q_min_obs_river,
        "n_pairs": len(qm_dom),
        "n_years": len(uniq_yrs),
        "q_pairs": qm_dom,
        "dq_pairs": dq_dom,
        "yr_pairs": yr_dom,
        "bin_q": bin_q,
        "bin_dq": bin_dq,
        "percentile_family": percentile_family,
    }


def _hamed_rao_mk(values: np.ndarray, steps_per_decade: float = 10.0) -> dict:
    y = np.asarray(values, dtype=float)
    t = np.arange(len(y), dtype=float)
    m = np.isfinite(y)
    y, t = y[m], t[m]
    n = len(y)
    if n < 6:
        return {"MK_Tau": np.nan, "MK_p_value": np.nan, "Sen_Slope_Per_Decade": np.nan, "Trend_Direction": "Insufficient_Data"}

    S = 0
    slopes = []
    for i in range(n - 1):
        dy = y[i + 1:] - y[i]
        dt = t[i + 1:] - t[i]
        S += int(np.sum(np.sign(dy)))
        slopes.extend((dy / dt).tolist())

    sen = float(np.median(slopes))
    tau = float(2.0 * S / (n * (n - 1)))
    _, counts = np.unique(y, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0

    y_det = y - sen * (t - np.mean(t))
    rc = stats.rankdata(y_det) - 0.5 * (n + 1)
    denom = float(np.sum(rc ** 2))
    ess = 1.0
    if denom > 0 and n >= 10:
        max_lag = min(n - 2, max(1, int(np.floor(n / 3))))
        z_crit = 1.96 / np.sqrt(n)
        csum = 0.0
        for lag in range(1, max_lag + 1):
            rk = float(np.sum(rc[lag:] * rc[:-lag]) / denom)
            if abs(rk) > z_crit:
                csum += (n - lag) * (n - lag - 1) * (n - lag - 2) * rk
        ess = max(1.0, 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * csum)

    var_adj = max(var_s * ess, 1e-12)
    z = (S - 1.0) / np.sqrt(var_adj) if S > 0 else ((S + 1.0) / np.sqrt(var_adj) if S < 0 else 0.0)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    direction = ("Increasing (p<0.05)" if z > 0 else "Decreasing (p<0.05)") if p_val < 0.05 else "Stationary (No Significant Trend)"
    return {"MK_Tau": tau, "MK_p_value": p_val, "Sen_Slope_Per_Decade": float(sen * steps_per_decade), "Trend_Direction": direction}


def compute_rolling_recession_nonstationarity(
    gw_env: dict,
    window_years: int = ANALYSIS_CONFIG.rolling_recession_window_years,
    min_pairs: int = ANALYSIS_CONFIG.rolling_recession_min_pairs,
    quantile: float = ANALYSIS_CONFIG.gw_lower_envelope_quantile,
) -> tuple[pd.DataFrame, dict]:
    """
    Rolling 2-Water-Year non-stationary recession tracking (motivated by Trotter et al., 2024).
    Strictly restricts windows to COMPLETE Water Years (>= 300 observed days) and masks
    unreliable 2-parameter nonlinear BN_b_Rolling fits when ETS_Pairs < 40, R² < 0.50, or b <= 0.
    """
    if not gw_env.get("valid", False):
        return pd.DataFrame(), {"MK_Tau": np.nan, "MK_p_value": np.nan, "Sen_Slope_Per_Decade": np.nan, "Trend_Direction": "Insufficient_Data", "Rolling_CV": np.nan}

    qm, dq, yrs = gw_env["q_pairs"], gw_env["dq_pairs"], gw_env["yr_pairs"]
    if len(yrs) == 0:
        return pd.DataFrame(), {"MK_Tau": np.nan, "MK_p_value": np.nan, "Sen_Slope_Per_Decade": np.nan, "Trend_Direction": "Insufficient_Data", "Rolling_CV": np.nan}

    complete_wys = sorted(int(w) for w in gw_env.get("complete_wys", []))
    complete_set = set(complete_wys)
    if len(complete_wys) >= window_years:
        y_min, y_max = complete_wys[0], complete_wys[-1]
        use_complete_only = True
    else:
        wy_counts = pd.Series(yrs).value_counts()
        solid_wys = sorted(wy_counts[wy_counts >= 5].index.astype(int).tolist())
        y_min, y_max = (solid_wys[0], solid_wys[-1]) if len(solid_wys) >= window_years else (int(np.min(yrs)), int(np.max(yrs)))
        use_complete_only = False

    bn_min_n = ANALYSIS_CONFIG.rolling_bn_min_pairs
    bn_min_r2 = ANALYSIS_CONFIG.rolling_bn_min_r2

    rows = []
    for y0 in range(y_min, y_max - window_years + 2):
        y1 = y0 + window_years - 1
        if use_complete_only and not all(wy_k in complete_set for wy_k in range(y0, y1 + 1)):
            continue
        m = (yrs >= y0) & (yrs <= y1)
        n_pairs_w = int(m.sum())
        if n_pairs_w < min_pairs:
            continue
        a_w, bn_a_w, bn_b_w, r2_w, _, _ = _fit_quantile_envelope(qm[m], dq[m], quantile=quantile, n_bins=6, min_bin_count=3)
        if not (np.isfinite(a_w) and a_w > 0):
            continue

        bn_reliable = bool(
            n_pairs_w >= bn_min_n
            and np.isfinite(bn_b_w)
            and bn_b_w > 0.0
            and np.isfinite(r2_w)
            and r2_w >= bn_min_r2
        )
        rows.append({
            "Window_Start_WY": y0,
            "Window_End_WY": y1,
            "Mid_WY": 0.5 * (y0 + y1),
            "Complete_WYs_Only": bool(use_complete_only),
            "ETS_Pairs": n_pairs_w,
            "Alpha_GW_Rolling": a_w,
            "k_GW_Rolling": float(np.exp(-a_w)),
            "Half_Life_Rolling_Days": float(np.log(2.0) / a_w),
            "BN_b_Rolling": bn_b_w if bn_reliable else np.nan,
            "BN_R2_Rolling": r2_w if bn_reliable else np.nan,
            "BN_b_Reliability": "Reliable" if bn_reliable else "Unreliable_Masked",
        })

    rdf = pd.DataFrame(rows)
    if rdf.empty:
        return rdf, {"MK_Tau": np.nan, "MK_p_value": np.nan, "Sen_Slope_Per_Decade": np.nan, "Trend_Direction": "Insufficient_Data", "Rolling_CV": np.nan}

    mk = _hamed_rao_mk(rdf["Alpha_GW_Rolling"].to_numpy(dtype=float), steps_per_decade=10.0)
    a_mean = float(rdf["Alpha_GW_Rolling"].mean())
    mk["Rolling_CV"] = float(rdf["Alpha_GW_Rolling"].std(ddof=1) / a_mean) if (len(rdf) > 1 and a_mean > 0) else np.nan

    non_ov_taus, non_ov_ps = [], []
    step_w = max(2, int(window_years))
    for off in range(step_w):
        sub_no = rdf.iloc[off::step_w]
        if len(sub_no) >= 6:
            t_no, p_no = stats.kendalltau(sub_no["Mid_WY"], sub_no["Alpha_GW_Rolling"])
            if np.isfinite(t_no) and np.isfinite(p_no):
                non_ov_taus.append(float(t_no))
                non_ov_ps.append(float(p_no))
    mk["NonOverlap_MK_Tau_Mean"] = float(np.mean(non_ov_taus)) if non_ov_taus else np.nan
    mk["NonOverlap_MK_p_Max"] = float(np.max(non_ov_ps)) if non_ov_ps else np.nan
    mk["NonOverlap_MK_p_Min"] = float(np.min(non_ov_ps)) if non_ov_ps else np.nan

    if len(rdf) >= 8 and rdf["ETS_Pairs"].std() > 0:
        r_np, p_np = stats.spearmanr(rdf["ETS_Pairs"], rdf["Alpha_GW_Rolling"])
        mk["ETS_Pairs_Alpha_Spearman_rho"] = float(r_np)
        mk["ETS_Pairs_Alpha_Spearman_p"] = float(p_np)
        Xr = np.column_stack([np.ones(len(rdf)), rdf["Mid_WY"].to_numpy(dtype=float) - float(rdf["Mid_WY"].mean()), rdf["ETS_Pairs"].to_numpy(dtype=float)])
        yr = np.log(np.clip(rdf["Alpha_GW_Rolling"].to_numpy(dtype=float), DISCHARGE_EPSILON, None))
        br, _, _, _ = np.linalg.lstsq(Xr, yr, rcond=None)
        res_r = yr - Xr @ br
        dof = len(rdf) - 3
        if dof > 1:
            cov_r = (float(np.sum(res_r ** 2)) / dof) * np.linalg.pinv(Xr.T @ Xr)
            se_r = np.sqrt(np.maximum(np.diag(cov_r), 1e-18))
            mk["Partial_LogSlope_Per_Decade_CtrlPairs"] = float(br[1] * 10.0)
            mk["Partial_Trend_p_CtrlPairs"] = float(2.0 * stats.t.sf(abs(br[1] / se_r[1]), df=dof))
        else:
            mk["Partial_LogSlope_Per_Decade_CtrlPairs"] = np.nan
            mk["Partial_Trend_p_CtrlPairs"] = np.nan
    else:
        mk["ETS_Pairs_Alpha_Spearman_rho"] = np.nan
        mk["ETS_Pairs_Alpha_Spearman_p"] = np.nan
        mk["Partial_LogSlope_Per_Decade_CtrlPairs"] = np.nan
        mk["Partial_Trend_p_CtrlPairs"] = np.nan
    return rdf, mk


def fit_matching_strip_mrc(segments: list[np.ndarray], epsilon: float = DISCHARGE_EPSILON) -> dict:
    num = den = 0.0
    for q in segments:
        t = np.arange(len(q), dtype=float)
        lq = np.log(np.clip(q, epsilon, None))
        dt, dlq = t - np.mean(t), lq - np.mean(lq)
        num += float(np.sum(dt * dlq))
        den += float(np.sum(dt ** 2))
    if den <= np.finfo(float).eps:
        return {"valid": False}
    alpha_time = float(-num / den)
    if not np.isfinite(alpha_time) or alpha_time <= 0:
        return {"valid": False}

    log_q0_list = [float(np.mean(np.log(np.clip(q, epsilon, None))) + alpha_time * np.mean(np.arange(len(q), dtype=float))) for q in segments]
    log_q_ref = float(np.max(log_q0_list))
    q_ref = float(np.exp(log_q_ref))

    aligned_t, aligned_q, aligned_q_pred, shifts = [], [], [], []
    for q, log_q0_k in zip(segments, log_q0_list):
        t = np.arange(len(q), dtype=float)
        dt_k = (log_q_ref - log_q0_k) / alpha_time
        shifts.append(float(dt_k))
        t_s = t + dt_k
        aligned_t.append(t_s)
        aligned_q.append(q)
        aligned_q_pred.append(q_ref * np.exp(-alpha_time * t_s))

    all_t, all_q, all_pred = np.concatenate(aligned_t), np.concatenate(aligned_q), np.concatenate(aligned_q_pred)
    lo, lp = np.log(np.clip(all_q, epsilon, None)), np.log(np.clip(all_pred, epsilon, None))
    ss_tot = float(np.sum((lo - np.mean(lo)) ** 2))
    r2_log = float(1.0 - np.sum((lo - lp) ** 2) / ss_tot) if ss_tot > np.finfo(float).eps else np.nan
    return {
        "valid": True, "alpha_time": alpha_time, "q_ref": q_ref, "log_q_ref": log_q_ref,
        "shifts": shifts, "aligned_t": all_t, "aligned_q": all_q,
        "aligned_segments": list(zip(aligned_t, aligned_q)), "r2_log": r2_log,
        **compute_error_metrics(all_q, all_pred),
    }


def fit_state_based_mrc(
    ets_pairs_per_segment: list[tuple[np.ndarray, np.ndarray]],
    n_bins: int = MRC_N_BINS,
    min_bin_count: int = MRC_MIN_BIN_COUNT,
    epsilon: float = DISCHARGE_EPSILON,
) -> dict:
    q_list = [p[0] for p in ets_pairs_per_segment if len(p[0]) > 0]
    dq_list = [p[1] for p in ets_pairs_per_segment if len(p[1]) > 0]
    if not q_list:
        return {"valid": False}
    q_all, dq_all = np.concatenate(q_list), np.concatenate(dq_list)
    if len(q_all) < 5:
        return {"valid": False}

    alpha_state, bn_a, bn_b, bn_r2, bin_q, bin_dq = _fit_quantile_envelope(
        q_all, dq_all, quantile=0.50, n_bins=n_bins, min_bin_count=min_bin_count
    )
    q_med = float(np.median(q_all))
    alpha_eff_qmed = float(bn_a * (q_med ** (bn_b - 1.0))) if (np.isfinite(bn_a) and np.isfinite(bn_b)) else alpha_state
    linearity_class = "Unknown" if not np.isfinite(bn_b) else ("Approximately_Linear (b≈1)" if 0.85 <= bn_b <= 1.15 else ("Nonlinear_Fast_HighFlow (b>1)" if bn_b > 1.15 else "Sublinear (b<1)"))
    return {
        "valid": True, "alpha_state": alpha_state, "alpha_eff_qmed": alpha_eff_qmed,
        "q_med_pairs": q_med, "linearity_class": linearity_class, "bn_a": bn_a, "bn_b": bn_b, "bn_r2": bn_r2,
        "q_pairs": q_all, "dq_pairs": dq_all, "bin_q": bin_q, "bin_dq": bin_dq,
    }


def integrate_power_law_mrc(q_max: float, a: float, b: float, t_grid: np.ndarray, q_floor: float) -> np.ndarray:
    if not (np.isfinite(a) and np.isfinite(b) and a > 0):
        return np.full_like(t_grid, np.nan, dtype=float)
    if abs(b - 1.0) < 1e-4:
        return np.clip(q_max * np.exp(-a * t_grid), q_floor, None)
    inner = (q_max ** (1.0 - b)) + a * (b - 1.0) * t_grid
    q_out = np.where(inner > 0, np.power(np.maximum(inner, 1e-18), 1.0 / (1.0 - b)), q_floor)
    return np.clip(q_out, q_floor, q_max)


def plot_time_based_mrc(
    ms,
    t_grid,
    q_mrc,
    q_ci_low,
    q_ci_high,
    mrc_source,
    river_name,
    figures_directory,
    bc_ci_bounds: tuple[float, float] | None = None,
    alpha_gw_ets: float = np.nan,
    q_min_obs: float = np.nan,
):
    scales = ("linear", "log") if PLOTTING_CONFIG.include_log_plots else ("linear",)
    fig, axes = plt.subplots(1, len(scales), figsize=(11.2 if len(scales) == 1 else 14.5, 5.6))
    if len(scales) == 1:
        axes = [axes]
    n_win = len(ms.get("aligned_segments", []))
    a_t = float(ms["alpha_time"])
    hl_t = float(np.log(2.0) / a_t) if (np.isfinite(a_t) and a_t > 0) else np.nan
    q_fl = max(float(q_min_obs), DISCHARGE_EPSILON) if (np.isfinite(q_min_obs) and q_min_obs > 0) else 0.0

    if bc_ci_bounds is not None and np.isfinite(bc_ci_bounds[0]) and np.isfinite(bc_ci_bounds[1]):
        ci_lbl = f"90% event-bootstrap BC CI [{bc_ci_bounds[0]:.4f}, {bc_ci_bounds[1]:.4f}]"
    else:
        ci_lbl = "90% event-bootstrap CI"

    for ax, scale in zip(axes, scales):
        for idx, (t_seg, q_seg) in enumerate(ms["aligned_segments"]):
            ax.plot(t_seg, q_seg, color="steelblue", alpha=0.32, linewidth=1.05, label=f"Aligned recession windows (n={n_win})" if idx == 0 else None)
        ax.fill_between(t_grid, q_ci_low, q_ci_high, color="crimson", alpha=0.16, label=ci_lbl)
        ax.plot(
            t_grid, q_mrc, color="crimson", linewidth=2.5,
            label=f"Time-based MRC: α={a_t:.4f}/d (t½={hl_t:.1f} d)" if np.isfinite(hl_t) else f"Time-based MRC: α={a_t:.4f}/d",
        )
        if np.isfinite(alpha_gw_ets) and alpha_gw_ets > 0:
            q_gw_cmp = np.maximum(ms["q_ref"] * np.exp(-alpha_gw_ets * t_grid), q_fl)
            ax.plot(
                t_grid, q_gw_cmp, color="#145a32", ls="--", linewidth=1.8, alpha=0.90,
                label=f"ETS P25 GW reference: α_GW={alpha_gw_ets:.4f}/d (t½={np.log(2.0)/alpha_gw_ets:.1f} d)",
            )
        if np.isfinite(q_min_obs) and q_min_obs > 0:
            q_lbl = f"Observed Q_min = {q_min_obs:.2f} {DISCHARGE_UNIT}" if q_min_obs < 1.0 else f"Observed Q_min = {q_min_obs:.1f} {DISCHARGE_UNIT}"
            ax.axhline(q_min_obs, color="0.45", ls=":", linewidth=1.1, label=q_lbl)
        if scale == "log":
            ax.set_yscale("log")
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT}, log scale)")
        else:
            ax.set_ylim(0.0, max(float(np.nanmax(q_mrc)), float(np.nanmax(ms["aligned_q"]))) * 1.06)
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")
        ax.set_xlim(0.0, float(np.max(t_grid)))
        ax.set_xlabel("Master recession time (days)")
        ax.grid(True, which="both", alpha=0.3)
        _safe_legend(ax, loc="upper right", fontsize=8.2, framealpha=0.94)
    title_str = f"{river_name} – Matching-Strip MRC [{mrc_source}] (NSE = {ms['NSE']:.3f}, NRMSE = {ms['NRMSE_%']:.1f}%)"
    if len(scales) == 1:
        axes[0].set_title(title_str, fontsize=11.6, fontweight="bold")
    else:
        fig.suptitle(title_str, fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "MRC_TimeBased.png", dpi=FIGURE_DPI)
    plt.close(fig)

def plot_state_based_and_percentile_mrc(gw_env, st, t_grid, pct_curves, q_gw_lin, q_gw_nl, q_gw_low, q_gw_high, river_name, figures_directory):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))

    ax0 = axes[0]
    if gw_env.get("valid", False):
        ax0.scatter(gw_env["q_pairs"], gw_env["dq_pairs"], s=11, alpha=0.18, color="0.62", label=f"Full-record ETS pairs (Q≤Q75, n={gw_env['n_pairs']})")
        if len(gw_env["bin_q"]) > 0:
            ax0.scatter(gw_env["bin_q"], gw_env["bin_dq"], s=52, color="darkgreen", zorder=5, label=f"Lower envelope (P{gw_env['quantile_pct']}) ETS quantiles")
        q_line = np.geomspace(float(gw_env["q_pairs"].min()), float(gw_env["q_pairs"].max()), 120)
        ax0.plot(q_line, gw_env["alpha_gw"] * q_line, color="crimson", ls="--", lw=2.2, zorder=6, label=f"Groundwater α_GW = {gw_env['alpha_gw']:.4f}/d (k={gw_env['k_gw']:.4f})")
        ax0.plot(q_line, gw_env["a_env"] * (q_line ** gw_env["b_env"]), color="darkgreen", lw=2.2, zorder=6, label=f"ETS lower-env power law: b={gw_env['b_env']:.2f} (R²={gw_env['r2_env']:.2f})")
    if st.get("valid", False) and len(st["bin_q"]) > 0:
        ax0.scatter(st["bin_q"], st["bin_dq"], s=40, marker="s", color="navy", alpha=0.80, zorder=4, label=f"Event-window ETS medians (α_eff={st['alpha_state']:.4f}/d)")

    ax0.set_xscale("log")
    ax0.set_yscale("log")
    if gw_env.get("valid", False) and len(gw_env["dq_pairs"]) > 0:
        dq_p01 = float(np.percentile(gw_env["dq_pairs"], 1))
        dq_p99 = float(np.percentile(gw_env["dq_pairs"], 99.5))
        ax0.set_ylim(max(dq_p01 * 0.35, 1e-4), dq_p99 * 3.0)
    ax0.set_xlabel(f"Discharge Q ({DISCHARGE_UNIT})")
    ax0.set_ylabel(f"-dQ/dt ({DISCHARGE_UNIT} / day)")
    ax0.set_title("Full-Record ETS Brutsaert–Nieber Analysis (Roques et al., 2017)")
    ax0.grid(True, which="both", alpha=0.3)
    _safe_legend(ax0, fontsize=7.9, loc="upper left")

    ax1 = axes[1]
    q_floor_plot = float(gw_env.get("q_min_obs", 0.0)) if gw_env.get("valid", False) else 0.0
    if 10 in pct_curves and 90 in pct_curves:
        lo90 = np.where(np.isfinite(pct_curves[90]), pct_curves[90], q_floor_plot)
        hi10 = np.where(np.isfinite(pct_curves[10]), pct_curves[10], q_floor_plot)
        m10 = np.isfinite(pct_curves[10])
        ax1.fill_between(t_grid[m10], lo90[m10], hi10[m10], color="steelblue", alpha=0.12, label="P10–P90 recession envelope (drought ↔ wet)")
    if 25 in pct_curves and 75 in pct_curves:
        lo75 = np.where(np.isfinite(pct_curves[75]), pct_curves[75], q_floor_plot)
        hi25 = np.where(np.isfinite(pct_curves[25]), pct_curves[25], q_floor_plot)
        m25 = np.isfinite(pct_curves[25])
        ax1.fill_between(t_grid[m25], lo75[m25], hi25[m25], color="steelblue", alpha=0.22, label="P25–P75 interquartile MRC band")
    if q_floor_plot > 0:
        ax1.axhline(q_floor_plot, color="0.45", ls=":", lw=1.1, label=f"Observed Q_min floor = {q_floor_plot:.2f} {DISCHARGE_UNIT}" if q_floor_plot < 1.0 else f"Observed Q_min floor = {q_floor_plot:.1f} {DISCHARGE_UNIT}")

    pct_styles = {
        10: ("#0b6623", ":", 1.6, "P10 (slowest drought)"),
        25: ("crimson", "-", 2.3, f"P25 GW MRC (α={gw_env['alpha_gw']:.4f}/d, t½={gw_env['half_life_gw']:.1f}d)"),
        50: ("navy", "--", 1.8, "P50 (median recession)"),
        75: ("#b85d19", "-.", 1.4, "P75 (moderate-fast)"),
        90: ("#6c3483", ":", 1.4, "P90 (fastest wet)"),
    }
    fam = gw_env.get("percentile_family", {})
    for pct in sorted(pct_curves):
        col, ls, lw, lbl = pct_styles.get(pct, ("gray", "-", 1.2, f"P{pct}"))
        if pct != 25 and pct in fam:
            lbl = f"{lbl} (α={fam[pct]['Alpha_Per_Day']:.4f}/d)"
        ax1.plot(t_grid, pct_curves[pct], color=col, ls=ls, lw=lw, label=lbl)

    if gw_env.get("valid", False) and np.any(np.isfinite(q_gw_nl)):
        ax1.plot(t_grid, q_gw_nl, color="black", ls="--", lw=1.4, alpha=0.80, label=f"Nonlinear P25 Wittenberg (b={gw_env['b_env']:.2f})")

    ax1.set_xlabel("Recession time (days)")
    ax1.set_ylabel(f"Discharge ({DISCHARGE_UNIT}, Linear Scale)")
    ax1.set_title("Probabilistic Percentile-Family MRC (McMahon et al., 2026)")
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, fontsize=7.8, loc="upper right")

    fig.suptitle(f"{river_name} – ETS Lower-Envelope Groundwater & Percentile-Family MRC", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "MRC_StateBased.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_rolling_nonstationarity(rdf: pd.DataFrame, mk: dict, static_alpha: float, river_name: str, figures_directory: Path) -> None:
    if rdf.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    ax0_r.bar(rdf["Mid_WY"], rdf["ETS_Pairs"], width=0.55, color="0.78", alpha=0.38, zorder=1, label="Window ETS pairs (n)")
    ax0_r.set_ylabel("Window ETS Pairs (n)", color="0.40")
    ax0_r.tick_params(axis="y", labelcolor="0.40")
    ax0.set_zorder(ax0_r.get_zorder() + 1)
    ax0.patch.set_visible(False)

    ax0.plot(rdf["Mid_WY"], rdf["Alpha_GW_Rolling"], "o-", color="navy", lw=2.0, ms=4.5, zorder=4, label="Rolling 2-WY ETS α_GW(t)")
    ax0.axhline(static_alpha, color="crimson", ls="--", lw=1.6, zorder=3, label=f"Full-record static α_GW = {static_alpha:.4f}/d")
    ax0.set_ylabel("α_GW (1/day)")
    no_p_min = mk.get("NonOverlap_MK_p_Min", np.nan)
    no_p_max = mk.get("NonOverlap_MK_p_Max", np.nan)
    ctrl_p = mk.get("Partial_Trend_p_CtrlPairs", np.nan)
    sub_diag = f" | Non-overlap p=[{no_p_min:.3f}, {no_p_max:.3f}] | Pairs-ctrl p={ctrl_p:.3f}" if (np.isfinite(no_p_min) and np.isfinite(ctrl_p)) else ""
    ax0.set_title(
        f"{river_name} – Non-Stationary Rolling 2-Year Recession Dynamics (Trotter et al., 2024)\n"
        f"Hamed–Rao MK: τ={mk['MK_Tau']:+.2f}, p={mk['MK_p_value']:.3f} ({mk['Trend_Direction']}){sub_diag}",
        fontsize=10.2, fontweight="bold",
    )
    ax0.grid(True, alpha=0.3)
    l1, lb1 = ax0.get_legend_handles_labels()
    l2, lb2 = ax0_r.get_legend_handles_labels()
    ax0.legend(l1 + l2, lb1 + lb2, fontsize=8.2, loc="upper right")

    ax1 = axes[1]
    ax1.plot(rdf["Mid_WY"], rdf["Half_Life_Rolling_Days"], "s-", color="darkgreen", lw=1.9, ms=4.5, label="Rolling 2-WY groundwater half-life t½ (days)")
    if np.isfinite(static_alpha) and static_alpha > 0:
        ax1.axhline(np.log(2.0) / static_alpha, color="crimson", ls="--", lw=1.4, label=f"Static half-life = {np.log(2.0)/static_alpha:.1f} d")
    hl_vals = rdf["Half_Life_Rolling_Days"].to_numpy(dtype=float)
    hl_fin = hl_vals[np.isfinite(hl_vals)]
    if len(hl_fin):
        hl_lo, hl_hi = float(np.min(hl_fin)), float(np.max(hl_fin))
        hl_span = max(hl_hi - hl_lo, 2.0)
        ax1.set_ylim(max(0.0, hl_lo - 0.10 * hl_span), hl_hi + 0.28 * hl_span)
    ax1.set_xlabel("Rolling 2-Water-Year Window Midpoint (WY)")
    ax1.set_ylabel(r"Groundwater Half-Life $t_{1/2}$ (days)")
    ax1.grid(True, alpha=0.3)
    _safe_legend(ax1, fontsize=8.5, loc="upper right", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Rolling_Recession_Nonstationarity.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_bootstrap_distribution(boot_gw, boot_time, alpha_gw, alpha_time, river_name, figures_directory):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    panels = [
        (axes[0], boot_gw, alpha_gw, r"ETS Lower-Envelope $\alpha_{\mathrm{GW}}$ (Year-Block Bootstrap; $k_{\mathrm{GW}}$)", "teal"),
        (axes[1], boot_time, alpha_time, r"Matching-Strip Event $\alpha_{\mathrm{MRC}}$ (Event-Block Bootstrap)", "steelblue"),
    ]
    for ax, arr, point_est, title, color in panels:
        valid = arr[np.isfinite(arr)] if arr is not None else np.array([])
        if len(valid) == 0:
            ax.set_title(f"{title} (Insufficient Data)")
            continue
        p5, p95 = np.percentile(valid, [5, 95])
        bc5, bc95 = _bias_corrected_ci(valid, point_est, (0.05, 0.95))
        ax.hist(valid, bins=35, color=color, alpha=0.82, edgecolor="white", linewidth=0.4)
        hl_s = f", $t_{{1/2}}$={np.log(2)/point_est:.1f}d" if (np.isfinite(point_est) and point_est > 0) else ""
        ax.axvline(point_est, color="crimson", lw=2.2, label=f"Point est: {point_est:.4f}/d{hl_s}")
        ax.axvline(p5, color="black", ls="--", lw=1.4, label=f"90% Pct CI: [{p5:.4f}, {p95:.4f}]")
        ax.axvline(p95, color="black", ls="--", lw=1.4)
        if np.isfinite(bc5) and np.isfinite(bc95):
            ax.axvline(bc5, color="darkorange", ls="-.", lw=1.6, label=f"90% BC CI: [{bc5:.4f}, {bc95:.4f}]")
            ax.axvline(bc95, color="darkorange", ls="-.", lw=1.6)
        ax.set_xlabel("Recession coefficient α (1/day)")
        ax.set_ylabel("Bootstrap Frequency")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.3)
        _safe_legend(ax, fontsize=8.3)

    fig.suptitle(f"{river_name} – Block-Bootstrap Uncertainty of Groundwater & Event Recession Rates", fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Alpha_MRC_Bootstrap_CI.png", dpi=FIGURE_DPI)
    plt.close(fig)


def _extract_segments(df_rows: pd.DataFrame, working: pd.DataFrame) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    segments, ets_pairs = [], []
    for _, row in df_rows.iterrows():
        s_idx = int(float(row["Baseflow_Start_Index"]))
        e_idx = int(float(row["Baseflow_End_Index"]))
        q_late = working.iloc[s_idx:e_idx + 1]["Streamflow"].to_numpy(dtype=float)
        q_late = q_late[np.isfinite(q_late) & (q_late > 0)]
        if len(q_late) >= 2:
            segments.append(q_late)
            ets_pairs.append(extract_ets_recession_pairs(q_late, epsilon=DISCHARGE_EPSILON))
    return segments, ets_pairs


def process_mrc_analysis(
    river_name: str,
    data: pd.DataFrame,
    results_directory: Path,
    wy_start_month: int = 10,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    random_seed: int = RANDOM_SEED,
    good_quality_only: bool = MRC_GOOD_QUALITY_ONLY,
) -> dict:
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures" / "01_Shared_Figures"
    wy_figures_directory = results_directory / "Figures" / "03_Water_Year_Analysis"
    figures_directory.mkdir(parents=True, exist_ok=True)
    wy_figures_directory.mkdir(parents=True, exist_ok=True)
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    alpha_file = tables_directory / "alpha_estimates.csv"
    if not alpha_file.exists():
        raise FileNotFoundError(f"Alpha estimates file not found: {alpha_file}")

    alpha_df = pd.read_csv(alpha_file)
    working = data.reset_index(drop=True).copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")

    gw_env = fit_ets_lower_envelope_and_percentile_family(
        dates=working["Date"],
        q=working["Streamflow"].to_numpy(dtype=float),
        wy_start_month=wy_start_month,
        n_boot=n_bootstrap,
        seed=random_seed,
    )

    rolling_df, rolling_mk = compute_rolling_recession_nonstationarity(gw_env)
    rolling_df.to_csv(tables_directory / "rolling_recession_nonstationarity.csv", index=False, encoding="utf-8-sig")
    if gw_env.get("valid", False) and not rolling_df.empty:
        plot_rolling_nonstationarity(rolling_df, rolling_mk, gw_env["alpha_gw"], river_name, wy_figures_directory)

    if alpha_df.empty or "Status" not in alpha_df.columns:
        all_valid = pd.DataFrame()
    else:
        mask = alpha_df["Status"].eq("Success")
        if MRC_EXCLUDE_DISCONTINUITIES and "Regime_Discontinuity_Flag" in alpha_df.columns:
            clean_mask = mask & (~alpha_df["Regime_Discontinuity_Flag"].fillna(False).astype(bool))
            if int(clean_mask.sum()) >= 3:
                mask = clean_mask
        if good_quality_only and "Quality" in alpha_df.columns:
            good_mask = mask & alpha_df["Quality"].eq("Good")
            if int(good_mask.sum()) >= 3:
                mask = good_mask
        all_valid = alpha_df[mask].copy()

    valid_q_series = working["Streamflow"].dropna()
    valid_q_series = valid_q_series[valid_q_series > 0]
    q_thresh = float(valid_q_series.quantile(MRC_LOW_FLOW_QUANTILE)) if not valid_q_series.empty else np.inf

    if not all_valid.empty:
        start_flows = [float(working["Streamflow"].iloc[int(float(r["Baseflow_Start_Index"]))]) for _, r in all_valid.iterrows()]
        all_valid = all_valid.copy()
        all_valid["_Q_Start"] = start_flows
        low_flow_valid = all_valid[all_valid["_Q_Start"] <= q_thresh].copy()
        deep_valid = all_valid[
            (all_valid["Baseflow_Observation_Count"] >= DEEP_DROUGHT_LENGTH)
            & (all_valid["Q_Start_Percentile"].le(DEEP_DROUGHT_MAX_Q0_PCT) if "Q_Start_Percentile" in all_valid.columns else True)
        ].copy()
    else:
        low_flow_valid = pd.DataFrame()
        deep_valid = pd.DataFrame()

    q_pct_label = int(round(MRC_LOW_FLOW_QUANTILE * 100))
    if len(low_flow_valid) >= MRC_MIN_TIER_WINDOWS:
        selected = low_flow_valid
        mrc_source = f"Low_Mod_Flow (Q0<=Q{q_pct_label})"
    elif len(deep_valid) >= MRC_MIN_TIER_WINDOWS:
        selected = deep_valid
        mrc_source = f"Deep_Drought (>={DEEP_DROUGHT_LENGTH}d)"
    else:
        selected = all_valid
        mrc_source = "All_Events"

    segments, ets_pairs_per_segment = _extract_segments(selected, working)
    all_segments, all_ets_pairs = _extract_segments(all_valid, working)
    total_obs = int(sum(len(s) for s in segments))

    if len(segments) < 2 and not gw_env.get("valid", False):
        empty = {
            "River": river_name, "Status": "Insufficient_Data", "MRC_Source": mrc_source,
            "Windows_Used": len(segments), "Total_All_Windows": len(all_segments), "Total_Observations": total_obs,
            "Alpha_GW_LowerEnvelope": np.nan, "Recession_Constant_k_GW": np.nan, "Half_Life_GW_Days": np.nan,
            "GW_CI_5_percent": np.nan, "GW_CI_95_percent": np.nan, "GW_BN_a": np.nan, "GW_BN_b": np.nan,
            "Alpha_MRC_TimeBased": np.nan, "Alpha_MRC_StateBased": np.nan, "MRC_BN_b": np.nan,
            "CI_5_percent": np.nan, "CI_95_percent": np.nan,
            "Rolling_Alpha_MK_p": np.nan, "Rolling_Alpha_Trend": "Insufficient_Data",
        }
        pd.DataFrame([empty]).to_csv(tables_directory / "mrc_parameters.csv", index=False)
        print("⚠ Insufficient recession data to construct MRC.")
        return empty

    ms = fit_matching_strip_mrc(segments, epsilon=DISCHARGE_EPSILON) if len(segments) >= 2 else {"valid": False}
    st = fit_state_based_mrc(ets_pairs_per_segment, epsilon=DISCHARGE_EPSILON) if len(segments) >= 2 else {"valid": False}

    if len(all_segments) >= 2:
        ms_all = fit_matching_strip_mrc(all_segments, epsilon=DISCHARGE_EPSILON)
        st_all = fit_state_based_mrc(all_ets_pairs, epsilon=DISCHARGE_EPSILON)
        all_alpha_time = ms_all["alpha_time"] if ms_all.get("valid", False) else np.nan
        all_alpha_state = st_all["alpha_state"] if st_all.get("valid", False) else np.nan
    else:
        all_alpha_time = all_alpha_state = np.nan

    alpha_time = ms["alpha_time"] if ms.get("valid", False) else np.nan
    alpha_state = st["alpha_state"] if st.get("valid", False) else np.nan
    bn_a = st["bn_a"] if st.get("valid", False) else np.nan
    bn_b = st["bn_b"] if st.get("valid", False) else np.nan
    bn_r2 = st["bn_r2"] if st.get("valid", False) else np.nan

    rng = np.random.default_rng(random_seed)
    m_events = len(segments)
    boot_time = np.full(n_bootstrap, np.nan, dtype=float)
    boot_state = np.full(n_bootstrap, np.nan, dtype=float)
    boot_bn_b = np.full(n_bootstrap, np.nan, dtype=float)

    if m_events >= 2:
        seg_num = np.empty(m_events, dtype=float)
        seg_den = np.empty(m_events, dtype=float)
        for k, q in enumerate(segments):
            t = np.arange(len(q), dtype=float)
            lq = np.log(np.clip(q, DISCHARGE_EPSILON, None))
            dt, dlq = t - np.mean(t), lq - np.mean(lq)
            seg_num[k] = float(np.sum(dt * dlq))
            seg_den[k] = float(np.sum(dt ** 2))

        ets_log_segs = [
            (np.log(np.clip(p[0], DISCHARGE_EPSILON, None)), np.log(np.clip(p[1], 1e-12, None)))
            for p in ets_pairs_per_segment
        ]
        for b_iter in range(n_bootstrap):
            chosen = rng.integers(0, m_events, size=m_events)
            denom = float(np.sum(seg_den[chosen]))
            if denom > np.finfo(float).eps:
                a_t = float(-np.sum(seg_num[chosen]) / denom)
                if a_t > 0:
                    boot_time[b_iter] = a_t
            lq_l = [ets_log_segs[idx][0] for idx in chosen if len(ets_log_segs[idx][0]) > 0]
            if lq_l:
                lq_cat = np.concatenate(lq_l)
                if len(lq_cat) >= 5:
                    ldq_cat = np.concatenate([ets_log_segs[idx][1] for idx in chosen if len(ets_log_segs[idx][1]) > 0])
                    a_s, b_s, _ = _fit_quantile_envelope_log(lq_cat, ldq_cat, quantile=0.50, n_bins=MRC_N_BINS, min_bin_count=MRC_MIN_BIN_COUNT)
                    if np.isfinite(a_s) and a_s > 0:
                        boot_state[b_iter] = a_s
                        boot_bn_b[b_iter] = b_s

    valid_bt = boot_time[np.isfinite(boot_time)]
    valid_bs = boot_state[np.isfinite(boot_state)]

    time_mean = float(np.mean(valid_bt)) if len(valid_bt) else np.nan
    time_std = float(np.std(valid_bt, ddof=1)) if len(valid_bt) > 1 else np.nan
    time_ci_5, time_ci_95 = tuple(float(v) for v in np.percentile(valid_bt, [5, 95])) if len(valid_bt) else (np.nan, np.nan)
    time_ci_2_5, time_ci_97_5 = tuple(float(v) for v in np.percentile(valid_bt, [2.5, 97.5])) if len(valid_bt) else (np.nan, np.nan)

    state_mean = float(np.mean(valid_bs)) if len(valid_bs) else np.nan
    state_std = float(np.std(valid_bs, ddof=1)) if len(valid_bs) > 1 else np.nan
    state_ci_5, state_ci_95 = tuple(float(v) for v in np.percentile(valid_bs, [5, 95])) if len(valid_bs) else (np.nan, np.nan)

    if ms.get("valid", False):
        t_max_time = float(np.max(ms["aligned_t"]))
        t_grid_time = np.linspace(0.0, t_max_time, 250)
        q_mrc_time = ms["q_ref"] * np.exp(-alpha_time * t_grid_time)
        q_mrc_time_low = ms["q_ref"] * np.exp(-time_ci_95 * t_grid_time) if np.isfinite(time_ci_95) else q_mrc_time
        q_mrc_time_high = ms["q_ref"] * np.exp(-time_ci_5 * t_grid_time) if np.isfinite(time_ci_5) else q_mrc_time
        pd.DataFrame({
            "Time_Days": t_grid_time, "Q_MRC_TimeBased": q_mrc_time,
            "Q_MRC_CI_5": q_mrc_time_low, "Q_MRC_CI_95": q_mrc_time_high,
        }).to_csv(tables_directory / "mrc_time_based_curve.csv", index=False)
        plot_time_based_mrc(
            ms, t_grid_time, q_mrc_time, q_mrc_time_low, q_mrc_time_high, mrc_source, river_name, figures_directory,
            bc_ci_bounds=_bias_corrected_ci(valid_bt, alpha_time, (0.05, 0.95)),
            alpha_gw_ets=float(gw_env["alpha_gw"]) if gw_env.get("valid", False) else np.nan,
            q_min_obs=float(gw_env.get("q_min_obs", np.nan)) if gw_env.get("valid", False) else np.nan,
        )

    pct_summary_rows = []
    if gw_env.get("valid", False):
        q_max_gw = float(gw_env["q_cap"])
        q_floor_obs = max(float(gw_env.get("q_min_obs", np.min(gw_env["q_pairs"]))), DISCHARGE_EPSILON)
        t_hor_gw = float(np.log(q_max_gw / q_floor_obs) / max(gw_env["alpha_gw"], 1e-4))
        t_grid_state = np.linspace(0.0, min(max(t_hor_gw, 40.0), 365.0), 250)

        def _mask_below_floor(arr: np.ndarray, floor_val: float) -> np.ndarray:
            """Stop MRC cleanly at the river's observed minimum flow (no unphysical zero extrapolation)."""
            out_a = np.asarray(arr, dtype=float).copy()
            below = np.where(out_a < floor_val)[0]
            if len(below) > 0:
                first_b = int(below[0])
                out_a[first_b] = floor_val
                if first_b + 1 < len(out_a):
                    out_a[first_b + 1:] = np.nan
            return out_a

        q_gw_lin = _mask_below_floor(q_max_gw * np.exp(-gw_env["alpha_gw"] * t_grid_state), q_floor_obs)
        q_gw_nl_raw = integrate_power_law_mrc(q_max_gw, gw_env["a_env"], gw_env["b_env"], t_grid_state, q_floor=max(q_floor_obs * 0.5, DISCHARGE_EPSILON))
        q_gw_nl = _mask_below_floor(q_gw_nl_raw, q_floor_obs)
        q_gw_low = _mask_below_floor(q_max_gw * np.exp(-gw_env["gw_ci_95"] * t_grid_state), q_floor_obs) if np.isfinite(gw_env["gw_ci_95"]) else q_gw_lin
        q_gw_high = _mask_below_floor(q_max_gw * np.exp(-gw_env["gw_ci_5"] * t_grid_state), q_floor_obs) if np.isfinite(gw_env["gw_ci_5"]) else q_gw_lin

        pct_curves = {}
        state_curve_dict = {
            "Time_Days": t_grid_state, "Q_MRC_GW_Linear": q_gw_lin,
            "Q_MRC_GW_Nonlinear": q_gw_nl, "Q_MRC_GW_CI_5": q_gw_low, "Q_MRC_GW_CI_95": q_gw_high,
        }
        for pct, pinfo in sorted(gw_env["percentile_family"].items()):
            a_p = pinfo["Alpha_Per_Day"]
            if np.isfinite(a_p) and a_p > 0:
                q_p_curve = _mask_below_floor(q_max_gw * np.exp(-a_p * t_grid_state), q_floor_obs)
            else:
                q_p_curve = np.full_like(t_grid_state, np.nan)
            pct_curves[pct] = q_p_curve
            state_curve_dict[f"Q_MRC_P{pct}"] = q_p_curve
            pct_summary_rows.append({k: v for k, v in pinfo.items() if k not in ("bin_q", "bin_dq")})

        pd.DataFrame(state_curve_dict).to_csv(tables_directory / "mrc_state_based_curve.csv", index=False)
        pd.DataFrame(pct_summary_rows).to_csv(tables_directory / "mrc_percentile_family.csv", index=False, encoding="utf-8-sig")
        plot_state_based_and_percentile_mrc(gw_env, st, t_grid_state, pct_curves, q_gw_lin, q_gw_nl, q_gw_low, q_gw_high, river_name, figures_directory)
    else:
        pd.DataFrame(columns=["Percentile", "Alpha_Per_Day", "Recession_Constant_k", "Half_Life_Days", "BN_a", "BN_b", "BN_R2"]).to_csv(
            tables_directory / "mrc_percentile_family.csv", index=False
        )

    boot_gw_arr = gw_env["gw_boot"] if gw_env.get("valid", False) else np.full(n_bootstrap, np.nan)
    pd.DataFrame({
        "Alpha_GW_ETS_Boot": boot_gw_arr,
        "Alpha_MRC_TimeBased_Boot": boot_time,
        "Alpha_MRC_StateBased_Boot": boot_state,
        "BN_b_Boot": boot_bn_b,
    }).to_csv(tables_directory / "mrc_bootstrap_distribution.csv", index=False)

    plot_bootstrap_distribution(
        boot_gw=boot_gw_arr, boot_time=boot_time,
        alpha_gw=gw_env["alpha_gw"] if gw_env.get("valid", False) else np.nan,
        alpha_time=alpha_time, river_name=river_name, figures_directory=figures_directory,
    )

    fam = gw_env.get("percentile_family", {}) if gw_env.get("valid", False) else {}
    params_record = {
        "Status": "Success",
        "GW_Envelope_Method": f"BN_ETS_LowerEnvelope_P{gw_env['quantile_pct']}" if gw_env.get("valid", False) else "Fallback_EventMRC",
        "GW_Envelope_Pairs": gw_env["n_pairs"] if gw_env.get("valid", False) else 0,
        "Alpha_GW_LowerEnvelope": gw_env["alpha_gw"] if gw_env.get("valid", False) else np.nan,
        "Recession_Constant_k_GW": gw_env["k_gw"] if gw_env.get("valid", False) else np.nan,
        "Half_Life_GW_Days": gw_env["half_life_gw"] if gw_env.get("valid", False) else np.nan,
        "GW_CI_5_percent": gw_env["gw_ci_5"] if gw_env.get("valid", False) else np.nan,
        "GW_CI_95_percent": gw_env["gw_ci_95"] if gw_env.get("valid", False) else np.nan,
        "GW_CI_2_5_percent": gw_env["gw_ci_2_5"] if gw_env.get("valid", False) else np.nan,
        "GW_CI_97_5_percent": gw_env["gw_ci_97_5"] if gw_env.get("valid", False) else np.nan,
        "GW_BC_CI_5_percent": gw_env["gw_bc_ci_5"] if gw_env.get("valid", False) else np.nan,
        "GW_BC_CI_95_percent": gw_env["gw_bc_ci_95"] if gw_env.get("valid", False) else np.nan,
        "GW_BC_CI_2_5_percent": gw_env["gw_bc_ci_2_5"] if gw_env.get("valid", False) else np.nan,
        "GW_BC_CI_97_5_percent": gw_env["gw_bc_ci_97_5"] if gw_env.get("valid", False) else np.nan,
        "GW_BN_a": gw_env["a_env"] if gw_env.get("valid", False) else np.nan,
        "GW_BN_b": gw_env["b_env"] if gw_env.get("valid", False) else np.nan,
        "GW_BN_R2": gw_env["r2_env"] if gw_env.get("valid", False) else np.nan,
        "MRC_P10_Alpha": fam[10]["Alpha_Per_Day"] if 10 in fam else np.nan,
        "MRC_P25_Alpha": fam[25]["Alpha_Per_Day"] if 25 in fam else np.nan,
        "MRC_P50_Alpha": fam[50]["Alpha_Per_Day"] if 50 in fam else np.nan,
        "MRC_P75_Alpha": fam[75]["Alpha_Per_Day"] if 75 in fam else np.nan,
        "MRC_P90_Alpha": fam[90]["Alpha_Per_Day"] if 90 in fam else np.nan,
        "Rolling_2yr_Windows": len(rolling_df),
        "Rolling_Alpha_CV": rolling_mk.get("Rolling_CV", np.nan),
        "Rolling_Alpha_MK_Tau": rolling_mk.get("MK_Tau", np.nan),
        "Rolling_Alpha_MK_p": rolling_mk.get("MK_p_value", np.nan),
        "Rolling_Alpha_Sen_Per_Decade": rolling_mk.get("Sen_Slope_Per_Decade", np.nan),
        "Rolling_Alpha_Trend": rolling_mk.get("Trend_Direction", "Insufficient_Data"),
        "Rolling_NonOverlap_MK_Tau": rolling_mk.get("NonOverlap_MK_Tau_Mean", np.nan),
        "Rolling_NonOverlap_MK_p_Min": rolling_mk.get("NonOverlap_MK_p_Min", np.nan),
        "Rolling_NonOverlap_MK_p_Max": rolling_mk.get("NonOverlap_MK_p_Max", np.nan),
        "Rolling_ETS_Pairs_Alpha_rho": rolling_mk.get("ETS_Pairs_Alpha_Spearman_rho", np.nan),
        "Rolling_Partial_Trend_p_CtrlPairs": rolling_mk.get("Partial_Trend_p_CtrlPairs", np.nan),
        "MRC_Source": mrc_source,
        "Windows_Used": m_events,
        "Total_All_Windows": len(all_segments),
        "Total_Observations": total_obs,
        "Alpha_MRC_TimeBased": alpha_time,
        "Recession_Constant_k_TimeBased": float(np.exp(-alpha_time)) if np.isfinite(alpha_time) else np.nan,
        "Q_Ref_TimeBased": ms["q_ref"] if ms.get("valid", False) else np.nan,
        "TimeBased_R2_Log": ms["r2_log"] if ms.get("valid", False) else np.nan,
        "TimeBased_NSE": ms["NSE"] if ms.get("valid", False) else np.nan,
        "TimeBased_RMSE": ms["RMSE"] if ms.get("valid", False) else np.nan,
        "TimeBased_NRMSE_%": ms["NRMSE_%"] if ms.get("valid", False) else np.nan,
        "TimeBased_KGE": ms["KGE"] if ms.get("valid", False) else np.nan,
        "Alpha_MRC_StateBased": alpha_state,
        "Alpha_State_Effective_At_Qmed": st["alpha_eff_qmed"] if st.get("valid", False) else np.nan,
        "Q_Median_Baseflow_Pairs": st["q_med_pairs"] if st.get("valid", False) else np.nan,
        "MRC_Linearity_Class": st["linearity_class"] if st.get("valid", False) else "Unknown",
        "Recession_Constant_k_StateBased": float(np.exp(-alpha_state)) if np.isfinite(alpha_state) else np.nan,
        "MRC_BN_a": bn_a, "MRC_BN_b": bn_b, "MRC_BN_R2": bn_r2,
        "Event_Median_BN_b": float(all_valid["LinearReservoir_Slope"].median()) if (not all_valid.empty and "LinearReservoir_Slope" in all_valid.columns) else np.nan,
        "AllEvents_Alpha_MRC_TimeBased": all_alpha_time,
        "AllEvents_Alpha_MRC_StateBased": all_alpha_state,
        "Alpha_MRC_mean": time_mean, "Alpha_MRC_std": time_std,
        "CI_5_percent": time_ci_5, "CI_95_percent": time_ci_95,
        "CI_2_5_percent": time_ci_2_5, "CI_97_5_percent": time_ci_97_5,
        "StateBased_Boot_Mean": state_mean, "StateBased_Boot_Std": state_std,
        "StateBased_CI_5_percent": state_ci_5, "StateBased_CI_95_percent": state_ci_95,
        "Bootstrap_Method": "WaterYearBlock_ETS_GW_and_EventBlock_MRC",
        "Bootstrap_Iterations": n_bootstrap,
    }
    pd.DataFrame([params_record]).to_csv(tables_directory / "mrc_parameters.csv", index=False)

    print(
        f"✔ ETS Lower-Envelope GW: α_GW={params_record['Alpha_GW_LowerEnvelope']:.5f}/d "
        f"(k_GW={params_record['Recession_Constant_k_GW']:.4f}, t½={params_record['Half_Life_GW_Days']:.1f}d, "
        f"90% CI [{params_record['GW_CI_5_percent']:.5f}, {params_record['GW_CI_95_percent']:.5f}], "
        f"b_env={params_record['GW_BN_b']:.2f}, R²={params_record['GW_BN_R2']:.2f})"
    )
    print(
        f"✔ Percentile-Family MRC (McMahon et al. 2026): "
        f"P10={params_record['MRC_P10_Alpha']:.4f} | P25={params_record['MRC_P25_Alpha']:.4f} | "
        f"P50={params_record['MRC_P50_Alpha']:.4f} | P75={params_record['MRC_P75_Alpha']:.4f} | P90={params_record['MRC_P90_Alpha']:.4f} /d"
    )
    print(
        f"✔ Rolling 2-yr Non-Stationarity (Trotter et al. 2024): {len(rolling_df)} windows, "
        f"CV={rolling_mk.get('Rolling_CV', np.nan):.2f}, MK τ={rolling_mk.get('MK_Tau', np.nan):+.2f} (p={rolling_mk.get('MK_p_value', np.nan):.3f})"
    )

    return {"River": river_name, **params_record}
