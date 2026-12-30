"""
Stage 3: Physically strict event-scale recession window detection (v6).

Enforces four hydrological validity rules on every detected window:
1. Post-peak & post-inflection delay + no local-peak starts:
   - Skips at least 3 days after the primary peak AND past the steepest-drop
     inflection point (argmax(-dQ/dt) within the first 7 days).
   - Never starts on a local peak (requires Q[start] <= Q[start-1] AND
     Q[start+1] <= Q[start]) and stays >= 2 days past any interior local peak.
2. Rejects concave-down storm shoulders & flat stuck plateaus:
   - Requires non-concave-down log-Q curvature (quadratic coef >= -0.002) and
     late-half decay slope <= 1.8x early-half decay slope.
   - Requires >= 60% strictly declining daily steps and <= 2 consecutive flat steps.
3. Strict RAW discharge spike/rebound limits:
   - Raw rebound <= 15% above running minimum and max single-day rise <= 15%,
     with trailing rising tails trimmed.
4. Block-slope consistency & fit quality:
   - Monotonic decreasing block log-means, negative block slopes, CV <= 0.60,
     net decline >= 10%, and log-linear R2 >= 0.65.
"""

from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import BASEFLOW_CONFIG, INPUT_CONFIG, PLOTTING_CONFIG

DISCHARGE_UNIT = INPUT_CONFIG.discharge_unit


SMOOTHING_WINDOW = BASEFLOW_CONFIG.smoothing_window
RECOVERY_PERSISTENCE = BASEFLOW_CONFIG.recovery_persistence
MINIMUM_RECOVERY_FRACTION = BASEFLOW_CONFIG.minimum_recovery_fraction
RECOVERY_NOISE_MULTIPLIER = BASEFLOW_CONFIG.recovery_noise_multiplier
ALLOW_TERMINAL_PEAK_RISE_ENDPOINT = BASEFLOW_CONFIG.allow_terminal_peak_rise_endpoint

MINIMUM_CANDIDATE_LENGTH = BASEFLOW_CONFIG.minimum_candidate_length
MINIMUM_BASEFLOW_LENGTH = BASEFLOW_CONFIG.minimum_baseflow_length_days
DEEP_DROUGHT_LENGTH = BASEFLOW_CONFIG.deep_drought_length_days
DEEP_DROUGHT_MAX_Q0_PCT = BASEFLOW_CONFIG.deep_drought_max_start_percentile
MINIMUM_POST_PEAK_EXCLUSION_DAYS = BASEFLOW_CONFIG.minimum_post_peak_exclusion_days
MINIMUM_DAYS_AFTER_LOCAL_PEAK = BASEFLOW_CONFIG.minimum_days_after_local_peak
REQUIRE_POST_INFLECTION_START = BASEFLOW_CONFIG.require_post_inflection_start
INFLECTION_SEARCH_DAYS = BASEFLOW_CONFIG.inflection_search_days

NUMBER_OF_BLOCKS = BASEFLOW_CONFIG.number_of_blocks
SHORT_WINDOW_BLOCKS = BASEFLOW_CONFIG.short_window_blocks
SHORT_WINDOW_THRESHOLD = BASEFLOW_CONFIG.short_window_threshold_days
MINIMUM_BLOCK_LENGTH = BASEFLOW_CONFIG.minimum_block_length
MAXIMUM_BLOCK_SLOPE_CV = BASEFLOW_CONFIG.maximum_block_slope_cv
MINIMUM_NET_DECLINE_FRACTION = BASEFLOW_CONFIG.minimum_net_decline_fraction
MINIMUM_WINDOW_R2 = BASEFLOW_CONFIG.minimum_window_r2
MAXIMUM_RAW_REBOUND_FRACTION = BASEFLOW_CONFIG.maximum_raw_rebound_fraction
MAXIMUM_SINGLE_DAY_RISE_FRACTION = BASEFLOW_CONFIG.maximum_single_day_rise_fraction
MINIMUM_STRICT_DECLINING_FRACTION = BASEFLOW_CONFIG.minimum_strict_declining_fraction
MAXIMUM_CONSECUTIVE_FLAT_STEPS = BASEFLOW_CONFIG.maximum_consecutive_flat_steps
FLAT_STEP_REL_TOL = BASEFLOW_CONFIG.flat_step_relative_tolerance
MINIMUM_LOG_QUAD_CURVATURE = BASEFLOW_CONFIG.minimum_log_quadratic_curvature
MAXIMUM_LATE_TO_EARLY_SLOPE_RATIO = BASEFLOW_CONFIG.maximum_late_to_early_slope_ratio
REQUIRE_DECLINING_START = BASEFLOW_CONFIG.require_declining_start
REQUIRE_MONOTONIC_BLOCK_MEANS = BASEFLOW_CONFIG.require_monotonic_block_means

CONTEXT_DAYS = PLOTTING_CONFIG.context_days
FIGURE_DPI = PLOTTING_CONFIG.figure_dpi

CONFIRMED_ENDPOINT_SOURCES = {
    "Persistent_Recovery",
    "Terminal_Rise_To_Next_Peak",
}


def validate_discharge(Q):
    """Return finite, strictly positive discharge as a 1D float NumPy array."""
    q = np.asarray(Q, dtype=float).reshape(-1)
    if len(q) == 0 or not np.all(np.isfinite(q)) or np.any(q <= 0):
        return None
    return q


def robust_sigma(values) -> float:
    """Robust standard deviation based on MAD."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return float(1.4826 * mad)


def centered_rolling_median(values, window: int) -> np.ndarray:
    """Centered moving median with partial windows at boundaries."""
    if window < 1:
        raise ValueError("Smoothing window must be at least 1.")
    return (
        pd.Series(values)
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def linear_slope_and_r2(values) -> tuple[float, float]:
    """OLS slope and R2 against equally spaced observation indices."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.all(np.isfinite(values)):
        return np.nan, np.nan
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    fit = intercept + slope * x
    ss_res = float(np.sum((values - fit) ** 2))
    ss_tot = float(np.sum((values - np.mean(values)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > np.finfo(float).eps else np.nan
    return float(slope), r2


def linear_slope(values) -> float:
    """OLS slope against equally spaced observation indices."""
    slope, _ = linear_slope_and_r2(values)
    return slope


def max_consecutive_flat_steps(values: np.ndarray, rel_tol: float = FLAT_STEP_REL_TOL) -> int:
    """Longest consecutive run of practically identical daily discharge steps."""
    if len(values) < 2:
        return 0
    max_run = cur_run = 0
    for i in range(len(values) - 1):
        if abs(values[i + 1] - values[i]) / max(values[i], 1e-9) <= rel_tol:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return int(max_run)


def estimate_recovery_noise(log_q, smoothed_log_q) -> tuple[float, str]:
    """Estimate short-term noise from first differences of smoothing residuals."""
    residuals = np.asarray(log_q, dtype=float) - np.asarray(smoothed_log_q, dtype=float)
    if len(residuals) >= 3:
        sigma = robust_sigma(np.diff(residuals)) / np.sqrt(2.0)
        if sigma > np.finfo(float).eps:
            return float(sigma), "Differenced_Smoothing_Residuals"

    differences = np.diff(np.asarray(log_q, dtype=float))
    sigma = robust_sigma(differences) / np.sqrt(2.0)
    if sigma > np.finfo(float).eps:
        return float(sigma), "Differenced_Log_Discharge_Fallback"

    return 0.0, "Zero_Robust_Spread"


def is_true_flag(value) -> bool:
    """Safely interpret Boolean-like CSV/DataFrame values."""
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value == 1)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _refine_trough_index(raw_log_q: np.ndarray, approx_idx: int, upper_bound: int, half_w: int) -> int:
    """Snap a smoothed minimum to the true raw minimum within +/- half_w (capped at upper_bound)."""
    lo = max(0, approx_idx - half_w)
    hi = min(upper_bound, approx_idx + half_w)
    if hi < lo:
        return approx_idx
    segment = raw_log_q[lo:hi + 1]
    min_val = np.min(segment)
    ties = np.where(np.isclose(segment, min_val, rtol=0.0, atol=1e-12))[0]
    return int(lo + ties[-1])


def detect_recession_endpoint(
    Q,
    smoothing_window: int = SMOOTHING_WINDOW,
    recovery_persistence: int = RECOVERY_PERSISTENCE,
    minimum_recovery_fraction: float = MINIMUM_RECOVERY_FRACTION,
    noise_multiplier: float = RECOVERY_NOISE_MULTIPLIER,
    allow_terminal_peak_rise: bool = ALLOW_TERMINAL_PEAK_RISE_ENDPOINT,
    return_details: bool = False,
):
    """Detect the recession endpoint (pre-recovery trough) on a candidate interval."""
    q = validate_discharge(Q)
    if q is None:
        raise ValueError("Discharge must contain finite, strictly positive values.")

    n = len(q)
    eff_smooth = min(smoothing_window, n)
    if n < recovery_persistence + 1:
        result = (n - 1, "Candidate_Boundary_Unconfirmed", np.nan)
        details = {
            "Recovery_Noise_Sigma_Log": np.nan,
            "Recovery_Noise_Estimator": "Insufficient_Observations",
        }
        return (*result, details) if return_details else result

    log_q = np.log(q)
    smoothed = centered_rolling_median(log_q, eff_smooth)
    sigma, sigma_method = estimate_recovery_noise(log_q, smoothed)

    recovery_threshold = max(np.log1p(minimum_recovery_fraction), noise_multiplier * sigma)
    running_minimum = np.minimum.accumulate(smoothed)
    above_recovery_level = (smoothed - running_minimum) >= recovery_threshold

    details = {
        "Recovery_Noise_Sigma_Log": float(sigma),
        "Recovery_Noise_Estimator": sigma_method,
    }
    half_w = eff_smooth // 2

    for i in range(n - recovery_persistence + 1):
        if np.all(above_recovery_level[i:i + recovery_persistence]):
            approx_min = int(np.argmin(smoothed[:i + 1]))
            endpoint_index = _refine_trough_index(log_q, approx_min, i, half_w)
            result = (endpoint_index, "Persistent_Recovery", float(recovery_threshold))
            return (*result, details) if return_details else result

    if allow_terminal_peak_rise:
        raw_min_idx = int(np.argmin(log_q))
        if raw_min_idx < n - 1 and (log_q[-1] - log_q[raw_min_idx]) >= np.log1p(minimum_recovery_fraction):
            result = (raw_min_idx, "Terminal_Rise_To_Next_Peak", float(recovery_threshold))
            return (*result, details) if return_details else result

    result = (n - 1, "Candidate_Boundary_Unconfirmed", float(recovery_threshold))
    return (*result, details) if return_details else result



def compute_discontinuity_diagnostics(q: np.ndarray) -> dict:
    """
    Detect abrupt step discontinuities inside a recession window:
      - Max_1Day_Drop_Fraction: largest single-day relative decrease (Q_t - Q_{t+1}) / Q_t
      - Max_Step_Share_Of_Decline: share of total net window drop occurring in one day
      - Max_To_Mean_LogDrop_Ratio: largest single-day log-drop relative to mean daily log-drop
      - Regime_Discontinuity_Flag: True when a single-day drop >= 25% accounts for >= 45% of
        total decline OR exceeds 3.5x the mean daily log-drop.
    """
    q = np.asarray(q, dtype=float)
    if len(q) < 2 or not np.all(np.isfinite(q)) or np.any(q <= 0):
        return {
            "Max_1Day_Drop_Fraction": np.nan,
            "Max_Step_Share_Of_Decline": np.nan,
            "Max_To_Mean_LogDrop_Ratio": np.nan,
            "Regime_Discontinuity_Flag": False,
        }
    drops = -np.diff(q)
    max_1d_drop = float(np.max(drops / np.maximum(q[:-1], 1e-9)))
    net_drop = float(q[0] - q[-1])
    step_share = float(np.max(drops) / net_drop) if net_drop > 1e-9 else np.nan
    log_drops = -np.diff(np.log(q))
    mean_ld = float(np.mean(log_drops))
    ld_ratio = float(np.max(log_drops) / mean_ld) if mean_ld > 1e-9 else np.nan

    flagged = bool(
        np.isfinite(max_1d_drop)
        and max_1d_drop >= BASEFLOW_CONFIG.discontinuity_max_1d_drop_fraction
        and (
            (np.isfinite(step_share) and step_share >= BASEFLOW_CONFIG.discontinuity_max_step_share)
            or (np.isfinite(ld_ratio) and ld_ratio >= BASEFLOW_CONFIG.discontinuity_max_logdrop_ratio)
        )
    )
    return {
        "Max_1Day_Drop_Fraction": max_1d_drop,
        "Max_Step_Share_Of_Decline": step_share,
        "Max_To_Mean_LogDrop_Ratio": ld_ratio,
        "Regime_Discontinuity_Flag": flagged,
    }


def calculate_block_diagnostics(Q) -> dict:
    """
    Adaptive block diagnostics plus strict RAW spike, flat-step, and log-Q curvature checks.
    """
    q = validate_discharge(Q)
    if q is None or len(q) < 3:
        return {
            "Block_Slopes": [],
            "Block_Log_Means": [],
            "Monotonic_Block_Means": False,
            "Block_Slope_CV": np.nan,
            "All_Block_Slopes_Negative": False,
            "Net_Decline_Fraction": np.nan,
            "Overall_LogQ_Slope": np.nan,
            "Overall_LogQ_R2": np.nan,
            "Max_Raw_Rebound_Fraction": np.nan,
            "Max_1Day_Rise_Fraction": np.nan,
            "Max_1Day_Drop_Fraction": np.nan,
            "Max_Step_Share_Of_Decline": np.nan,
            "Max_To_Mean_LogDrop_Ratio": np.nan,
            "Regime_Discontinuity_Flag": False,
            "Strict_Declining_Fraction": np.nan,
            "Max_Consecutive_Flat_Steps": np.nan,
            "LogQ_Quadratic_Curvature": np.nan,
            "Late_To_Early_Slope_Ratio": np.nan,
            "Declining_Start": False,
        }

    n = len(q)
    log_q = np.log(q)
    t = np.arange(n, dtype=float)
    net_decline = float(1.0 - q[-1] / q[0])
    overall_slope, overall_r2 = linear_slope_and_r2(log_q)

    # Strict RAW discharge checks
    raw_run_min = np.minimum.accumulate(q)
    max_raw_rebound = float(np.max((q - raw_run_min) / raw_run_min))
    max_1day_rise = float(np.max(np.diff(q) / q[:-1]))
    strict_dec_frac = float(np.mean(np.diff(q) < 0))
    flat_steps = max_consecutive_flat_steps(q)
    declining_start = bool(q[1] <= q[0])

    # Shape / curvature checks (reject concave-down storm crests & cliff drops)
    quad_c2 = float(np.polyfit(t, log_q, 2)[0])
    half = n // 2
    s_early = linear_slope(log_q[:half + 1])
    s_late = linear_slope(log_q[half:])
    if np.isfinite(s_early) and np.isfinite(s_late) and s_early < 0 and s_late < 0:
        late_to_early_ratio = float(abs(s_late) / abs(s_early))
    else:
        late_to_early_ratio = np.inf

    n_blocks = NUMBER_OF_BLOCKS if n >= SHORT_WINDOW_THRESHOLD else SHORT_WINDOW_BLOCKS
    min_blk = MINIMUM_BLOCK_LENGTH if n >= SHORT_WINDOW_THRESHOLD else 2

    if n < n_blocks * min_blk:
        return {
            "Block_Slopes": [],
            "Block_Log_Means": [],
            "Monotonic_Block_Means": False,
            "Block_Slope_CV": np.nan,
            "All_Block_Slopes_Negative": False,
            "Net_Decline_Fraction": net_decline,
            "Overall_LogQ_Slope": overall_slope,
            "Overall_LogQ_R2": overall_r2,
            "Max_Raw_Rebound_Fraction": max_raw_rebound,
            "Max_1Day_Rise_Fraction": max_1day_rise,
            **compute_discontinuity_diagnostics(q),
            "Strict_Declining_Fraction": strict_dec_frac,
            "Max_Consecutive_Flat_Steps": flat_steps,
            "LogQ_Quadratic_Curvature": quad_c2,
            "Late_To_Early_Slope_Ratio": late_to_early_ratio,
            "Declining_Start": declining_start,
        }

    blocks = np.array_split(np.arange(n), n_blocks)
    if any(len(block) < min_blk for block in blocks):
        return {
            "Block_Slopes": [],
            "Block_Log_Means": [],
            "Monotonic_Block_Means": False,
            "Block_Slope_CV": np.nan,
            "All_Block_Slopes_Negative": False,
            "Net_Decline_Fraction": net_decline,
            "Overall_LogQ_Slope": overall_slope,
            "Overall_LogQ_R2": overall_r2,
            "Max_Raw_Rebound_Fraction": max_raw_rebound,
            "Max_1Day_Rise_Fraction": max_1day_rise,
            **compute_discontinuity_diagnostics(q),
            "Strict_Declining_Fraction": strict_dec_frac,
            "Max_Consecutive_Flat_Steps": flat_steps,
            "LogQ_Quadratic_Curvature": quad_c2,
            "Late_To_Early_Slope_Ratio": late_to_early_ratio,
            "Declining_Start": declining_start,
        }

    block_slopes = np.asarray([linear_slope(log_q[b]) for b in blocks], dtype=float)
    block_log_means = np.asarray([float(np.mean(log_q[b])) for b in blocks], dtype=float)
    monotonic_means = bool(np.all(np.diff(block_log_means) < 0))

    mean_abs_slope = abs(float(np.mean(block_slopes)))
    if not np.all(np.isfinite(block_slopes)) or mean_abs_slope <= np.finfo(float).eps:
        cv = np.inf
    else:
        cv = float(np.std(block_slopes, ddof=0) / mean_abs_slope)

    return {
        "Block_Slopes": block_slopes.tolist(),
        "Block_Log_Means": block_log_means.tolist(),
        "Monotonic_Block_Means": monotonic_means,
        "Block_Slope_CV": float(cv),
        "All_Block_Slopes_Negative": bool(np.all(block_slopes < 0)),
        "Net_Decline_Fraction": net_decline,
        "Overall_LogQ_Slope": overall_slope,
        "Overall_LogQ_R2": overall_r2,
        "Max_Raw_Rebound_Fraction": max_raw_rebound,
        "Max_1Day_Rise_Fraction": max_1day_rise,
        **compute_discontinuity_diagnostics(q),
        "Strict_Declining_Fraction": strict_dec_frac,
        "Max_Consecutive_Flat_Steps": flat_steps,
        "LogQ_Quadratic_Curvature": quad_c2,
        "Late_To_Early_Slope_Ratio": late_to_early_ratio,
        "Declining_Start": declining_start,
    }


def validate_selected_window(
    Q,
    minimum_length: int = MINIMUM_BASEFLOW_LENGTH,
    maximum_block_slope_cv: float = MAXIMUM_BLOCK_SLOPE_CV,
    minimum_net_decline_fraction: float = MINIMUM_NET_DECLINE_FRACTION,
    minimum_window_r2: float = MINIMUM_WINDOW_R2,
    maximum_raw_rebound_fraction: float = MAXIMUM_RAW_REBOUND_FRACTION,
    maximum_single_day_rise_fraction: float = MAXIMUM_SINGLE_DAY_RISE_FRACTION,
    minimum_strict_declining_fraction: float = MINIMUM_STRICT_DECLINING_FRACTION,
    maximum_consecutive_flat_steps: int = MAXIMUM_CONSECUTIVE_FLAT_STEPS,
    minimum_log_quad_curvature: float = MINIMUM_LOG_QUAD_CURVATURE,
    maximum_late_to_early_slope_ratio: float = MAXIMUM_LATE_TO_EARLY_SLOPE_RATIO,
    require_declining_start: bool = REQUIRE_DECLINING_START,
    require_monotonic_block_means: bool = REQUIRE_MONOTONIC_BLOCK_MEANS,
) -> tuple[bool, str, dict]:
    """Validate a candidate recession window against all physical, curvature, flat-step, and statistical criteria."""
    q = validate_discharge(Q)
    if q is None:
        return False, "Invalid_Discharge", {}
    if len(q) < minimum_length:
        return False, "Window_Too_Short", {}

    diag = calculate_block_diagnostics(q)

    if require_declining_start and not diag["Declining_Start"]:
        return False, "Rising_Start_Step", diag
    if not np.isfinite(diag["Max_Raw_Rebound_Fraction"]) or diag["Max_Raw_Rebound_Fraction"] > maximum_raw_rebound_fraction:
        return False, "Excessive_Raw_Rebound", diag
    if not np.isfinite(diag["Max_1Day_Rise_Fraction"]) or diag["Max_1Day_Rise_Fraction"] > maximum_single_day_rise_fraction:
        return False, "Excessive_1Day_Rise", diag
    if not np.isfinite(diag["Strict_Declining_Fraction"]) or diag["Strict_Declining_Fraction"] < minimum_strict_declining_fraction:
        return False, "Insufficient_Declining_Days", diag
    if not np.isfinite(diag["Max_Consecutive_Flat_Steps"]) or diag["Max_Consecutive_Flat_Steps"] > maximum_consecutive_flat_steps:
        return False, "Flat_Plateau_Detected", diag
    if not np.isfinite(diag["LogQ_Quadratic_Curvature"]) or diag["LogQ_Quadratic_Curvature"] < minimum_log_quad_curvature:
        return False, "Concave_Down_Storm_Shoulder", diag
    if not np.isfinite(diag["Late_To_Early_Slope_Ratio"]) or diag["Late_To_Early_Slope_Ratio"] > maximum_late_to_early_slope_ratio:
        return False, "Steep_Late_Cliff_Shoulder", diag
    if not diag["All_Block_Slopes_Negative"]:
        return False, "Non_Negative_Block_Slope", diag
    if require_monotonic_block_means and not diag["Monotonic_Block_Means"]:
        return False, "Non_Monotonic_Block_Means", diag
    if not np.isfinite(diag["Block_Slope_CV"]) or diag["Block_Slope_CV"] > maximum_block_slope_cv:
        return False, "Excessive_Block_Slope_CV", diag
    if not np.isfinite(diag["Net_Decline_Fraction"]) or diag["Net_Decline_Fraction"] < minimum_net_decline_fraction:
        return False, "Insufficient_Net_Decline", diag
    if not np.isfinite(diag["Overall_LogQ_Slope"]) or diag["Overall_LogQ_Slope"] >= 0:
        return False, "Non_Negative_Overall_Slope", diag
    if not np.isfinite(diag["Overall_LogQ_R2"]) or diag["Overall_LogQ_R2"] < minimum_window_r2:
        return False, "Low_LogLinear_R2", diag

    return True, "Accepted", diag


def select_late_recession_segment(
    full_recession_q,
    start_search_offset: int,
    minimum_length: int = MINIMUM_BASEFLOW_LENGTH,
    minimum_days_after_local_peak: int = MINIMUM_DAYS_AFTER_LOCAL_PEAK,
    maximum_block_slope_cv: float = MAXIMUM_BLOCK_SLOPE_CV,
    minimum_net_decline_fraction: float = MINIMUM_NET_DECLINE_FRACTION,
    minimum_window_r2: float = MINIMUM_WINDOW_R2,
    maximum_raw_rebound_fraction: float = MAXIMUM_RAW_REBOUND_FRACTION,
    maximum_single_day_rise_fraction: float = MAXIMUM_SINGLE_DAY_RISE_FRACTION,
    require_declining_start: bool = REQUIRE_DECLINING_START,
):
    """
    Search full_recession_q[0 .. endpoint] starting at start_search_offset for the
    longest physically valid, spike-free, non-peak-starting recession window.
    Returns inclusive indices relative to full_recession_q.
    """
    q = validate_discharge(full_recession_q)
    if q is None:
        return None, None, {"Reason": "Invalid_Discharge"}

    n = len(q)
    if n - start_search_offset < minimum_length:
        return None, None, {"Reason": "Too_Short"}

    # Locate all local peaks in [0 .. n-1] so we never start on or right after a secondary bump
    local_peaks = [0]
    for j in range(1, n - 1):
        if q[j] > q[j - 1] and q[j] >= q[j + 1]:
            local_peaks.append(j)
    local_peaks_arr = np.asarray(local_peaks, dtype=int)

    best = None  # (length, end_idx, start_idx, diagnostics)

    for start in range(max(1, start_search_offset), n - minimum_length + 1):
        # Rule 1a: Must be strictly non-rising INTO start (never a secondary peak!) AND non-rising OUT of start
        if require_declining_start and (q[start] > q[start - 1] or q[start + 1] > q[start]):
            continue

        # Rule 1b: Must be >= minimum_days_after_local_peak days past the most recent local peak
        prev_peaks = local_peaks_arr[local_peaks_arr <= start]
        if len(prev_peaks) > 0 and (start - int(prev_peaks[-1])) < minimum_days_after_local_peak:
            continue

        # Walk forward only while raw rebound and 1-day jump remain within limits
        rmin = q[start]
        max_end = start
        for j in range(start + 1, n):
            step_rise = (q[j] - q[j - 1]) / q[j - 1]
            if step_rise > maximum_single_day_rise_fraction:
                break
            if q[j] < rmin:
                rmin = q[j]
            if (q[j] - rmin) / rmin > maximum_raw_rebound_fraction:
                break
            max_end = j

        # Trim trailing rising tail so window ends cleanly on a declining/flat step
        while max_end > start and q[max_end] > q[max_end - 1]:
            max_end -= 1

        length = max_end - start + 1
        if length < minimum_length:
            continue
        if best is not None and length < best[0]:
            continue

        passed, reason, diag = validate_selected_window(
            q[start:max_end + 1],
            minimum_length=minimum_length,
            maximum_block_slope_cv=maximum_block_slope_cv,
            minimum_net_decline_fraction=minimum_net_decline_fraction,
            minimum_window_r2=minimum_window_r2,
            maximum_raw_rebound_fraction=maximum_raw_rebound_fraction,
            maximum_single_day_rise_fraction=maximum_single_day_rise_fraction,
            require_declining_start=require_declining_start,
        )
        if passed:
            cand_key = (length, max_end)
            if best is None or cand_key > (best[0], best[1]):
                diag.update({
                    "Reason": reason,
                    "Selected_Start_Index": start,
                    "Selected_End_Index": max_end,
                    "Selected_Length": length,
                })
                best = (length, max_end, start, diag)

    if best is not None:
        return best[2], best[1], best[3]

    return None, None, {"Reason": "No_Qualifying_Physical_Recession"}


def detect_baseflow_window(
    Q,
    minimum_length: int = MINIMUM_BASEFLOW_LENGTH,
    maximum_block_slope_cv: float = MAXIMUM_BLOCK_SLOPE_CV,
    minimum_net_decline_fraction: float = MINIMUM_NET_DECLINE_FRACTION,
    minimum_post_peak_exclusion_days: int = MINIMUM_POST_PEAK_EXCLUSION_DAYS,
    return_diagnostics: bool = False,
):
    """Detect a physically valid, post-inflection, spike-free recession window within one candidate interval."""
    q = validate_discharge(Q)
    if q is None:
        result = (None, None, {"Status": "Invalid_Discharge"})
        return result if return_diagnostics else result[:2]

    if len(q) < MINIMUM_CANDIDATE_LENGTH:
        result = (None, None, {"Status": "Candidate_Too_Short"})
        return result if return_diagnostics else result[:2]

    endpoint, endpoint_source, recovery_threshold, endpoint_details = (
        detect_recession_endpoint(q, return_details=True)
    )

    is_confirmed = endpoint_source in CONFIRMED_ENDPOINT_SOURCES
    endpoint_info = {
        "Endpoint_Source": endpoint_source,
        "Endpoint_Confidence": "Confirmed" if is_confirmed else "Unconfirmed",
        "Endpoint_Local_Index": int(endpoint),
        "Recovery_Threshold_Log": recovery_threshold,
        **endpoint_details,
    }

    if not is_confirmed:
        result = (None, None, {"Status": "Candidate_Boundary_Unconfirmed", **endpoint_info})
        return result if return_diagnostics else result[:2]

    # Compute post-peak + post-inflection start offset
    offset = max(1, int(minimum_post_peak_exclusion_days))
    if REQUIRE_POST_INFLECTION_START and endpoint >= 3:
        drop_window = min(INFLECTION_SEARCH_DAYS, endpoint)
        drops = -np.diff(q[:drop_window + 1])
        steepest_idx = int(np.argmax(drops)) + 1
        offset = max(offset, steepest_idx)

    if endpoint < offset or (endpoint - offset + 1) < minimum_length:
        result = (
            None,
            None,
            {"Status": "Insufficient_Length_Before_Confirmed_Endpoint", **endpoint_info},
        )
        return result if return_diagnostics else result[:2]

    start_idx, end_idx, diagnostics = select_late_recession_segment(
        q[:endpoint + 1],
        start_search_offset=offset,
        minimum_length=minimum_length,
        maximum_block_slope_cv=maximum_block_slope_cv,
        minimum_net_decline_fraction=minimum_net_decline_fraction,
    )

    if start_idx is None:
        diagnostics.update({"Status": "No_Qualifying_Late_Window", **endpoint_info})
        result = (None, None, diagnostics)
        return result if return_diagnostics else result[:2]

    selected_q = q[start_idx:end_idx + 1]
    raw_passed, raw_reason, raw_diag = validate_selected_window(
        selected_q,
        minimum_length=minimum_length,
        maximum_block_slope_cv=maximum_block_slope_cv,
        minimum_net_decline_fraction=minimum_net_decline_fraction,
    )

    raw_fields = {
        "Raw_Block_Slopes": raw_diag.get("Block_Slopes"),
        "Raw_Block_Slope_CV": raw_diag.get("Block_Slope_CV", np.nan),
        "Raw_All_Block_Slopes_Negative": raw_diag.get("All_Block_Slopes_Negative", False),
        "Raw_Monotonic_Block_Means": raw_diag.get("Monotonic_Block_Means", False),
        "Raw_Net_Decline_Fraction": raw_diag.get("Net_Decline_Fraction", np.nan),
        "Raw_Overall_LogQ_Slope": raw_diag.get("Overall_LogQ_Slope", np.nan),
        "Raw_Overall_LogQ_R2": raw_diag.get("Overall_LogQ_R2", np.nan),
        "Raw_Max_Rebound_Fraction": raw_diag.get("Max_Raw_Rebound_Fraction", np.nan),
        "Raw_Max_1Day_Rise_Fraction": raw_diag.get("Max_1Day_Rise_Fraction", np.nan),
        "Raw_Max_1Day_Drop_Fraction": raw_diag.get("Max_1Day_Drop_Fraction", np.nan),
        "Raw_Max_Step_Share_Of_Decline": raw_diag.get("Max_Step_Share_Of_Decline", np.nan),
        "Raw_Max_To_Mean_LogDrop_Ratio": raw_diag.get("Max_To_Mean_LogDrop_Ratio", np.nan),
        "Raw_Regime_Discontinuity_Flag": raw_diag.get("Regime_Discontinuity_Flag", False),
        "Raw_Strict_Declining_Fraction": raw_diag.get("Strict_Declining_Fraction", np.nan),
        "Raw_Max_Consecutive_Flat_Steps": raw_diag.get("Max_Consecutive_Flat_Steps", np.nan),
        "Raw_LogQ_Quadratic_Curvature": raw_diag.get("LogQ_Quadratic_Curvature", np.nan),
        "Raw_Late_To_Early_Slope_Ratio": raw_diag.get("Late_To_Early_Slope_Ratio", np.nan),
        "Raw_Validation_Reason": raw_reason,
    }

    if not raw_passed:
        result = (
            None,
            None,
            {"Status": "Raw_Window_Validation_Failed", **endpoint_info, **raw_fields},
        )
        return result if return_diagnostics else result[:2]

    diagnostics.update({
        "Status": "Detected",
        **endpoint_info,
        **raw_fields,
        "Selected_Start_Index": start_idx,
        "Selected_End_Index": end_idx,
        "Selected_Length": len(selected_q),
    })

    result = (start_idx, end_idx, diagnostics)
    return result if return_diagnostics else result[:2]


def plot_baseflow_window(
    data: pd.DataFrame,
    candidate_start: int,
    candidate_end: int,
    baseflow_start: int,
    baseflow_end: int,
    interval_id: str,
    river_name: str,
    output_directory: Path,
) -> None:
    """Plot candidate interval and selected recession window (linear by default)."""
    context_start = max(0, candidate_start - CONTEXT_DAYS)
    context_end = min(len(data) - 1, candidate_end + CONTEXT_DAYS)

    plot_data = data.iloc[context_start:context_end + 1]
    baseflow = data.iloc[baseflow_start:baseflow_end + 1]

    scales = ("linear", "log") if PLOTTING_CONFIG.include_log_plots else ("linear",)
    for scale in scales:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(plot_data["Date"], plot_data["Streamflow"], color="gray", linewidth=1.2, label="Streamflow")
        ax.plot(baseflow["Date"], baseflow["Streamflow"], color="navy", linewidth=2.4, label="Selected recession window")
        ax.axvline(baseflow["Date"].iloc[0], color="red", linestyle="--", label="Window start")
        ax.axvline(baseflow["Date"].iloc[-1], color="purple", linestyle="--", label="Window end")

        if scale == "log":
            ax.set_yscale("log")
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT}, log scale)")
        else:
            ax.set_ylabel(f"Discharge ({DISCHARGE_UNIT})")

        ax.set_xlabel("Date")
        ax.set_title(f"{river_name} – {interval_id} ({scale.capitalize()})")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()

        safe_id = str(interval_id).replace(os.sep, "_")
        fig.savefig(Path(output_directory) / f"{safe_id}_{scale.capitalize()}.png", dpi=FIGURE_DPI)
        plt.close(fig)




# ============================================================
# STAGE 3B: VOGEL & KROLL (1992) LOW-FLOW BASEFLOW SWEEP
# ============================================================

def detect_vogel_kroll_lowflow_windows(
    data: pd.DataFrame,
    existing_spans: list[tuple[int, int]],
) -> list[dict]:
    """
    Detect slow low-flow baseflow recessions (Q_3d <= Q50) using a 3-day centered
    moving average (Vogel & Kroll, 1992) so summer drought and winter freeze-up
    groundwater drainage is not masked by minor daily gauge ripples.

    Safeguards:
    - Never overlaps existing Stage 3A peak-interval windows (2-day buffer).
    - Requires BOTH 3-day MA declining AND raw discharge non-rising at start
      (never locks onto a raw local spike).
    - Rejects any raw single-day jump > 20% or 3-day MA rebound > 5%.
    - Fits slope, R2, and monotonic block means strictly on RAW discharge.
    """
    if not BASEFLOW_CONFIG.enable_vogel_kroll_lowflow:
        return []

    q = data["Streamflow"].to_numpy(dtype=float)
    dates = data["Date"]
    n = len(q)
    min_days = BASEFLOW_CONFIG.lowflow_min_length_days
    if n < min_days + 4:
        return []

    valid_pos = np.isfinite(q) & (q > 0) & dates.notna().to_numpy()
    if int(valid_pos.sum()) < min_days + 4:
        return []

    q_thresh = float(np.percentile(q[valid_pos], 100.0 * BASEFLOW_CONFIG.lowflow_quantile_threshold))
    ma_w = BASEFLOW_CONFIG.lowflow_ma_window_days
    q3 = (
        pd.Series(np.where(valid_pos, q, np.nan))
        .rolling(window=ma_w, center=True, min_periods=ma_w)
        .mean()
        .to_numpy(dtype=float)
    )

    occupied = np.zeros(n, dtype=bool)
    for s_ex, e_ex in existing_spans:
        occupied[max(0, s_ex - 2):min(n, e_ex + 3)] = True

    max_1d_raw = BASEFLOW_CONFIG.lowflow_max_raw_1d_rise
    max_ma_reb = BASEFLOW_CONFIG.lowflow_max_ma_rebound
    min_r2_raw = BASEFLOW_CONFIG.lowflow_min_raw_r2
    min_net_dec = BASEFLOW_CONFIG.lowflow_min_net_decline
    min_ma_dec = BASEFLOW_CONFIG.lowflow_min_ma_declining_fraction
    min_ma_c2 = BASEFLOW_CONFIG.lowflow_min_ma_quad_curvature

    min_post_lp = BASEFLOW_CONFIG.lowflow_min_days_after_local_peak
    is_raw_peak = np.zeros(n, dtype=bool)
    for k_p in range(1, n - 1):
        if valid_pos[k_p - 1] and valid_pos[k_p] and valid_pos[k_p + 1]:
            if q[k_p] > q[k_p - 1] and q[k_p] >= q[k_p + 1]:
                is_raw_peak[k_p] = True

    found: list[dict] = []
    counter = 0
    i = max(2, min_post_lp)

    while i < n - min_days:
        recent_peak = bool(np.any(is_raw_peak[max(0, i - min_post_lp + 1):i + 1])) if min_post_lp > 0 else False
        if (
            not occupied[i]
            and not recent_peak
            and valid_pos[i]
            and valid_pos[i - 1]
            and valid_pos[i + 1]
            and np.isfinite(q3[i])
            and np.isfinite(q3[i - 1])
            and np.isfinite(q3[i + 1])
            and (dates.iloc[i] - dates.iloc[i - 1]).days == 1
            and (dates.iloc[i + 1] - dates.iloc[i]).days == 1
            and q3[i] <= q_thresh
            and q[i] <= q[i - 1]
            and q3[i] <= q3[i - 1]
            and q3[i + 1] < q3[i]
        ):
            start = i
            j = i + 1
            rmin3 = q3[start]
            while j < n - 1 and not occupied[j]:
                if not valid_pos[j] or not np.isfinite(q3[j]):
                    break
                if (dates.iloc[j] - dates.iloc[j - 1]).days != 1:
                    break
                if (q[j] - q[j - 1]) / q[j - 1] > max_1d_raw:
                    break
                if q3[j] < rmin3:
                    rmin3 = q3[j]
                if (q3[j] - rmin3) / rmin3 > max_ma_reb:
                    break
                if j >= start + 2 and q3[j] > q3[j - 1] and q3[j - 1] > q3[j - 2]:
                    j -= 2
                    break
                j += 1

            end = j - 1
            while end > start and q3[end] > q3[end - 1]:
                end -= 1
            trough_val = float(np.min(q[start:end + 1]))
            while end > start + min_days - 1 and q[end - 1] <= trough_val * 1.02 and abs(q[end] - q[end - 1]) / max(q[end - 1], 1e-9) < 0.02:
                end -= 1
            while end > start and q[end] >= q[end - 1] * (1.0 - 1e-4):
                end -= 1

            length = end - start + 1
            if length >= min_days:
                seg_raw = q[start:end + 1]
                seg_3d = q3[start:end + 1]
                lq_raw = np.log(seg_raw)
                slope_raw, r2_raw = linear_slope_and_r2(lq_raw)
                net_dec = float(1.0 - seg_raw[-1] / seg_raw[0])
                half_idx = length // 2
                late_half_dec = float(1.0 - seg_raw[-1] / max(seg_raw[half_idx], 1e-9))
                n_blk = 3 if length >= 15 else 2
                blks = np.array_split(np.arange(length), n_blk)
                b_means = np.array([float(np.mean(lq_raw[b])) for b in blks])
                b_slopes3 = np.array([linear_slope(np.log(seg_3d[b])) for b in blks])
                dec_frac3 = float(np.mean(np.diff(seg_3d) < 0))
                c2_3 = float(np.polyfit(np.arange(length, dtype=float), np.log(seg_3d), 2)[0])

                if (
                    np.isfinite(slope_raw)
                    and slope_raw < 0
                    and np.isfinite(r2_raw)
                    and r2_raw >= min_r2_raw
                    and net_dec >= min_net_dec
                    and late_half_dec >= BASEFLOW_CONFIG.lowflow_min_late_half_decline
                    and np.all(np.diff(b_means) < 0)
                    and np.all(b_slopes3 < 0)
                    and dec_frac3 >= min_ma_dec
                    and c2_3 >= min_ma_c2
                ):
                    counter += 1
                    rmin_raw = np.minimum.accumulate(seg_raw)
                    raw_reb = float(np.max((seg_raw - rmin_raw) / rmin_raw))
                    raw_1d = float(np.max(np.diff(seg_raw) / seg_raw[:-1]))
                    strict_dec_raw = float(np.mean(np.diff(seg_raw) < 0))
                    flat_raw = max_consecutive_flat_steps(seg_raw)
                    c2_raw = float(np.polyfit(np.arange(length, dtype=float), lq_raw, 2)[0])
                    q_start_pct = float(100.0 * np.mean(q[valid_pos] <= seg_raw[0]))

                    tier = (
                        f"Deep_Drought (>={DEEP_DROUGHT_LENGTH}d, Q0<=P{int(DEEP_DROUGHT_MAX_Q0_PCT)})"
                        if (length >= DEEP_DROUGHT_LENGTH and q_start_pct <= DEEP_DROUGHT_MAX_Q0_PCT)
                        else f"LowFlow_Baseflow ({min_days}-{DEEP_DROUGHT_LENGTH - 1}d)"
                    )
                    s_date = dates.iloc[start]
                    e_date = dates.iloc[end]

                    found.append({
                        "Interval_ID": f"LowFlow_{counter:03d}",
                        "Detection_Method": "VogelKroll_LowFlow",
                        "Candidate_Start_Date": s_date,
                        "Candidate_End_Date": e_date,
                        "Candidate_Observation_Count": length,
                        "Candidate_Q0": float(seg_raw[0]),
                        "Candidate_Q0_Percentile": q_start_pct,
                        "Baseflow_Start_Date": s_date,
                        "Baseflow_End_Date": e_date,
                        "Baseflow_Start_Index": int(start),
                        "Baseflow_End_Index": int(end),
                        "Baseflow_Observation_Count": int(length),
                        "Baseflow_Duration_Days": int((e_date - s_date).days),
                        "Q_Start": float(seg_raw[0]),
                        "Q_Start_Percentile": q_start_pct,
                        "Regime_Tier": tier,
                        "Endpoint_Source": "LowFlow_3dMA_Trough",
                        "Endpoint_Confidence": "Confirmed",
                        "Endpoint_Local_Index": int(length - 1),
                        "Block_Slope_CV": float(np.std(b_slopes3, ddof=0) / abs(float(np.mean(b_slopes3)))),
                        "Block_Slopes": str(b_slopes3.tolist()),
                        "Monotonic_Block_Means": True,
                        "Net_Decline_Fraction": net_dec,
                        "Max_Raw_Rebound_Fraction": raw_reb,
                        "Max_1Day_Rise_Fraction": raw_1d,
                        **compute_discontinuity_diagnostics(seg_raw),
                        "Strict_Declining_Fraction": strict_dec_raw,
                        "Max_Consecutive_Flat_Steps": flat_raw,
                        "LogQ_Quadratic_Curvature": c2_raw,
                        "Late_To_Early_Slope_Ratio": np.nan,
                        "Recovery_Threshold_Log": np.nan,
                        "Recovery_Noise_Sigma_Log": np.nan,
                        "Recovery_Noise_Estimator": "VogelKroll_3dMA",
                        "Raw_Overall_LogQ_Slope": float(slope_raw),
                        "Raw_Overall_LogQ_R2": float(r2_raw),
                        "Status": "Detected",
                    })
                    occupied[start:end + 1] = True
                    i = end + 1
                    continue
        i += 1

    return found


def process_baseflow_windows(
    river_name: str,
    data: pd.DataFrame,
    intervals: pd.DataFrame,
    results_directory: Path,
    plot_windows: bool = PLOTTING_CONFIG.plot_baseflow_windows,
    max_event_plots: int | None = PLOTTING_CONFIG.max_event_plots_per_river,
) -> dict:
    """Apply physically strict recession window detection across all candidate intervals."""
    required_data = {"Date", "Streamflow"}
    required_intervals = {"Interval_ID", "Start_Index", "End_Index", "Meets_Minimum_Duration"}

    if not required_data.issubset(data.columns):
        raise ValueError(f"Missing data columns: {required_data - set(data.columns)}")
    if not required_intervals.issubset(intervals.columns):
        raise ValueError(f"Missing interval columns: {required_intervals - set(intervals.columns)}")

    data = data.reset_index(drop=True).copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Streamflow"] = pd.to_numeric(data["Streamflow"], errors="coerce")
    intervals = intervals.reset_index(drop=True).copy()

    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures" / "01_Shared_Figures" / "Individual_Events" / "Baseflow_Windows"

    tables_directory.mkdir(parents=True, exist_ok=True)
    if plot_windows:
        figures_directory.mkdir(parents=True, exist_ok=True)

    q_valid_all_global = data["Streamflow"].to_numpy(dtype=float)
    q_valid_all_global = q_valid_all_global[np.isfinite(q_valid_all_global) & (q_valid_all_global > 0)]

    results = []
    plotted = 0

    for _, interval in intervals.iterrows():
        interval_id = interval["Interval_ID"]

        try:
            raw_start = float(interval["Start_Index"])
            raw_end = float(interval["End_Index"])
            if (
                not np.isfinite(raw_start)
                or not np.isfinite(raw_end)
                or raw_start != int(raw_start)
                or raw_end != int(raw_end)
            ):
                raise ValueError
            candidate_start = int(raw_start)
            candidate_end = int(raw_end)
        except (TypeError, ValueError, OverflowError):
            results.append({"Interval_ID": interval_id, "Status": "Invalid_Candidate_Indices"})
            continue

        if candidate_start < 0 or candidate_end >= len(data) or candidate_end < candidate_start:
            results.append({"Interval_ID": interval_id, "Status": "Invalid_Candidate_Indices"})
            continue

        candidate = data.iloc[candidate_start:candidate_end + 1]
        q = candidate["Streamflow"].to_numpy(dtype=float)
        dates = candidate["Date"]

        cand_q0 = float(q[0]) if (len(q) > 0 and np.isfinite(q[0]) and q[0] > 0) else np.nan
        cand_q0_pct = float(100.0 * np.mean(q_valid_all_global <= cand_q0)) if (np.isfinite(cand_q0) and len(q_valid_all_global)) else np.nan
        base_record = {
            "Interval_ID": interval_id,
            "Detection_Method": "PeakInterval_Physical",
            "Candidate_Start_Date": dates.iloc[0],
            "Candidate_End_Date": dates.iloc[-1],
            "Candidate_Observation_Count": len(candidate),
            "Candidate_Q0": cand_q0,
            "Candidate_Q0_Percentile": cand_q0_pct,
            "Baseflow_Start_Date": pd.NaT,
            "Baseflow_End_Date": pd.NaT,
            "Baseflow_Start_Index": np.nan,
            "Baseflow_End_Index": np.nan,
            "Baseflow_Observation_Count": np.nan,
            "Baseflow_Duration_Days": np.nan,
            "Q_Start": np.nan,
            "Q_Start_Percentile": np.nan,
            "Regime_Tier": None,
            "Endpoint_Source": None,
            "Endpoint_Confidence": None,
            "Endpoint_Local_Index": np.nan,
            "Block_Slope_CV": np.nan,
            "Block_Slopes": None,
            "Monotonic_Block_Means": np.nan,
            "Net_Decline_Fraction": np.nan,
            "Max_Raw_Rebound_Fraction": np.nan,
            "Max_1Day_Rise_Fraction": np.nan,
            "Max_1Day_Drop_Fraction": np.nan,
            "Max_Step_Share_Of_Decline": np.nan,
            "Max_To_Mean_LogDrop_Ratio": np.nan,
            "Regime_Discontinuity_Flag": False,
            "Strict_Declining_Fraction": np.nan,
            "Max_Consecutive_Flat_Steps": np.nan,
            "LogQ_Quadratic_Curvature": np.nan,
            "Late_To_Early_Slope_Ratio": np.nan,
            "Recovery_Threshold_Log": np.nan,
            "Recovery_Noise_Sigma_Log": np.nan,
            "Recovery_Noise_Estimator": None,
            "Raw_Overall_LogQ_Slope": np.nan,
            "Raw_Overall_LogQ_R2": np.nan,
        }

        if not is_true_flag(interval["Meets_Minimum_Duration"]):
            results.append({**base_record, "Status": "Excluded_Short_Candidate"})
            continue

        if dates.isna().any() or not np.all(np.isfinite(q)) or np.any(q <= 0):
            results.append({**base_record, "Status": "Invalid_or_Nonpositive_Discharge"})
            continue

        if len(candidate) > 1:
            day_steps = dates.diff().dropna().dt.total_seconds().to_numpy() / 86400.0
            if not np.allclose(day_steps, 1.0, rtol=0.0, atol=1e-8):
                results.append({**base_record, "Status": "Non_Daily_or_Gapped_Candidate"})
                continue

        start_idx, end_idx, diagnostics = detect_baseflow_window(q, return_diagnostics=True)

        diagnostic_fields = {
            "Endpoint_Source": diagnostics.get("Endpoint_Source"),
            "Endpoint_Confidence": diagnostics.get("Endpoint_Confidence"),
            "Endpoint_Local_Index": diagnostics.get("Endpoint_Local_Index", np.nan),
            "Block_Slope_CV": diagnostics.get("Raw_Block_Slope_CV", diagnostics.get("Block_Slope_CV", np.nan)),
            "Block_Slopes": str(diagnostics.get("Raw_Block_Slopes", diagnostics.get("Block_Slopes"))),
            "Monotonic_Block_Means": diagnostics.get("Raw_Monotonic_Block_Means", diagnostics.get("Monotonic_Block_Means", np.nan)),
            "Net_Decline_Fraction": diagnostics.get("Raw_Net_Decline_Fraction", diagnostics.get("Net_Decline_Fraction", np.nan)),
            "Max_Raw_Rebound_Fraction": diagnostics.get("Raw_Max_Rebound_Fraction", diagnostics.get("Max_Raw_Rebound_Fraction", np.nan)),
            "Max_1Day_Rise_Fraction": diagnostics.get("Raw_Max_1Day_Rise_Fraction", diagnostics.get("Max_1Day_Rise_Fraction", np.nan)),
            "Max_1Day_Drop_Fraction": diagnostics.get("Raw_Max_1Day_Drop_Fraction", diagnostics.get("Max_1Day_Drop_Fraction", np.nan)),
            "Max_Step_Share_Of_Decline": diagnostics.get("Raw_Max_Step_Share_Of_Decline", diagnostics.get("Max_Step_Share_Of_Decline", np.nan)),
            "Max_To_Mean_LogDrop_Ratio": diagnostics.get("Raw_Max_To_Mean_LogDrop_Ratio", diagnostics.get("Max_To_Mean_LogDrop_Ratio", np.nan)),
            "Regime_Discontinuity_Flag": diagnostics.get("Raw_Regime_Discontinuity_Flag", diagnostics.get("Regime_Discontinuity_Flag", False)),
            "Strict_Declining_Fraction": diagnostics.get("Raw_Strict_Declining_Fraction", diagnostics.get("Strict_Declining_Fraction", np.nan)),
            "Max_Consecutive_Flat_Steps": diagnostics.get("Raw_Max_Consecutive_Flat_Steps", diagnostics.get("Max_Consecutive_Flat_Steps", np.nan)),
            "LogQ_Quadratic_Curvature": diagnostics.get("Raw_LogQ_Quadratic_Curvature", diagnostics.get("LogQ_Quadratic_Curvature", np.nan)),
            "Late_To_Early_Slope_Ratio": diagnostics.get("Raw_Late_To_Early_Slope_Ratio", diagnostics.get("Late_To_Early_Slope_Ratio", np.nan)),
            "Recovery_Threshold_Log": diagnostics.get("Recovery_Threshold_Log", np.nan),
            "Recovery_Noise_Sigma_Log": diagnostics.get("Recovery_Noise_Sigma_Log", np.nan),
            "Recovery_Noise_Estimator": diagnostics.get("Recovery_Noise_Estimator"),
            "Raw_Overall_LogQ_Slope": diagnostics.get("Raw_Overall_LogQ_Slope", np.nan),
            "Raw_Overall_LogQ_R2": diagnostics.get("Raw_Overall_LogQ_R2", np.nan),
        }

        if start_idx is None or end_idx is None:
            results.append({
                **base_record,
                **diagnostic_fields,
                "Status": diagnostics.get("Status", "No_Baseflow_Window_Detected"),
            })
            continue

        global_start = candidate_start + start_idx
        global_end = candidate_start + end_idx
        baseflow = data.iloc[global_start:global_end + 1]
        baseflow_start_date = baseflow["Date"].iloc[0]
        baseflow_end_date = baseflow["Date"].iloc[-1]
        obs_cnt = len(baseflow)
        q_start_val = float(baseflow["Streamflow"].iloc[0])
        q_start_pct = float(100.0 * np.mean(q_valid_all_global <= q_start_val)) if len(q_valid_all_global) else np.nan
        if obs_cnt >= DEEP_DROUGHT_LENGTH and np.isfinite(q_start_pct) and q_start_pct <= DEEP_DROUGHT_MAX_Q0_PCT:
            tier = f"Deep_Drought (>={DEEP_DROUGHT_LENGTH}d, Q0<=P{int(DEEP_DROUGHT_MAX_Q0_PCT)})"
        elif obs_cnt >= DEEP_DROUGHT_LENGTH:
            tier = f"Prolonged_HighFlow (>={DEEP_DROUGHT_LENGTH}d)"
        else:
            tier = f"Standard ({MINIMUM_BASEFLOW_LENGTH}-{DEEP_DROUGHT_LENGTH - 1}d)"

        results.append({
            **base_record,
            **diagnostic_fields,
            "Status": "Detected",
            "Regime_Tier": tier,
            "Baseflow_Start_Date": baseflow_start_date,
            "Baseflow_End_Date": baseflow_end_date,
            "Baseflow_Start_Index": global_start,
            "Baseflow_End_Index": global_end,
            "Baseflow_Observation_Count": obs_cnt,
            "Baseflow_Duration_Days": int((baseflow_end_date - baseflow_start_date).days),
            "Q_Start": q_start_val,
            "Q_Start_Percentile": q_start_pct,
        })

        if plot_windows and (max_event_plots is None or plotted < max_event_plots):
            plot_baseflow_window(
                data=data,
                candidate_start=candidate_start,
                candidate_end=candidate_end,
                baseflow_start=global_start,
                baseflow_end=global_end,
                interval_id=interval_id,
                river_name=river_name,
                output_directory=figures_directory,
            )
            plotted += 1

    # Stage 3B: Supplement with Vogel & Kroll (1992) low-flow baseflow sweep (Q <= Q50)
    existing_spans = [
        (int(r["Baseflow_Start_Index"]), int(r["Baseflow_End_Index"]))
        for r in results
        if r.get("Status") == "Detected"
        and pd.notna(r.get("Baseflow_Start_Index"))
        and pd.notna(r.get("Baseflow_End_Index"))
    ]
    lowflow_records = detect_vogel_kroll_lowflow_windows(data=data, existing_spans=existing_spans)
    results.extend(lowflow_records)

    results_df = pd.DataFrame(results)
    output_file = tables_directory / "baseflow_windows.csv"
    results_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    if results_df.empty:
        detected_count = deep_count = prolonged_count = std_count = confirmed_count = 0
        years_covered = 0
        status_counts: dict = {}
    else:
        detected = results_df["Status"].eq("Detected")
        detected_count = int(detected.sum())
        tier_str = results_df["Regime_Tier"].fillna("").astype(str)
        deep_count = int((detected & tier_str.str.startswith("Deep_Drought")).sum())
        prolonged_count = int((detected & tier_str.str.startswith("Prolonged_HighFlow")).sum())
        std_count = detected_count - deep_count - prolonged_count
        confirmed_count = int((detected & results_df["Endpoint_Confidence"].eq("Confirmed")).sum())
        det_dates = pd.to_datetime(results_df.loc[detected, "Baseflow_Start_Date"], errors="coerce")
        years_covered = int(det_dates.dt.year.nunique())
        status_counts = results_df["Status"].value_counts().to_dict()

    lowflow_count = len(lowflow_records)
    total_years = int(data["Date"].dropna().dt.year.nunique())
    print(
        f"✔ Recession windows detected: {detected_count} "
        f"(PeakInterval={detected_count - lowflow_count}, VogelKroll_LowFlow={lowflow_count}, Deep_Drought={deep_count}, Prolonged_HighFlow={prolonged_count}) "
        f"covering {years_covered}/{total_years} years"
    )

    return {
        "river_name": river_name,
        "candidate_count": len(intervals),
        "detected_count": detected_count,
        "deep_drought_count": deep_count,
        "prolonged_highflow_count": prolonged_count,
        "lowflow_vk_count": lowflow_count,
        "standard_count": std_count,
        "years_covered": years_covered,
        "total_years": total_years,
        "confirmed_endpoint_count": confirmed_count,
        "status_counts": status_counts,
        "table_path": str(output_file),
        "figure_directory": str(figures_directory),
    }
