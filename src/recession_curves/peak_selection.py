"""
Candidate hydrograph peak identification.

Fixes over v1:
- Centralized parameters from config.PEAK_CONFIG.
- Snaps detected smoothed local maxima to the exact raw discharge maximum within
  +/- (smoothing_window // 2) days so recessions never start before the true peak.
- Deduplicates snapped indices safely.
- Falls back cleanly if second-difference MAD is zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PEAK_CONFIG


SMOOTHING_WINDOW = PEAK_CONFIG.smoothing_window
NOISE_MULTIPLIER = PEAK_CONFIG.noise_multiplier
MINIMUM_LOG_PROMINENCE = PEAK_CONFIG.minimum_log_prominence
MINIMUM_SEGMENT_LENGTH = PEAK_CONFIG.minimum_segment_length
SNAP_PEAK_TO_RAW_MAXIMUM = PEAK_CONFIG.snap_peak_to_raw_maximum


def robust_sigma(values: np.ndarray) -> float:
    """Estimate scale using the normal-consistent MAD estimator."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return float("nan")
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return float(1.4826 * mad)


def estimate_log_noise(log_discharge: np.ndarray) -> float:
    """
    Estimate high-frequency variability in log discharge via second differences:
        sigma = robust_sigma(diff(logQ, n=2)) / sqrt(6)
    """
    log_discharge = np.asarray(log_discharge, dtype=float)
    log_discharge = log_discharge[np.isfinite(log_discharge)]
    if len(log_discharge) < MINIMUM_SEGMENT_LENGTH:
        return float("nan")
    second_difference = np.diff(log_discharge, n=2)
    sigma_second_difference = robust_sigma(second_difference)
    if not np.isfinite(sigma_second_difference):
        return float("nan")
    if sigma_second_difference <= np.finfo(float).eps:
        std_second = float(np.std(second_difference, ddof=1)) if len(second_difference) > 1 else 0.0
        return float(std_second / np.sqrt(6.0))
    return float(sigma_second_difference / np.sqrt(6.0))


def find_local_maxima(
    smoothed: np.ndarray,
    original: np.ndarray,
    snap_radius: int = 1,
) -> list[tuple[int, int, int, int]]:
    """
    Identify local maxima in a smoothed series (handling flat-topped plateaus)
    and optionally snap reported_index to the true raw maximum within +/- snap_radius.
    """
    smoothed = np.asarray(smoothed, dtype=float)
    original = np.asarray(original, dtype=float)

    if len(smoothed) != len(original):
        raise ValueError("Smoothed and original arrays must have equal length.")

    peaks = []
    n = len(smoothed)
    if n < 3:
        return peaks

    i = 1
    while i < n - 1:
        if smoothed[i] <= smoothed[i - 1]:
            i += 1
            continue

        plateau_start = i
        plateau_end = i
        while (
            plateau_end + 1 < n - 1
            and np.isclose(
                smoothed[plateau_end + 1],
                smoothed[plateau_start],
                rtol=1e-10,
                atol=1e-12,
            )
        ):
            plateau_end += 1

        plateau_values = smoothed[plateau_start:plateau_end + 1]
        plateau_maximum = float(np.max(plateau_values))

        is_peak = (
            plateau_maximum > smoothed[plateau_start - 1]
            and plateau_maximum > smoothed[plateau_end + 1]
        )

        if is_peak:
            plateau_indices = np.arange(plateau_start, plateau_end + 1)
            prominence_index = int(plateau_indices[np.argmax(smoothed[plateau_indices])])

            if SNAP_PEAK_TO_RAW_MAXIMUM and snap_radius > 0:
                search_start = max(0, plateau_start - snap_radius)
                search_end = min(n - 1, plateau_end + snap_radius)
                search_indices = np.arange(search_start, search_end + 1)
                reported_index = int(search_indices[np.argmax(original[search_indices])])
            else:
                reported_index = int(plateau_indices[np.argmax(original[plateau_indices])])

            peaks.append((reported_index, prominence_index, plateau_start, plateau_end))

        i = plateau_end + 1

    return peaks


def calculate_log_prominence(
    log_discharge: np.ndarray,
    peak_index: int,
) -> tuple[float, float]:
    """Calculate topographic prominence in log-discharge space."""
    log_discharge = np.asarray(log_discharge, dtype=float)
    if not 0 <= peak_index < len(log_discharge):
        raise IndexError("Peak index is outside the discharge segment.")

    peak_value = float(log_discharge[peak_index])

    left_minimum = peak_value
    for j in range(peak_index - 1, -1, -1):
        if log_discharge[j] > peak_value:
            break
        left_minimum = min(left_minimum, float(log_discharge[j]))

    right_minimum = peak_value
    for j in range(peak_index + 1, len(log_discharge)):
        if log_discharge[j] > peak_value:
            break
        right_minimum = min(right_minimum, float(log_discharge[j]))

    contour = max(left_minimum, right_minimum)
    log_prominence = max(0.0, peak_value - contour)
    prominence_fraction = float(1.0 - np.exp(-log_prominence))
    return float(log_prominence), prominence_fraction


def identify_continuous_segments(working: pd.DataFrame) -> list[np.ndarray]:
    """Split observations at invalid records or calendar-day gaps."""
    dates = working["Date"].to_numpy()
    flows = working["Streamflow"].to_numpy(dtype=float)

    valid = (
        pd.notna(working["Date"]).to_numpy()
        & np.isfinite(flows)
        & (flows > 0)
    )

    segments = []
    current_segment: list[int] = []

    for i in range(len(working)):
        if not valid[i]:
            if current_segment:
                segments.append(np.asarray(current_segment, dtype=int))
                current_segment = []
            continue

        if current_segment:
            previous_index = current_segment[-1]
            current_date = pd.Timestamp(dates[i]).date()
            previous_date = pd.Timestamp(dates[previous_index]).date()
            if (current_date - previous_date).days != 1:
                segments.append(np.asarray(current_segment, dtype=int))
                current_segment = []

        current_segment.append(i)

    if current_segment:
        segments.append(np.asarray(current_segment, dtype=int))

    return segments


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare input DataFrame without altering row indices."""
    required = {"Date", "Streamflow"}
    if not required.issubset(data.columns):
        raise ValueError("Input DataFrame must contain Date and Streamflow.")

    working = data[["Date", "Streamflow"]].copy().reset_index(drop=True)
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")

    valid_dates = working["Date"].dropna()
    if valid_dates.empty:
        raise ValueError("No valid dates were found in the input data.")
    if not valid_dates.is_monotonic_increasing:
        raise ValueError(
            "Dates must be in chronological order. Run prepare_validated_data() first."
        )
    if valid_dates.dt.normalize().duplicated().any():
        raise ValueError(
            "Duplicate calendar dates detected. Run prepare_validated_data() first."
        )

    working["Date"] = working["Date"].dt.normalize()
    return working


def identify_segment_peaks(
    working: pd.DataFrame,
    segment_indices: np.ndarray,
    segment_id: int,
) -> list[dict]:
    """Detect significant candidate peaks within one continuous daily segment."""
    if len(segment_indices) < MINIMUM_SEGMENT_LENGTH:
        return []

    q = working.loc[segment_indices, "Streamflow"].to_numpy(dtype=float)
    log_q = np.log(q)

    smoothed_q = (
        pd.Series(q)
        .rolling(window=SMOOTHING_WINDOW, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    smoothed_log_q = np.log(smoothed_q)

    noise_sigma = estimate_log_noise(log_q)
    if not np.isfinite(noise_sigma):
        return []

    prominence_threshold = max(NOISE_MULTIPLIER * noise_sigma, MINIMUM_LOG_PROMINENCE)
    noise_status = "Zero_Robust_Scale" if noise_sigma == 0 else "Estimated"

    local_maxima = find_local_maxima(
        smoothed=smoothed_q,
        original=q,
        snap_radius=SMOOTHING_WINDOW // 2,
    )

    by_global_index: dict[int, dict] = {}

    for reported_index, prominence_index, plateau_start, plateau_end in local_maxima:
        log_prominence, prominence_fraction = calculate_log_prominence(
            log_discharge=smoothed_log_q,
            peak_index=prominence_index,
        )
        if log_prominence < prominence_threshold:
            continue

        global_index = int(segment_indices[reported_index])
        row = working.iloc[global_index]

        candidate = {
            "Peak_Type": "Hydrograph",
            "Date": row["Date"],
            "Streamflow": float(row["Streamflow"]),
            "Index": global_index,
            "Year": int(row["Date"].year),
            "Quarter": int(row["Date"].quarter),
            "Segment_ID": int(segment_id),
            "Peak_Prominence_Log": log_prominence,
            "Peak_Prominence_Fraction": prominence_fraction,
            "Noise_Sigma_Log": noise_sigma,
            "Noise_Threshold_Log": prominence_threshold,
            "Noise_Estimation_Status": noise_status,
            "Prominence_Index": int(segment_indices[prominence_index]),
            "Plateau_Start_Index": int(segment_indices[plateau_start]),
            "Plateau_End_Index": int(segment_indices[plateau_end]),
        }

        existing = by_global_index.get(global_index)
        if existing is None or log_prominence > existing["Peak_Prominence_Log"]:
            by_global_index[global_index] = candidate

    return [by_global_index[k] for k in sorted(by_global_index)]


def identify_dynamic_peaks(data: pd.DataFrame) -> pd.DataFrame:
    """Identify candidate hydrograph peaks across all continuous daily segments."""
    working = prepare_data(data)
    segments = identify_continuous_segments(working)

    all_peaks = []
    for segment_number, segment_indices in enumerate(segments, start=1):
        all_peaks.extend(
            identify_segment_peaks(
                working=working,
                segment_indices=segment_indices,
                segment_id=segment_number,
            )
        )

    output_columns = [
        "Peak_ID",
        "Peak_Type",
        "Date",
        "Streamflow",
        "Index",
        "Year",
        "Quarter",
        "Segment_ID",
        "Peak_Prominence_Log",
        "Peak_Prominence_Fraction",
        "Noise_Sigma_Log",
        "Noise_Threshold_Log",
        "Noise_Estimation_Status",
        "Prominence_Index",
        "Plateau_Start_Index",
        "Plateau_End_Index",
    ]

    if not all_peaks:
        return pd.DataFrame(columns=output_columns)

    peaks = pd.DataFrame(all_peaks).sort_values("Index").reset_index(drop=True)
    peaks.insert(0, "Peak_ID", [f"P{i}" for i in range(1, len(peaks) + 1)])
    return peaks[output_columns]
