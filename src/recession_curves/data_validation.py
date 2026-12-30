"""
Data validation and non-destructive preparation for daily river streamflow records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def validate_river_data(data: pd.DataFrame) -> dict:
    """
    Inspect the quality and consistency of a river's daily Date and Streamflow record.
    Does not modify the input DataFrame.
    """
    required_columns = ["Date", "Streamflow"]
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [c for c in required_columns if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("The dataset is empty.")

    dates = pd.to_datetime(data["Date"], errors="coerce")
    flow = pd.to_numeric(data["Streamflow"], errors="coerce")

    missing_dates = int(dates.isna().sum())
    missing_flow = int(flow.isna().sum())
    flow_arr = flow.dropna().to_numpy(dtype=float)
    infinite_flow = int(np.isinf(flow_arr).sum())
    finite_flow = flow[np.isfinite(flow)]

    negative_flow = int((finite_flow < 0).sum())
    zero_flow = int((finite_flow == 0).sum())

    valid_dates = dates.dropna()
    chronological = bool(valid_dates.is_monotonic_increasing)
    normalized_valid = valid_dates.dt.normalize()
    duplicate_dates = int(normalized_valid.duplicated(keep=False).sum())

    unique_dates = pd.DatetimeIndex(normalized_valid.unique()).sort_values()
    if len(unique_dates) >= 2:
        expected_dates = pd.date_range(
            start=unique_dates.min(),
            end=unique_dates.max(),
            freq="D",
        )
        missing_calendar_dates = expected_dates.difference(unique_dates)
        missing_calendar_days = int(len(missing_calendar_dates))
        start_date = unique_dates.min().strftime("%Y-%m-%d")
        end_date = unique_dates.max().strftime("%Y-%m-%d")
        span_days = int((unique_dates.max() - unique_dates.min()).days + 1)
    else:
        missing_calendar_dates = pd.DatetimeIndex([])
        missing_calendar_days = 0
        start_date = unique_dates[0].strftime("%Y-%m-%d") if len(unique_dates) == 1 else None
        end_date = start_date
        span_days = len(unique_dates)

    positive_flow = finite_flow[finite_flow > 0]

    return {
        "total_observations": int(len(data)),
        "start_date": start_date,
        "end_date": end_date,
        "calendar_span_days": span_days,
        "valid_dates": int(dates.notna().sum()),
        "valid_streamflow_values": int(len(finite_flow)),
        "missing_dates": missing_dates,
        "missing_streamflow_values": missing_flow,
        "infinite_streamflow_values": infinite_flow,
        "negative_streamflow_values": negative_flow,
        "zero_streamflow_values": zero_flow,
        "duplicate_dates": duplicate_dates,
        "chronological_order": chronological,
        "missing_calendar_days": missing_calendar_days,
        "completeness_percent": (
            float(100.0 * len(unique_dates) / span_days) if span_days > 0 else 0.0
        ),
        "mean_streamflow": float(positive_flow.mean()) if len(positive_flow) else np.nan,
        "median_streamflow": float(positive_flow.median()) if len(positive_flow) else np.nan,
        "min_positive_streamflow": float(positive_flow.min()) if len(positive_flow) else np.nan,
        "max_streamflow": float(positive_flow.max()) if len(positive_flow) else np.nan,
        "missing_calendar_dates": list(missing_calendar_dates.strftime("%Y-%m-%d")),
    }


def prepare_validated_data(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validate and safely standardize a river DataFrame for downstream stages:
    - Normalizes dates to midnight.
    - Drops rows with unparseable/missing dates.
    - Sorts chronologically if needed.
    - Collapses duplicate calendar dates by mean discharge (logged in report).
    - Replaces infinite discharge with NaN (does NOT interpolate missing days).
    """
    report = validate_river_data(data)

    working = data[["Date", "Streamflow"]].copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")
    working.loc[~np.isfinite(working["Streamflow"]), "Streamflow"] = np.nan

    # Distinguish physically dry zero-flow days (Q == 0, retained) from invalid negative flows (Q < 0 -> NaN)
    neg_mask = working["Streamflow"].notna() & (working["Streamflow"] < 0)
    negative_flows_masked = int(neg_mask.sum())
    if negative_flows_masked > 0:
        working.loc[neg_mask, "Streamflow"] = np.nan

    rows_dropped_missing_date = int(working["Date"].isna().sum())
    working = working.dropna(subset=["Date"]).copy()
    working["Date"] = working["Date"].dt.normalize()

    was_sorted = False
    if not working["Date"].is_monotonic_increasing:
        working = working.sort_values("Date", kind="mergesort")
        was_sorted = True

    duplicates_collapsed = int(working["Date"].duplicated(keep="first").sum())
    duplicate_max_rel_diff = 0.0
    if duplicates_collapsed > 0:
        dup_groups = working[working["Date"].duplicated(keep=False)].groupby("Date")["Streamflow"]
        rel_diffs = []
        for _, g_vals in dup_groups:
            gv = g_vals.dropna().to_numpy(dtype=float)
            if len(gv) >= 2:
                denom = max(float(np.mean(np.abs(gv))), 1e-9)
                rel_diffs.append(float((np.max(gv) - np.min(gv)) / denom))
        if rel_diffs:
            duplicate_max_rel_diff = float(max(rel_diffs))
        working = (
            working.groupby("Date", as_index=False, sort=True)["Streamflow"]
            .mean()
        )

    working = working.reset_index(drop=True)
    working.attrs.update(getattr(data, "attrs", {}))

    report["rows_dropped_missing_date"] = rows_dropped_missing_date
    report["negative_flows_masked_to_nan"] = negative_flows_masked
    report["was_sorted"] = was_sorted
    report["duplicates_collapsed"] = duplicates_collapsed
    report["duplicate_max_rel_diff"] = duplicate_max_rel_diff
    report["cleaned_observations"] = int(len(working))

    return working, report


def save_validation_report(
    river_name: str,
    report: dict,
    tables_directory: Path,
) -> Path:
    """Save a flat summary CSV of the data validation report."""
    tables_directory = Path(tables_directory)
    tables_directory.mkdir(parents=True, exist_ok=True)

    flat = {
        "River": river_name,
        **{k: v for k, v in report.items() if k != "missing_calendar_dates"},
        "Missing_Dates_Sample": "; ".join(report.get("missing_calendar_dates", [])[:20]),
    }
    output_path = tables_directory / "data_validation_report.csv"
    pd.DataFrame([flat]).to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def print_validation_report(river_name: str, report: dict) -> None:
    """Print a concise data-validation summary."""
    print(
        f"✔ Validation [{river_name}]: {report['cleaned_observations']} daily rows "
        f"({report['start_date']} to {report['end_date']}, "
        f"completeness={report['completeness_percent']:.1f}%, "
        f"gaps={report['missing_calendar_days']}, "
        f"missing_Q={report['missing_streamflow_values']}, "
        f"zero/neg_Q={report['zero_streamflow_values'] + report['negative_streamflow_values']})"
    )
