"""
Robust multi-format streamflow data loader.

Responsibilities:
- Discover Excel (.xlsx, .xls) and CSV (.csv) files in the input directory.
- Read the first worksheet (for Excel) and extract the primary Date and Streamflow
  columns while ignoring extra scratch columns or leading title/header/unit rows.
- Drop completely empty trailing rows while preserving internal gaps for validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .config import INPUT_CONFIG, INPUT_DIR


DATE_COL_ALIASES = {"date", "data", "datetime", "time", "timestamp", "day"}
FLOW_COL_ALIASES = {
    "streamflow", "stream flow", "discharge", "flow", "q", "runoff", "cms", "cfs"
}


def discover_input_files(
    input_directory: Path = INPUT_DIR,
) -> list[Path]:
    """Find supported river data files in the input directory."""
    input_directory = Path(input_directory).expanduser().resolve()

    if not input_directory.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_directory}")
    if not input_directory.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_directory}")

    allowed = {ext.lower() for ext in INPUT_CONFIG.file_extensions}
    files = [
        file_path
        for file_path in input_directory.iterdir()
        if (
            file_path.is_file()
            and file_path.suffix.lower() in allowed
            and not file_path.name.startswith("~$")
        )
    ]
    return sorted(files, key=lambda path: path.name.lower())


def _is_valid_date_scalar(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return True
    if hasattr(value, "year") and hasattr(value, "month") and hasattr(value, "day"):
        return True
    if isinstance(value, (int, float, np.integer, np.floating)):
        return False
    parsed = pd.to_datetime(str(value).strip(), errors="coerce")
    return pd.notna(parsed)


def _is_valid_number_scalar(value) -> bool:
    if pd.isna(value):
        return False
    try:
        num = float(value)
        return np.isfinite(num)
    except (TypeError, ValueError):
        return False


def _detect_first_data_row(raw_two_col: pd.DataFrame, max_scan: int) -> int:
    """Find the first row containing both a valid date and a numeric discharge."""
    limit = min(len(raw_two_col), max_scan)
    for idx in range(limit):
        d_val = raw_two_col.iat[idx, 0]
        q_val = raw_two_col.iat[idx, 1]
        if _is_valid_date_scalar(d_val) and _is_valid_number_scalar(q_val):
            return idx
    # Fallback: skip row 0 if row 0 looks like a text header
    if len(raw_two_col) > 1 and not _is_valid_date_scalar(raw_two_col.iat[0, 0]):
        return 1
    return 0


def _select_date_and_flow_columns(raw_preview: pd.DataFrame) -> tuple[int, int]:
    """
    Determine Date and Streamflow column positions.
    Defaults to configured indices (0, 1) when valid or when row 0 matches aliases;
    falls back to alias matching across columns if needed.
    """
    d_idx = INPUT_CONFIG.date_column_index
    q_idx = INPUT_CONFIG.discharge_column_index

    if raw_preview.shape[1] < 2:
        raise ValueError("Input file contains fewer than two columns.")

    # Check if default columns (0, 1) already contain valid data within scan window
    pair = raw_preview.iloc[:, [d_idx, q_idx]]
    for idx in range(min(len(pair), INPUT_CONFIG.max_header_scan_rows)):
        if _is_valid_date_scalar(pair.iat[idx, 0]) and _is_valid_number_scalar(pair.iat[idx, 1]):
            return d_idx, q_idx

    # Otherwise inspect row 0 headers for standard aliases
    row0 = [str(v).strip().lower() for v in raw_preview.iloc[0].tolist()]
    found_d = next((i for i, name in enumerate(row0) if name in DATE_COL_ALIASES), None)
    found_q = next((i for i, name in enumerate(row0) if name in FLOW_COL_ALIASES), None)
    if found_d is not None and found_q is not None and found_d != found_q:
        return found_d, found_q

    return d_idx, q_idx


def load_river_workbook(file_path: Path) -> pd.DataFrame:
    """
    Load the daily streamflow record of one river from Excel or CSV.

    Returns a standardized DataFrame with columns ['Date', 'Streamflow'].
    """
    file_path = Path(file_path).expanduser().resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"River file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Input path is not a file: {file_path}")

    ext = file_path.suffix.lower()
    allowed = {e.lower() for e in INPUT_CONFIG.file_extensions}
    if ext not in allowed:
        raise ValueError(f"Unsupported file extension: {ext}. Expected one of {sorted(allowed)}.")

    try:
        if ext == ".csv":
            preview = pd.read_csv(file_path, header=None, nrows=INPUT_CONFIG.max_header_scan_rows)
            d_col, q_col = _select_date_and_flow_columns(preview)
            raw_data = pd.read_csv(file_path, header=None, usecols=[d_col, q_col])
            raw_data = raw_data[[d_col, q_col]]
        else:
            engine = "openpyxl" if ext == ".xlsx" else None
            preview = pd.read_excel(
                file_path,
                sheet_name=INPUT_CONFIG.sheet_name,
                header=None,
                nrows=INPUT_CONFIG.max_header_scan_rows,
                engine=engine,
            )
            d_col, q_col = _select_date_and_flow_columns(preview)
            raw_data = pd.read_excel(
                file_path,
                sheet_name=INPUT_CONFIG.sheet_name,
                header=None,
                usecols=[d_col, q_col],
                engine=engine,
            )
            if list(raw_data.columns) != [d_col, q_col]:
                raw_data = raw_data[[d_col, q_col]]
    except Exception as exc:
        raise RuntimeError(f"Failed to read '{file_path.name}': {exc}") from exc

    if raw_data.shape[1] != 2:
        raise ValueError(f"File '{file_path.name}' does not contain two data columns.")

    first_row = _detect_first_data_row(raw_data, INPUT_CONFIG.max_header_scan_rows)
    data = raw_data.iloc[first_row:].copy().reset_index(drop=True)
    data.columns = ["Date", "Streamflow"]

    # Drop rows that are completely blank in both columns (e.g. trailing Excel rows)
    both_empty = data["Date"].isna() & data["Streamflow"].isna()
    if both_empty.any():
        data = data.loc[~both_empty].reset_index(drop=True)

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Streamflow"] = pd.to_numeric(data["Streamflow"], errors="coerce")

    data.attrs["river_name"] = file_path.stem
    data.attrs["source_file"] = str(file_path)
    data.attrs["skipped_header_rows"] = int(first_row)

    return data


def iter_river_files(
    input_directory: Path = INPUT_DIR,
) -> Iterator[tuple[str, Path]]:
    """Yield (river_name, file_path) so callers can handle per-file load errors safely."""
    input_files = discover_input_files(input_directory)
    if not input_files:
        raise FileNotFoundError(f"No supported input files found in: {input_directory}")
    for file_path in input_files:
        yield file_path.stem, file_path


def iter_river_workbooks(
    input_directory: Path = INPUT_DIR,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Load river workbooks one at a time."""
    for river_name, file_path in iter_river_files(input_directory):
        data = load_river_workbook(file_path)
        yield river_name, data


def load_all_rivers(input_directory: Path = INPUT_DIR) -> dict[str, pd.DataFrame]:
    """Load all river workbooks into a dictionary."""
    return {
        river_name: data
        for river_name, data in iter_river_workbooks(input_directory)
    }
