"""
Stage 4: Per-window exponential recession parameter (alpha) estimation,
goodness-of-fit diagnostics, Newey-West HAC uncertainty, and Yearly Alpha Summary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

from .config import ANALYSIS_CONFIG, BASEFLOW_CONFIG, PLOTTING_CONFIG, SEPARATION_CONFIG


MINIMUM_BASEFLOW_LENGTH = BASEFLOW_CONFIG.minimum_baseflow_length_days
DEEP_DROUGHT_LENGTH = BASEFLOW_CONFIG.deep_drought_length_days
DEEP_DROUGHT_MAX_Q0_PCT = BASEFLOW_CONFIG.deep_drought_max_start_percentile
DISCHARGE_EPSILON = BASEFLOW_CONFIG.discharge_epsilon
FIT_QUALITY_R2_THRESHOLD = ANALYSIS_CONFIG.fit_quality_r2_threshold
FIT_QUALITY_MODERATE_R2_THRESHOLD = ANALYSIS_CONFIG.fit_quality_moderate_r2_threshold
ETS_MIN_RELATIVE_DROP = ANALYSIS_CONFIG.ets_min_relative_drop
FIGURE_DPI = PLOTTING_CONFIG.figure_dpi


def extract_ets_recession_pairs(
    Q,
    min_relative_drop: float = ETS_MIN_RELATIVE_DROP,
    epsilon: float = DISCHARGE_EPSILON,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (Q_mid, -dQ/dt) pairs using Exponential Time Stepping (Roques et al., 2017)."""
    q = np.asarray(Q, dtype=float).reshape(-1)
    q = q[np.isfinite(q) & (q > 0)]
    n = len(q)
    if n < 2:
        return np.array([], dtype=float), np.array([], dtype=float)

    q_mids = []
    neg_dq_dts = []
    i = 0
    while i < n - 1:
        dt = 1
        while i + dt < n:
            drop = q[i] - q[i + dt]
            if drop > 0 and (drop / max(q[i], epsilon) >= min_relative_drop or (i + dt == n - 1)):
                q_mid = 0.5 * (q[i] + q[i + dt])
                neg_dq_dt = drop / float(dt)
                if q_mid > epsilon and neg_dq_dt > 0:
                    q_mids.append(q_mid)
                    neg_dq_dts.append(neg_dq_dt)
                break
            dt += 1
        i += dt

    return np.asarray(q_mids, dtype=float), np.asarray(neg_dq_dts, dtype=float)


def check_linear_reservoir(
    Q,
    epsilon: float = DISCHARGE_EPSILON,
    min_pairs: int = 5,
) -> tuple[float, float]:
    """Estimate Brutsaert-Nieber log(-dQ/dt) vs log(Q) slope b and R2 using ETS pairs."""
    q_mid, neg_dq = extract_ets_recession_pairs(Q, epsilon=epsilon)
    if len(q_mid) < min_pairs:
        return np.nan, np.nan

    log_q = np.log(q_mid)
    log_dq = np.log(neg_dq)
    if np.std(log_q) <= np.finfo(float).eps:
        return np.nan, np.nan

    slope, intercept = np.polyfit(log_q, log_dq, 1)
    fit = intercept + slope * log_q
    ss_res = float(np.sum((log_dq - fit) ** 2))
    ss_tot = float(np.sum((log_dq - np.mean(log_dq)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > np.finfo(float).eps else np.nan
    return float(slope), r2


def compute_error_metrics(q_obs: np.ndarray, q_sim: np.ndarray) -> dict:
    """Compute hydrological goodness-of-fit and error metrics in discharge space."""
    q_obs = np.asarray(q_obs, dtype=float)
    q_sim = np.asarray(q_sim, dtype=float)
    err = q_sim - q_obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mean_obs = float(np.mean(q_obs))
    nrmse_pct = float(100.0 * rmse / mean_obs) if mean_obs > 0 else np.nan
    pbias_pct = float(100.0 * np.sum(err) / np.sum(q_obs)) if np.sum(q_obs) > 0 else np.nan

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((q_obs - mean_obs) ** 2))
    nse = float(1.0 - ss_res / ss_tot) if ss_tot > np.finfo(float).eps else np.nan

    std_obs = float(np.std(q_obs, ddof=1)) if len(q_obs) > 1 else 0.0
    std_sim = float(np.std(q_sim, ddof=1)) if len(q_sim) > 1 else 0.0
    if std_obs > np.finfo(float).eps and std_sim > np.finfo(float).eps and mean_obs > 0:
        r = float(np.corrcoef(q_obs, q_sim)[0, 1])
        beta = float(np.mean(q_sim) / mean_obs)
        gamma = float(std_sim / std_obs)
        kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (beta - 1.0) ** 2 + (gamma - 1.0) ** 2))
    else:
        kge = np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "NRMSE_%": nrmse_pct,
        "PBIAS_%": pbias_pct,
        "NSE": nse,
        "KGE": kge,
    }


def _ols_and_hac_slope_se(t: np.ndarray, residuals: np.ndarray) -> tuple[float, float]:
    """
    Classic OLS SE and genuine Newey–West (1987) Bartlett-kernel HAC SE for slope
    of y = b0 + b1*t with small-sample DOF scaling n/(n-2) and bandwidth L = floor(n^(1/3)).
    Does NOT floor SE_HAC at SE_OLS (negative residual autocorrelation can legitimately yield SE_HAC < SE_OLS).
    """
    n = len(t)
    if n <= 2:
        return np.nan, np.nan

    t_centered = t - np.mean(t)
    sxx = float(np.sum(t_centered ** 2))
    if sxx <= np.finfo(float).eps:
        return np.nan, np.nan

    s2 = float(np.sum(residuals ** 2) / (n - 2))
    se_ols = float(np.sqrt(max(s2 / sxx, 0.0)))

    z = t_centered * residuals
    max_lag = max(1, int(np.floor(n ** (1.0 / 3.0))))
    meat = float(np.sum(z ** 2))
    for lag in range(1, min(max_lag + 1, n - 1)):
        weight = 1.0 - lag / float(max_lag + 1)
        meat += 2.0 * weight * float(np.sum(z[lag:] * z[:-lag]))

    if meat > 0.0:
        var_hac = (n / float(n - 2)) * meat / (sxx ** 2)
        se_hac = float(np.sqrt(var_hac))
    else:
        se_hac = se_ols
    return se_ols, se_hac


def fit_exponential_recession(
    Q,
    epsilon: float = DISCHARGE_EPSILON,
    r2_threshold: float = FIT_QUALITY_R2_THRESHOLD,
) -> dict | None:
    """Fit Q(t) = Q0 * exp(-alpha * t) via log-linear OLS and NLS with HAC 95% CI."""
    q = np.asarray(Q, dtype=float).reshape(-1)
    n = len(q)
    if n < 3 or not np.all(np.isfinite(q)) or np.any(q <= 0):
        return None

    q_safe = np.clip(q, epsilon, None)
    log_q = np.log(q_safe)
    t = np.arange(n, dtype=float)

    slope, log_q0 = np.polyfit(t, log_q, 1)
    alpha = float(-slope)
    log_q0 = float(log_q0)

    log_q_fit = log_q0 - alpha * t
    log_res = log_q - log_q_fit
    ss_res = float(np.sum(log_res ** 2))
    ss_tot = float(np.sum((log_q - np.mean(log_q)) ** 2))
    fit_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > np.finfo(float).eps else np.nan

    smearing = float(np.mean(np.exp(log_res)))
    error_metrics = compute_error_metrics(q_safe, np.exp(log_q_fit))

    se_ols, se_hac = _ols_and_hac_slope_se(t, log_res)
    t_crit = float(stats.t.ppf(0.975, df=n - 2)) if n > 2 else 1.96
    ci_95_low = float(alpha - t_crit * se_hac) if np.isfinite(se_hac) else np.nan
    ci_95_high = float(alpha + t_crit * se_hac) if np.isfinite(se_hac) else np.nan

    try:
        popt, _ = curve_fit(
            lambda x, q0_p, a_p: q0_p * np.exp(-a_p * x),
            t,
            q_safe,
            p0=[float(np.exp(log_q0)), max(alpha, 1e-4)],
            bounds=([epsilon, 0.0], [np.inf, 2.0]),
            maxfev=5000,
        )
        q0_nls, alpha_nls = float(popt[0]), float(popt[1])
    except Exception:
        q0_nls, alpha_nls = np.nan, np.nan

    lr_slope, lr_r2 = check_linear_reservoir(q_safe, epsilon=epsilon)

    k_const = float(np.exp(-alpha)) if np.isfinite(alpha) else np.nan
    tau_days = float(1.0 / alpha) if alpha > 0 else np.nan
    half_life = float(np.log(2.0) / alpha) if alpha > 0 else np.nan
    if np.isfinite(fit_r2) and alpha > 0 and fit_r2 >= r2_threshold:
        quality = "Good"
    elif np.isfinite(fit_r2) and alpha > 0 and fit_r2 >= FIT_QUALITY_MODERATE_R2_THRESHOLD:
        quality = "Moderate"
    else:
        quality = "Low"

    return {
        "Alpha": alpha,
        "Alpha_NLS": alpha_nls,
        "Alpha_SE_OLS": se_ols,
        "Alpha_SE_HAC": se_hac,
        "HAC_Inference_Note": "Asymptotic_HAC (n>=15)" if len(q) >= 15 else "Short_Window_Caution (n<15)",
        "Alpha_CI_95_Low": ci_95_low,
        "Alpha_CI_95_High": ci_95_high,
        "Recession_Constant_k": k_const,
        "Time_Constant_Days": tau_days,
        "Half_Life_Days": half_life,
        "Log_Q0": log_q0,
        "Q0_Fitted": float(np.exp(log_q0)),
        "Q0_NLS": q0_nls,
        "Smearing_Factor": smearing,
        "Fit_R2": fit_r2,
        **error_metrics,
        "LinearReservoir_Slope": lr_slope,
        "LinearReservoir_R2": lr_r2,
        "Quality": quality,
    }


_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _assign_wy_scalar(dt_val, wy_start_month: int) -> int:
    if wy_start_month == 1:
        return int(dt_val.year)
    return int(dt_val.year + 1) if int(dt_val.month) >= wy_start_month else int(dt_val.year)


def _is_deep_drought_mask(df: pd.DataFrame) -> pd.Series:
    """True Deep-Drought requires duration >= 20 d AND Q_Start_Percentile <= 50."""
    dur_ok = df["Baseflow_Observation_Count"].ge(DEEP_DROUGHT_LENGTH)
    if "Q_Start_Percentile" in df.columns:
        return dur_ok & df["Q_Start_Percentile"].le(DEEP_DROUGHT_MAX_Q0_PCT)
    return pd.Series(False, index=df.index)


def _is_prolonged_highflow_mask(df: pd.DataFrame) -> pd.Series:
    """Prolonged (>= 20 d) recessions starting above Q50 (e.g., snowmelt drawdowns)."""
    dur_ok = df["Baseflow_Observation_Count"].ge(DEEP_DROUGHT_LENGTH)
    if "Q_Start_Percentile" in df.columns:
        return dur_ok & (~df["Q_Start_Percentile"].le(DEEP_DROUGHT_MAX_Q0_PCT))
    return dur_ok


def plot_alpha_series(
    estimates_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    river_name: str,
    figures_directory: Path,
    wy_start_month: int = 10,
) -> None:
    """
    Plot event-level alpha colored by Flow State (Q0 quantile) with marker shape
    encoding Duration Tier, subtle IQR band (n>=3), Water-Year median line (broken
    at n=0 with explicit n=0 annotations), and hollow rings on single-event WYs.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    valid = estimates_df[
        estimates_df["Status"].eq("Success") & estimates_df["Alpha"].notna()
    ].copy()
    if valid.empty:
        return

    x_col = "Water_Year" if "Water_Year" in valid.columns else "Year"

    # Restrict scatter & median consistently to complete Water Years when available
    # (prevents orphan partial-boundary WY dots floating disconnected from the median line)
    plot_y = yearly_df.copy() if not yearly_df.empty else pd.DataFrame()
    has_complete = (
        not plot_y.empty
        and "Complete_Water_Year" in plot_y.columns
        and bool(plot_y["Complete_Water_Year"].any())
    )
    if has_complete:
        complete_wys = set(plot_y.loc[plot_y["Complete_Water_Year"], "Water_Year"].astype(int).tolist())
        valid = valid[valid[x_col].astype(int).isin(complete_wys)].copy()
        plot_y = plot_y[plot_y["Complete_Water_Year"]].copy()
        if valid.empty:
            return

    q_low_pct = 100.0 * SEPARATION_CONFIG.flow_state_low_quantile
    q_mod_pct = 100.0 * SEPARATION_CONFIG.flow_state_moderate_quantile

    def _flow_tier(pct_val: float) -> str:
        if not np.isfinite(pct_val):
            return "Moderate"
        if pct_val <= q_low_pct:
            return "Low"
        if pct_val <= q_mod_pct:
            return "Moderate"
        return "High"

    if "Q_Start_Percentile" in valid.columns:
        valid["_Flow_Tier"] = valid["Q_Start_Percentile"].apply(_flow_tier)
    else:
        valid["_Flow_Tier"] = "Moderate"

    flow_colors = {
        "Low": ("#1b9e77", "#0d5c45"),
        "Moderate": ("#e68a00", "#8c510a"),
        "High": ("#4e79a7", "#234263"),
    }

    is_deep = _is_deep_drought_mask(valid)
    is_prolonged = _is_prolonged_highflow_mask(valid)
    valid["_Dur_Tier"] = np.where(is_deep, "Deep", np.where(is_prolonged, "Prolonged", "Standard"))

    fig, ax = plt.subplots(figsize=(12.2, 5.8))

    # Build contiguous complete-WY grid for median, IQR band, and n=0 markers
    zero_event_wys: list[int] = []
    if not plot_y.empty:
        y_xcol = "Water_Year" if "Water_Year" in plot_y.columns else "Year"
        plot_y = plot_y.sort_values(y_xcol)
        wy_min, wy_max = int(plot_y[y_xcol].min()), int(plot_y[y_xcol].max())
        full_grid = pd.DataFrame({y_xcol: np.arange(wy_min, wy_max + 1)})
        plot_y = full_grid.merge(plot_y, on=y_xcol, how="left")

        # Per-WY Q25–Q75 IQR band for WYs with n >= 3 events
        iqr_stats = (
            valid.groupby(x_col)["Alpha"]
            .agg(
                cnt="count",
                q25=lambda s: float(np.percentile(s, 25)),
                q75=lambda s: float(np.percentile(s, 75)),
            )
            .reset_index()
        )
        iqr_stats.loc[iqr_stats["cnt"] < 3, ["q25", "q75"]] = np.nan
        plot_y = plot_y.merge(iqr_stats[[x_col, "q25", "q75"]], left_on=y_xcol, right_on=x_col, how="left")

        if plot_y["q25"].notna().any():
            ax.fill_between(
                plot_y[y_xcol], plot_y["q25"], plot_y["q75"],
                color="steelblue", alpha=0.14, zorder=1,
            )

        zero_event_wys = plot_y.loc[plot_y["Total_Events"].fillna(0) == 0, y_xcol].astype(int).tolist()

    # Plot event scatter: color = Flow State, marker = Duration Tier
    # Use slight deterministic x-offset only if two points in the same WY are nearly identical in alpha
    marker_map = {"Standard": ("o", 36, 0.72), "Prolonged": ("s", 52, 0.90), "Deep": ("D", 58, 0.92)}
    for dur_key in ("Standard", "Prolonged", "Deep"):
        sub_d = valid[valid["_Dur_Tier"] == dur_key]
        if sub_d.empty:
            continue
        mk, sz, alp = marker_map[dur_key]
        for fl_key in ("High", "Moderate", "Low"):
            sub_df = sub_d[sub_d["_Flow_Tier"] == fl_key]
            if sub_df.empty:
                continue
            fc, ec = flow_colors[fl_key]
            z_ord = 3 if dur_key == "Standard" else 4
            ax.scatter(
                sub_df[x_col],
                sub_df["Alpha"],
                c=fc,
                edgecolors=ec,
                linewidths=0.85,
                alpha=alp,
                s=sz,
                marker=mk,
                zorder=z_ord,
            )

    # Plot Water-Year median line (broken cleanly at n=0) + multi/single event markers
    if not plot_y.empty:
        y_xcol = "Water_Year" if "Water_Year" in plot_y.columns else "Year"
        ax.plot(
            plot_y[y_xcol],
            plot_y["Median_Alpha"],
            "-",
            color="navy",
            linewidth=2.0,
            zorder=5,
        )
        multi_ev = plot_y[plot_y["Total_Events"].fillna(0) >= 2]
        single_ev = plot_y[plot_y["Total_Events"].fillna(0) == 1]
        if not multi_ev.empty:
            ax.scatter(
                multi_ev[y_xcol], multi_ev["Median_Alpha"],
                c="navy", edgecolors="white", linewidths=0.9, s=42, zorder=6,
            )
        if not single_ev.empty:
            # Open halo ring around the single event so its Flow-State color & shape stay fully visible!
            ax.scatter(
                single_ev[y_xcol], single_ev["Median_Alpha"],
                facecolors="none", edgecolors="navy", linewidths=1.8, s=115, zorder=6,
            )

    y_max = float(valid["Alpha"].max())
    ax.set_ylim(0.0, max(y_max * 1.14, 0.05))

    # Explicitly annotate zero-event complete Water Years (e.g., WY 1991)
    for z_wy in zero_event_wys:
        ax.axvline(z_wy, color="0.72", ls=":", lw=1.0, zorder=1)
        ax.text(
            z_wy, 0.004, "n=0",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="0.40",
            bbox={"facecolor": "white", "edgecolor": "0.80", "alpha": 0.90, "pad": 1.4},
            zorder=7,
        )

    # Clean, non-overlapping legend placed ABOVE the axes
    n_low = int((valid["_Flow_Tier"] == "Low").sum())
    n_mod = int((valid["_Flow_Tier"] == "Moderate").sum())
    n_hi = int((valid["_Flow_Tier"] == "High").sum())
    n_std = int((valid["_Dur_Tier"] == "Standard").sum())
    n_prol = int((valid["_Dur_Tier"] == "Prolonged").sum())
    n_deep = int((valid["_Dur_Tier"] == "Deep").sum())

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=flow_colors["Low"][0], markeredgecolor=flow_colors["Low"][1], ms=6.2, label=f"Low-Q (Q₀≤Q₅₀, n={n_low})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=flow_colors["Moderate"][0], markeredgecolor=flow_colors["Moderate"][1], ms=6.2, label=f"Moderate-Q (Q₅₀–Q₇₅, n={n_mod})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=flow_colors["High"][0], markeredgecolor=flow_colors["High"][1], ms=6.2, label=f"High-Q (Q₀>Q₇₅, n={n_hi})"),
        Line2D([0], [0], color="navy", lw=2.0, marker="o", ms=5.5, markerfacecolor="navy", markeredgecolor="white", label="WY median α (n≥2; breaks at n=0)"),
        Patch(facecolor="steelblue", alpha=0.18, edgecolor="none", label="Within-WY IQR (n≥3)"),
    ]
    if (not plot_y.empty) and bool((plot_y["Total_Events"].fillna(0) == 1).any()):
        handles.insert(4, Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="navy", markeredgewidth=1.7, ms=8.0, label="Single-event WY ring (n=1)"))
    if n_prol > 0:
        handles.append(
            Line2D([0], [0], marker="s", color="none", markerfacecolor="0.65", markeredgecolor="0.25", ms=6.5, label=f"Square: Prolonged ≥{DEEP_DROUGHT_LENGTH}d (Q₀>Q₅₀, n={n_prol})")
        )
    if n_deep > 0:
        handles.append(
            Line2D([0], [0], marker="D", color="none", markerfacecolor="0.65", markeredgecolor="0.25", ms=6.5, label=f"Diamond: Deep-drought ≥{DEEP_DROUGHT_LENGTH}d (Q₀≤Q₅₀, n={n_deep})")
        )

    m_lbl = _MONTH_NAMES[wy_start_month - 1]
    ax.set_xlabel(f"Water Year (Starts {m_lbl} 1)")
    ax.set_ylabel("Recession coefficient α (1/day)")
    scope_note = "Complete Water Years" if has_complete else "All Water Years"
    ax.set_title(
        f"{river_name} – Event-Scale Recession Coefficient (α) by Flow State & Water Year ({scope_note}, n={len(valid)})",
        fontsize=11.5, fontweight="bold", pad=56,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(Path(figures_directory) / "Alpha.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

def process_alpha_estimates(
    river_name: str,
    data: pd.DataFrame,
    results_directory: Path,
    wy_start_month: int = 10,
) -> dict:
    """Estimate exponential recession coefficient alpha and fit errors for every detected window."""
    results_directory = Path(results_directory)
    tables_directory = results_directory / "Tables"
    figures_directory = results_directory / "Figures" / "03_Water_Year_Analysis"
    figures_directory.mkdir(parents=True, exist_ok=True)
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    windows_file = tables_directory / "baseflow_windows.csv"
    if not windows_file.exists():
        raise FileNotFoundError(f"Baseflow windows file not found: {windows_file}")

    windows_df = pd.read_csv(windows_file)
    working = data.reset_index(drop=True).copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working["Streamflow"] = pd.to_numeric(working["Streamflow"], errors="coerce")

    detected_windows = (
        windows_df[windows_df["Status"].eq("Detected")].copy()
        if (not windows_df.empty and "Status" in windows_df.columns)
        else pd.DataFrame()
    )

    records = []
    for _, row in detected_windows.iterrows():
        interval_id = row["Interval_ID"]
        base_record = {
            "Interval_ID": interval_id,
            "Detection_Method": row.get("Detection_Method", "PeakInterval_Physical"),
            "Year": np.nan,
            "Water_Year": np.nan,
            "Regime_Tier": row.get("Regime_Tier", None),
            "Q_Start": row.get("Q_Start", np.nan),
            "Q_Start_Percentile": row.get("Q_Start_Percentile", np.nan),
            "Max_1Day_Drop_Fraction": row.get("Max_1Day_Drop_Fraction", np.nan),
            "Max_Step_Share_Of_Decline": row.get("Max_Step_Share_Of_Decline", np.nan),
            "Max_To_Mean_LogDrop_Ratio": row.get("Max_To_Mean_LogDrop_Ratio", np.nan),
            "Regime_Discontinuity_Flag": bool(row.get("Regime_Discontinuity_Flag", False)) if pd.notna(row.get("Regime_Discontinuity_Flag", False)) else False,
            "Baseflow_Start_Date": row.get("Baseflow_Start_Date", pd.NaT),
            "Baseflow_End_Date": row.get("Baseflow_End_Date", pd.NaT),
            "Baseflow_Start_Index": row.get("Baseflow_Start_Index", np.nan),
            "Baseflow_End_Index": row.get("Baseflow_End_Index", np.nan),
            "Baseflow_Observation_Count": np.nan,
            "Alpha": np.nan,
            "Status": None,
        }

        try:
            start_idx = int(float(row["Baseflow_Start_Index"]))
            end_idx = int(float(row["Baseflow_End_Index"]))
        except (TypeError, ValueError):
            records.append({**base_record, "Status": "Invalid_Window_Indices"})
            continue

        if start_idx < 0 or end_idx >= len(working) or end_idx < start_idx:
            records.append({**base_record, "Status": "Out_Of_Range_Indices"})
            continue

        segment = working.iloc[start_idx:end_idx + 1]
        q_late = segment["Streamflow"].to_numpy(dtype=float)
        base_record["Baseflow_Observation_Count"] = len(q_late)
        if pd.notna(segment["Date"].iloc[0]):
            d0_seg = segment["Date"].iloc[0]
            base_record["Year"] = int(d0_seg.year)
            base_record["Water_Year"] = _assign_wy_scalar(d0_seg, wy_start_month)

        if len(q_late) < MINIMUM_BASEFLOW_LENGTH:
            records.append({**base_record, "Status": "Window_Too_Short"})
            continue

        if not np.all(np.isfinite(q_late)) or np.any(q_late <= 0):
            records.append({**base_record, "Status": "Invalid_Discharge"})
            continue

        fit = fit_exponential_recession(q_late)
        if fit is None:
            records.append({**base_record, "Status": "Fit_Failed"})
            continue

        records.append({**base_record, **fit, "Status": "Success"})

    estimates_df = pd.DataFrame(records)
    output_file = tables_directory / "alpha_estimates.csv"
    estimates_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    # Build Water-Year Alpha Summary across ALL Water Years (including 0-event WYs + Complete_Water_Year flag)
    valid_dates_all = working.dropna(subset=["Date", "Streamflow"]).copy()
    valid_dates_all["Water_Year"] = [_assign_wy_scalar(d, wy_start_month) for d in valid_dates_all["Date"]]
    wy_obs_map = valid_dates_all.groupby("Water_Year")["Streamflow"].count().to_dict()
    all_wys_sorted = sorted(wy_obs_map.keys())

    yearly_rows = []
    valid = (
        estimates_df[estimates_df["Status"].eq("Success")].copy()
        if (not estimates_df.empty and "Status" in estimates_df.columns)
        else pd.DataFrame()
    )
    for wy_yr in all_wys_sorted:
        obs_days_wy = int(wy_obs_map.get(wy_yr, 0))
        is_complete = bool(obs_days_wy >= 300)
        grp = valid[valid["Water_Year"] == wy_yr] if (not valid.empty and "Water_Year" in valid.columns) else pd.DataFrame()
        if grp.empty:
            if not is_complete:
                continue
            yearly_rows.append({
                "Water_Year": int(wy_yr), "WY_Start_Month": int(wy_start_month),
                "Observed_Days": obs_days_wy, "Complete_Water_Year": is_complete,
                "Total_Events": 0, "Deep_Drought_Events": 0, "Prolonged_HighFlow_Events": 0,
                "Mean_Window_Days": np.nan, "Max_Window_Days": np.nan,
                "Mean_Alpha": np.nan, "Median_Alpha": np.nan, "IQR_Alpha": np.nan,
                "Deep_Drought_Median_Alpha": np.nan, "Mean_Fit_R2": np.nan, "Mean_NSE": np.nan, "Mean_RMSE": np.nan,
            })
            continue
        deep_grp = grp[_is_deep_drought_mask(grp)]
        prol_grp = grp[_is_prolonged_highflow_mask(grp)]
        yearly_rows.append({
            "Water_Year": int(wy_yr), "WY_Start_Month": int(wy_start_month),
            "Observed_Days": obs_days_wy, "Complete_Water_Year": is_complete,
            "Total_Events": int(len(grp)), "Deep_Drought_Events": int(len(deep_grp)),
            "Prolonged_HighFlow_Events": int(len(prol_grp)),
            "Mean_Window_Days": float(grp["Baseflow_Observation_Count"].mean()),
            "Max_Window_Days": int(grp["Baseflow_Observation_Count"].max()),
            "Mean_Alpha": float(grp["Alpha"].mean()),
            "Median_Alpha": float(grp["Alpha"].median()),
            "IQR_Alpha": float(np.percentile(grp["Alpha"], 75) - np.percentile(grp["Alpha"], 25)),
            "Deep_Drought_Median_Alpha": float(deep_grp["Alpha"].median()) if not deep_grp.empty else np.nan,
            "Mean_Fit_R2": float(grp["Fit_R2"].mean()),
            "Mean_NSE": float(grp["NSE"].mean()),
            "Mean_RMSE": float(grp["RMSE"].mean()),
        })
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_file = tables_directory / "yearly_alpha_summary.csv"
    yearly_df.to_csv(yearly_file, index=False, encoding="utf-8-sig")

    if not estimates_df.empty:
        plot_alpha_series(estimates_df, yearly_df, river_name, figures_directory, wy_start_month=wy_start_month)
        success_mask = estimates_df["Status"].eq("Success")
        successful_count = int(success_mask.sum())
        failed_count = int((~success_mask).sum())
        good_count = int((success_mask & estimates_df["Quality"].eq("Good")).sum())
        mod_count = int((success_mask & estimates_df["Quality"].eq("Moderate")).sum())
        disc_count = int((success_mask & estimates_df["Regime_Discontinuity_Flag"].astype(bool)).sum()) if "Regime_Discontinuity_Flag" in estimates_df.columns else 0
        deep_mask = success_mask & _is_deep_drought_mask(estimates_df)
        prol_mask = success_mask & _is_prolonged_highflow_mask(estimates_df)
        deep_count = int(deep_mask.sum())
        prol_count = int(prol_mask.sum())
        mean_alpha = float(estimates_df.loc[success_mask, "Alpha"].mean()) if successful_count > 0 else np.nan
        median_alpha = float(estimates_df.loc[success_mask, "Alpha"].median()) if successful_count > 0 else np.nan
        deep_median_alpha = float(estimates_df.loc[deep_mask, "Alpha"].median()) if deep_count > 0 else np.nan
        event_med_bn_b = float(estimates_df.loc[success_mask, "LinearReservoir_Slope"].median()) if (successful_count > 0 and "LinearReservoir_Slope" in estimates_df.columns) else np.nan
        mean_rmse = float(estimates_df.loc[success_mask, "RMSE"].mean()) if successful_count > 0 else np.nan
        mean_nse = float(estimates_df.loc[success_mask, "NSE"].mean()) if successful_count > 0 else np.nan
        years_covered = int((yearly_df["Total_Events"] > 0).sum()) if not yearly_df.empty else 0
    else:
        successful_count = failed_count = good_count = mod_count = disc_count = deep_count = prol_count = years_covered = 0
        mean_alpha = median_alpha = deep_median_alpha = event_med_bn_b = mean_rmse = mean_nse = np.nan

    print(
        f"✔ Alpha estimation complete: {successful_count} events across {years_covered} years "
        f"({good_count} Good, {mod_count} Moderate, {successful_count - good_count - mod_count} Low, {disc_count} Discontinuity-Flagged), "
        f"median α={median_alpha:.5f}/d (deep={deep_median_alpha:.5f}/d), mean NSE={mean_nse:.3f}"
    )

    return {
        "River": river_name,
        "Total_Detected_Windows": len(detected_windows),
        "Successful_Estimates": successful_count,
        "Failed_Estimates": failed_count,
        "Good_Quality_Estimates": good_count,
        "Moderate_Quality_Estimates": mod_count,
        "Discontinuity_Flagged_Events": disc_count,
        "Deep_Drought_Estimates": deep_count,
        "Prolonged_HighFlow_Estimates": prol_count,
        "Event_Median_BN_b": event_med_bn_b,
        "Years_With_Alpha": years_covered,
        "Mean_Alpha": mean_alpha,
        "Median_Alpha": median_alpha,
        "Deep_Drought_Median_Alpha": deep_median_alpha,
        "Mean_RMSE": mean_rmse,
        "Mean_NSE": mean_nse,
        "Table_Path": str(output_file),
        "Yearly_Table_Path": str(yearly_file),
    }
