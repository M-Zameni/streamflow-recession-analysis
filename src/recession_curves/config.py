"""
Centralized configuration for the Recession Curves pipeline (v15.8 — Q1 Journal Publication Edition (+ Continuous Cycle MRC & Irregular-Time Cycle BFAST)).

Integrates peer-reviewed 2020–2026 hydrological standards (100% streamflow-only):
- Stage 1B Automated Flow-Regulation & Hydropower-Peaking Screening (Weekend/Weekday
  low-flow shift, low-flow weekday peak concentration, Richards–Baker flashiness at
  Q <= Q30/Q50, and constant-discharge flat-line plateau detection)
- Dual-regime event recession detection (Stage 3A physical peak-interval rules +
  Stage 3B Vogel & Kroll 1992 low-flow sweep) with joint Deep-Drought definition
  (duration >= 20 d AND Q_Start_Percentile <= 50)
- Full-record Exponential Time Stepping (ETS; Roques et al., 2017) lower-envelope
  groundwater recession constant k_GW using equal-frequency quantile binning and
  Bias-Corrected (BC) Water-Year block-bootstrap confidence intervals
- McMahon, Nathan, & George (2026, HESS 30:893–903) Probabilistic Percentile-Family MRCs
  (P10, P25, P50, P75, P90 exceedance recession curves)
- Trotter et al. (2024, JoH 630:130707) Non-Stationary Rolling Recession Tracking
  with non-overlapping block verification and ETS sample-size-controlled partial trend tests
- Ephemeral-safe (strict Q > 0) 7-method Baseflow Separation Ensemble ranked via
  Xie et al. (2020) strict-baseflow KGE with extreme-flood overshoot diagnostics
- Water-Year baseflow cycles (linear + nonlinear Wittenberg seasonal drawdown fits +
  non-circular raw lower envelope), continuous-hinge within-year piecewise-linear
  segmentation, and AR(1) Sieve-Bootstrap BFAST with signed residual AR(1), Ljung–Box
  diagnostics, logit-space BFI robustness checks, and DP-BIC-MA changepoint weights
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(
    os.environ.get("RECESSION_CURVES_ROOT", DEFAULT_PROJECT_ROOT)
).expanduser().resolve()


def get_project_path(environment_variable: str, default: Path) -> Path:
    value = os.environ.get(environment_variable)
    if value:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()
    return default.resolve()


DATA_DIR = get_project_path("RECESSION_CURVES_DATA", PROJECT_ROOT / "data")
INPUT_DIR = get_project_path("RECESSION_CURVES_INPUT", DATA_DIR / "input")
PROCESSED_DIR = get_project_path("RECESSION_CURVES_PROCESSED", DATA_DIR / "processed")
RESULTS_DIR = get_project_path("RECESSION_CURVES_RESULTS", PROJECT_ROOT / "results")


@dataclass(frozen=True)
class InputConfig:
    file_extensions: tuple[str, ...] = (".xlsx", ".xls", ".csv")
    sheet_name: int | str = 0
    date_column_index: int = 0
    discharge_column_index: int = 1
    max_header_scan_rows: int = 10
    expected_frequency: str = "D"
    discharge_unit: str = "m³/s"


INPUT_CONFIG = InputConfig()


@dataclass(frozen=True)
class PeakDetectionConfig:
    smoothing_window: int = 3
    noise_multiplier: float = 3.0
    minimum_log_prominence: float = 0.0
    minimum_segment_length: int = 5
    snap_peak_to_raw_maximum: bool = True


PEAK_CONFIG = PeakDetectionConfig()


@dataclass(frozen=True)
class RegulationScreeningConfig:
    low_flow_quantile: float = 0.50
    very_low_flow_quantile: float = 0.30
    flat_step_relative_tolerance: float = 0.001
    flat_plateau_min_days: int = 5
    peaking_weekend_drop_threshold_pct: float = -10.0
    peaking_weekday_peak_frac_threshold: float = 0.85
    peaking_low_rbi_threshold: float = 0.14
    flat_plateau_runs_per_decade_threshold: float = 2.0
    alpha_significance: float = 0.01


REGULATION_CONFIG = RegulationScreeningConfig()


@dataclass(frozen=True)
class RecessionDetectionConfig:
    minimum_interval_days: int = 10
    context_days: int = 7
    hydrograph_window_years: int = 4


RECESSION_CONFIG = RecessionDetectionConfig()


@dataclass(frozen=True)
class BaseflowDetectionConfig:
    smoothing_window: int = 5
    recovery_persistence: int = 3
    minimum_recovery_fraction: float = 0.05
    recovery_noise_multiplier: float = 3.0
    allow_terminal_peak_rise_endpoint: bool = True

    minimum_candidate_length: int = 10
    minimum_baseflow_length_days: int = 7
    deep_drought_length_days: int = 20
    deep_drought_max_start_percentile: float = 50.0
    minimum_post_peak_exclusion_days: int = 3
    minimum_days_after_local_peak: int = 2
    require_post_inflection_start: bool = True
    inflection_search_days: int = 7

    number_of_blocks: int = 3
    short_window_blocks: int = 2
    short_window_threshold_days: int = 12
    minimum_block_length: int = 3
    maximum_block_slope_cv: float = 0.60
    minimum_net_decline_fraction: float = 0.10
    minimum_window_r2: float = 0.65
    maximum_raw_rebound_fraction: float = 0.15
    maximum_single_day_rise_fraction: float = 0.15
    minimum_strict_declining_fraction: float = 0.60
    maximum_consecutive_flat_steps: int = 2
    flat_step_relative_tolerance: float = 1e-4
    minimum_log_quadratic_curvature: float = -0.002
    maximum_late_to_early_slope_ratio: float = 1.80
    require_declining_start: bool = True
    require_monotonic_block_means: bool = True

    enable_vogel_kroll_lowflow: bool = True
    lowflow_quantile_threshold: float = 0.50
    lowflow_ma_window_days: int = 3
    lowflow_min_length_days: int = 8
    lowflow_min_raw_r2: float = 0.60
    lowflow_min_net_decline: float = 0.08
    lowflow_min_late_half_decline: float = 0.03
    lowflow_max_raw_1d_rise: float = 0.20
    lowflow_max_ma_rebound: float = 0.05
    lowflow_min_ma_declining_fraction: float = 0.65
    lowflow_min_ma_quad_curvature: float = -0.0025
    lowflow_min_days_after_local_peak: int = 2

    # Regime discontinuity diagnostics (both Stage 3A and Stage 3B)
    discontinuity_max_1d_drop_fraction: float = 0.25
    discontinuity_max_step_share: float = 0.45
    discontinuity_max_logdrop_ratio: float = 3.5

    discharge_epsilon: float = 1e-6


BASEFLOW_CONFIG = BaseflowDetectionConfig()


@dataclass(frozen=True)
class BaseflowSeparationConfig:
    eckhardt_bfi_max_method: str = "collischonn_fan"
    eckhardt_bfi_max_fallback: float = 0.80
    eckhardt_bfi_max_sensitivity_delta: float = 0.05
    lyne_hollick_alpha: float = 0.925
    lyne_hollick_passes: int = 3
    lh_reccal_beta_bounds: tuple[float, float] = (0.72, 0.985)
    lh_reccal_passes: int = 3
    ukih_block_days: int = 5
    filter_warmup_days: int = 30
    fallback_alpha_per_day: float = 0.025

    # Decoupled 2D observational classification (Flow_State x Recession_Dynamics)
    flow_state_low_quantile: float = 0.50
    flow_state_moderate_quantile: float = 0.75
    recession_slow_min_half_life_days: float = 20.0
    recession_intermediate_min_half_life_days: float = 10.0


SEPARATION_CONFIG = BaseflowSeparationConfig()


@dataclass(frozen=True)
class CycleAndBfastConfig:
    water_year_start_month: int | str = "auto"
    water_year_min_observed_days: int = 300
    water_year_smoothing_days: int = 15
    water_year_min_drawdown_days: int = 30
    water_year_raw_envelope_bin_days: int = 15

    within_year_bin_days: int = 10
    within_year_min_segment_days: int = 20
    within_year_max_breakpoints: int = 3
    within_year_min_sse_reduction: float = 0.15
    within_year_slope_threshold_per_day: float = 0.002
    within_year_use_continuous_hinge: bool = True

    cycle_smoothing_days: int = 31
    cycle_min_peak_distance_days: int = 90
    cycle_min_log_prominence_iqr_factor: float = 0.35
    cycle_min_log_prominence_floor: float = 0.20
    cycle_snap_radius_days: int = 15
    cycle_max_gap_days: int = 10
    annual_cycle_min_days: int = 300
    annual_cycle_max_days: int = 420

    bfast_period_months: int = 12
    bfast_harmonic_order: int = 2
    bfast_min_segment_fraction: float = 0.15
    bfast_min_segment_years: int = 2
    bfast_max_breakpoints: int = 4
    bfast_alpha_significance: float = 0.05
    bfast_max_iterations: int = 5
    bfast_min_months_required: int = 36
    bfast_supf_bootstrap_iterations: int = 499
    bfast_log_transform_flow: bool = True
    beast_cp_window_months: int = 7


CYCLE_BFAST_CONFIG = CycleAndBfastConfig()

@dataclass(frozen=True)
class CycleRecessionConfig:
    good_fit_r2_threshold: float = 0.70
    moderate_fit_r2_threshold: float = 0.50
    raw_env_long_bin_days: int = 10
    raw_env_short_bin_days: int = 5
    raw_env_long_threshold_days: int = 40
    min_cycles_for_season_mrc: int = 3
    cycle_bootstrap_iterations: int = 2000
    ets_n_bins: int = 10
    ets_min_bin_count: int = 5
    bfast_min_segment_fraction: float = 0.15
    bfast_min_segment_cycles: int = 8
    bfast_max_breakpoints: int = 3
    bfast_alpha_significance: float = 0.05
    bfast_supf_bootstrap_iterations: int = 499
    bfast_max_iterations: int = 5
    plot_cycle_gallery: bool = True
    plot_cycle_timeline: bool = True
    plot_cycle_mrc: bool = True
    plot_cycle_bfast: bool = True
    plot_individual_cycles: bool = True


CYCLE_RECESSION_CONFIG = CycleRecessionConfig()



@dataclass(frozen=True)
class AnalysisConfig:
    random_seed: int = 42
    bootstrap_iterations: int = 2000
    fit_quality_r2_threshold: float = 0.80
    fit_quality_moderate_r2_threshold: float = 0.70
    mrc_n_bins: int = 12
    mrc_min_bin_count: int = 3
    mrc_low_flow_quantile: float = 0.75
    mrc_min_tier_windows: int = 5
    mrc_good_quality_only: bool = False
    mrc_exclude_discontinuities: bool = True
    mrc_binning_method: str = "quantile"
    ets_min_relative_drop: float = 0.01

    gw_ets_min_relative_drop: float = 0.02
    gw_lower_envelope_quantile: float = 0.25
    gw_lower_envelope_min_run_days: int = 4
    gw_lower_envelope_trim_days: int = 2
    gw_lower_envelope_q_upper_quantile: float = 0.75
    gw_lower_envelope_n_bins: int = 12
    gw_lower_envelope_min_bin_count: int = 8
    monthly_ets_min_run_days: int = 3
    monthly_ets_min_pairs_per_month: int = 5

    mrc_percentile_levels: tuple[int, ...] = (10, 25, 50, 75, 90)
    rolling_recession_window_years: int = 2
    rolling_recession_min_pairs: int = 20
    rolling_bn_min_pairs: int = 40
    rolling_bn_min_r2: float = 0.50


ANALYSIS_CONFIG = AnalysisConfig()


@dataclass(frozen=True)
class PlottingConfig:
    figure_dpi: int = 300
    wy_composite_dpi: int = 200
    cycle_dpi: int = 180
    export_vector_pdf: bool = False
    context_days: int = 7
    include_log_plots: bool = False
    plot_water_year_recessions: bool = True
    plot_four_year_hydrographs: bool = True
    plot_individual_intervals: bool = False
    plot_baseflow_windows: bool = False
    plot_recession_curves: bool = False
    max_event_plots_per_river: int | None = None


PLOTTING_CONFIG = PlottingConfig()


def create_output_directories() -> None:
    for directory in (PROCESSED_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
