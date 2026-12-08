"""
Phase 6: Three-Chamber Spatial & Temporal Hydraulic Fingerprint Features.

STRICT LEAKAGE RULE:
    Never accept or inspect `scenario_truth`, `actual_volume_ml`, `is_registered`,
    `pump_commanded_on`, or virtual pump flow in observation-only feature extraction.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.core.hydraulic_model import solve_three_chamber_ode
from src.core.schemas import SiteCalibration


FEATURE_NAMES = [
    "w1_max_drawdown_cm",
    "w2_max_drawdown_cm",
    "w3_max_drawdown_cm",
    "w1_slope_cm_s",
    "w2_slope_cm_s",
    "w3_slope_cm_s",
    "w1_minus_w2_cm",
    "w2_minus_w3_cm",
    "w2_response_lag_s",
    "w3_response_lag_s",
    "w2_over_w1_ratio",
    "w3_over_w2_ratio",
    "recovery_rate_w1_cm_s",
    "model_residual_rmse_cm",
    "w1_residual_mean_cm",
    "w2_residual_mean_cm",
    "w3_residual_mean_cm",
    "total_storage_loss_ml",
]


def _safe_slope(t: np.ndarray, y: np.ndarray) -> float:
    mask = ~np.isnan(y)
    if np.sum(mask) < 3:
        return 0.0
    tt = t[mask] - t[mask][0]
    yy = y[mask]
    if float(np.ptp(tt)) < 1e-6:
        return 0.0
    slope, _ = np.polyfit(tt, yy, 1)
    return float(slope)


def _onset_time(t: np.ndarray, baseline: float, y: np.ndarray, thresh_cm: float = 0.25) -> Optional[float]:
    for i in range(len(t)):
        if not np.isnan(y[i]) and (baseline - y[i]) >= thresh_cm:
            return float(t[i])
    return None


def extract_three_chamber_features(
    time_s: np.ndarray,
    h1_cm: np.ndarray,
    h2_cm: np.ndarray,
    h3_cm: np.ndarray,
    calibration: Optional[SiteCalibration] = None,
    areas_cm2: Tuple[float, float, float] = (150.0, 150.0, 150.0),
) -> Dict[str, float]:
    """
    Extract 18 observation-only hydraulic fingerprint features from cleaned
    W1, W2, W3 water-level trajectories and (optionally) calibrated no-withdrawal
    expected-level residuals.
    """
    n = len(time_s)
    if n < 5:
        return {name: 0.0 for name in FEATURE_NAMES}

    k_base = min(8, max(3, n // 10))
    b1 = float(np.nanmedian(h1_cm[:k_base])) if np.any(~np.isnan(h1_cm[:k_base])) else float(np.nanmedian(h1_cm))
    b2 = float(np.nanmedian(h2_cm[:k_base])) if np.any(~np.isnan(h2_cm[:k_base])) else float(np.nanmedian(h2_cm))
    b3 = float(np.nanmedian(h3_cm[:k_base])) if np.any(~np.isnan(h3_cm[:k_base])) else float(np.nanmedian(h3_cm))

    dd1_arr = b1 - h1_cm
    dd2_arr = b2 - h2_cm
    dd3_arr = b3 - h3_cm

    w1_dd = float(np.nanmax(dd1_arr)) if np.any(~np.isnan(dd1_arr)) else 0.0
    w2_dd = float(np.nanmax(dd2_arr)) if np.any(~np.isnan(dd2_arr)) else 0.0
    w3_dd = float(np.nanmax(dd3_arr)) if np.any(~np.isnan(dd3_arr)) else 0.0

    # Peak drawdown index across W1 and W3
    idx_peak_w1 = int(np.nanargmax(dd1_arr)) if np.any(~np.isnan(dd1_arr)) else n // 2
    idx_peak_w3 = int(np.nanargmax(dd3_arr)) if np.any(~np.isnan(dd3_arr)) else n // 2
    idx_peak = idx_peak_w1 if w1_dd >= w3_dd else idx_peak_w3
    idx_peak = max(3, min(n - 2, idx_peak))

    w1_slope = _safe_slope(time_s[: idx_peak + 1], h1_cm[: idx_peak + 1])
    w2_slope = _safe_slope(time_s[: idx_peak + 1], h2_cm[: idx_peak + 1])
    w3_slope = _safe_slope(time_s[: idx_peak + 1], h3_cm[: idx_peak + 1])
    rec_w1 = _safe_slope(time_s[idx_peak:], h1_cm[idx_peak:])

    h1_p = float(h1_cm[idx_peak]) if not np.isnan(h1_cm[idx_peak]) else b1
    h2_p = float(h2_cm[idx_peak]) if not np.isnan(h2_cm[idx_peak]) else b2
    h3_p = float(h3_cm[idx_peak]) if not np.isnan(h3_cm[idx_peak]) else b3

    w1_minus_w2 = h1_p - h2_p
    w2_minus_w3 = h2_p - h3_p

    t_on1 = _onset_time(time_s, b1, h1_cm)
    t_on2 = _onset_time(time_s, b2, h2_cm)
    t_on3 = _onset_time(time_s, b3, h3_cm)

    w2_lag = (t_on2 - t_on1) if (t_on1 is not None and t_on2 is not None) else 0.0
    w3_lag = (t_on3 - t_on1) if (t_on1 is not None and t_on3 is not None) else 0.0

    w2_over_w1 = (w2_dd / w1_dd) if abs(w1_dd) > 0.25 else 0.0
    w3_over_w2 = (w3_dd / w2_dd) if abs(w2_dd) > 0.25 else 0.0

    # Expected no-withdrawal trajectory residuals
    g12 = calibration.g12_cm2_s if calibration is not None else 12.0
    g23 = calibration.g23_cm2_s if calibration is not None else 7.0
    a1, a2, a3 = calibration.area_cm2 if calibration is not None else areas_cm2

    sim_h0 = solve_three_chamber_ode(
        areas_cm2=(a1, a2, a3),
        g12_cm2_s=g12,
        g23_cm2_s=g23,
        h0_cm=(b1, b2, b3),
        q_local_ml_s=0.0,
        q_background_ml_s=0.0,
        time_s=time_s,
    )
    r1 = h1_cm - sim_h0.h1_cm
    r2 = h2_cm - sim_h0.h2_cm
    r3 = h3_cm - sim_h0.h3_cm
    all_r = np.concatenate([r1[~np.isnan(r1)], r2[~np.isnan(r2)], r3[~np.isnan(r3)]])
    res_rmse = float(np.sqrt(np.mean(all_r ** 2))) if len(all_r) > 0 else 0.0

    # Total storage loss from initial baseline to end median
    k_end = min(8, max(3, n // 10))
    e1 = float(np.nanmedian(h1_cm[-k_end:])) if np.any(~np.isnan(h1_cm[-k_end:])) else b1
    e2 = float(np.nanmedian(h2_cm[-k_end:])) if np.any(~np.isnan(h2_cm[-k_end:])) else b2
    e3 = float(np.nanmedian(h3_cm[-k_end:])) if np.any(~np.isnan(h3_cm[-k_end:])) else b3
    total_loss_ml = a1 * (b1 - e1) + a2 * (b2 - e2) + a3 * (b3 - e3)

    return {
        "w1_max_drawdown_cm": round(w1_dd, 4),
        "w2_max_drawdown_cm": round(w2_dd, 4),
        "w3_max_drawdown_cm": round(w3_dd, 4),
        "w1_slope_cm_s": round(w1_slope, 5),
        "w2_slope_cm_s": round(w2_slope, 5),
        "w3_slope_cm_s": round(w3_slope, 5),
        "w1_minus_w2_cm": round(w1_minus_w2, 4),
        "w2_minus_w3_cm": round(w2_minus_w3, 4),
        "w2_response_lag_s": round(w2_lag, 2),
        "w3_response_lag_s": round(w3_lag, 2),
        "w2_over_w1_ratio": round(w2_over_w1, 4),
        "w3_over_w2_ratio": round(w3_over_w2, 4),
        "recovery_rate_w1_cm_s": round(rec_w1, 5),
        "model_residual_rmse_cm": round(res_rmse, 4),
        "w1_residual_mean_cm": round(float(np.nanmean(r1)) if np.any(~np.isnan(r1)) else 0.0, 4),
        "w2_residual_mean_cm": round(float(np.nanmean(r2)) if np.any(~np.isnan(r2)) else 0.0, 4),
        "w3_residual_mean_cm": round(float(np.nanmean(r3)) if np.any(~np.isnan(r3)) else 0.0, 4),
        "total_storage_loss_ml": round(float(total_loss_ml), 2),
    }


def features_dict_to_vector(feat: Dict[str, float]) -> np.ndarray:
    return np.array([float(feat.get(k, 0.0)) for k in FEATURE_NAMES], dtype=float)
