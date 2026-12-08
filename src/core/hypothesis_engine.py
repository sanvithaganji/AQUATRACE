"""
Phase 8: Competing Hydraulic Hypotheses Engine (H0 / H1 / H2 / H3 / H4 / UNK).

Compares:
  - H0: Normal / no unexplained withdrawal (Q_L = 0, Q_B = 0)
  - H1: Local W1 withdrawal (Q_L > 0, Q_B = 0)
  - H2: Background W3 withdrawal (Q_L = 0, Q_B > 0)
  - H3: Mixed W1 + W3 withdrawal (Q_L > 0, Q_B > 0)
  - H4: Sensor-fault explanation (from SensorHealthReport)
  - UNK: Indeterminate / unresolved

Strictly separates hydraulic conclusion from cause verification.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.optimize import minimize_scalar, minimize

from src.core.hydraulic_model import solve_three_chamber_ode
from src.core.schemas import HypothesisResult, SensorHealthReport, SiteCalibration
from src.simulation.three_chamber_sim import make_pulse_flow


def _estimate_window(
    time_s: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    h3: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate active disturbance window [t_start, t_end] from observed drops
    without inspecting pump commands or truth labels.
    """
    n = len(time_s)
    k0 = min(6, max(3, n // 15))
    b1 = float(np.nanmedian(h1[:k0]))
    b2 = float(np.nanmedian(h2[:k0]))
    b3 = float(np.nanmedian(h3[:k0]))

    drop = np.maximum(
        np.nan_to_num(b1 - h1, nan=0.0),
        np.maximum(np.nan_to_num(b2 - h2, nan=0.0), np.nan_to_num(b3 - h3, nan=0.0)),
    )
    max_d = float(np.max(drop))
    if max_d < 0.35:
        return float(time_s[0]), float(time_s[-1])

    # Onset: first time drop exceeds 15% of max_drop (or 0.25 cm)
    on_thresh = max(0.25, 0.15 * max_d)
    idx_start = 0
    for i in range(n):
        if drop[i] >= on_thresh:
            idx_start = max(0, i - 1)
            break

    # End: time when max_drop reaches 92% of its peak and stops growing
    idx_peak = int(np.argmax(drop))
    # Refine end as last point before peak where slope is still falling
    idx_end = max(idx_start + 3, idx_peak)
    return float(time_s[idx_start]), float(time_s[idx_end])


def _fit_rmse(
    time_s: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    h3: np.ndarray,
    h0: Tuple[float, float, float],
    areas: Tuple[float, float, float],
    g12: float,
    g23: float,
    ql_fn,
    qb_fn,
) -> float:
    sim = solve_three_chamber_ode(
        areas_cm2=areas,
        g12_cm2_s=g12,
        g23_cm2_s=g23,
        h0_cm=h0,
        q_local_ml_s=ql_fn,
        q_background_ml_s=qb_fn,
        time_s=time_s,
    )
    errs = []
    for obs, pred in ((h1, sim.h1_cm), (h2, sim.h2_cm), (h3, sim.h3_cm)):
        m = ~np.isnan(obs)
        if np.any(m):
            errs.append(obs[m] - pred[m])
    all_e = np.concatenate(errs)
    return float(np.sqrt(np.mean(all_e ** 2)))


def evaluate_hypotheses(
    run_id: str,
    time_s: np.ndarray,
    h1_cm: np.ndarray,
    h2_cm: np.ndarray,
    h3_cm: np.ndarray,
    health: SensorHealthReport,
    calibration: Optional[SiteCalibration] = None,
    areas_cm2: Tuple[float, float, float] = (150.0, 150.0, 150.0),
    noise_floor_cm: float = 0.22,
    model_version: str = "hydraulic-v1",
) -> HypothesisResult:
    """
    Evaluate competing hydraulic hypotheses H0, H1, H2, H3, H4, UNK
    purely from cleaned water levels, sensor health, and site calibration.
    """
    cal_id = calibration.calibration_id if calibration else None
    g12 = calibration.g12_cm2_s if calibration else 12.0
    g23 = calibration.g23_cm2_s if calibration else 7.0
    areas = calibration.area_cm2 if calibration else areas_cm2

    # 1. Sensor health gate (H4)
    us_states = [
        health.validity.get("w1_ultrasonic", "not_available"),
        health.validity.get("w2_ultrasonic", "not_available"),
        health.validity.get("w3_ultrasonic", "not_available"),
    ]
    if (not health.usable_for_hydraulic_fit) or ("W1_LEVEL_DISAGREEMENT" in health.flags) or any(
        s == "suspect" for s in us_states
    ):
        return HypothesisResult(
            run_id=run_id,
            hydraulic_class="sensor_suspect",
            decision_status="provisional",
            hypotheses=[{"id": "H4", "fit_score": 0.9, "rank": 1, "rmse_cm": None}],
            confidence_kind="relative_fit_not_probability",
            cause_verification="unavailable",
            sensor_quality="suspect",
            calibration_id=cal_id,
            model_version=model_version,
            reason_codes=list(health.flags) or ["SENSOR_QUALITY_DEGRADED"],
            recommended_evidence="verify_w1_optical_and_manual_ruler",
        )

    n = len(time_s)
    k0 = min(6, max(3, n // 15))
    h0 = (
        float(np.nanmedian(h1_cm[:k0])),
        float(np.nanmedian(h2_cm[:k0])),
        float(np.nanmedian(h3_cm[:k0])),
    )
    t_start, t_end = _estimate_window(time_s, h1_cm, h2_cm, h3_cm)

    # H0: No withdrawal
    rmse_h0 = _fit_rmse(time_s, h1_cm, h2_cm, h3_cm, h0, areas, g12, g23, 0.0, 0.0)

    # H1: Local W1 withdrawal only
    def obj_h1(q: float) -> float:
        return _fit_rmse(
            time_s, h1_cm, h2_cm, h3_cm, h0, areas, g12, g23,
            make_pulse_flow(t_start, t_end, q, ramp_s=0.5), 0.0
        )
    res_h1 = minimize_scalar(obj_h1, bounds=(0.0, 60.0), method="bounded", options={"xatol": 0.25, "maxiter": 25})
    ql_h1 = float(res_h1.x)
    rmse_h1 = float(res_h1.fun)

    # H2: Background W3 withdrawal only
    def obj_h2(q: float) -> float:
        return _fit_rmse(
            time_s, h1_cm, h2_cm, h3_cm, h0, areas, g12, g23,
            0.0, make_pulse_flow(t_start, t_end, q, ramp_s=0.5)
        )
    res_h2 = minimize_scalar(obj_h2, bounds=(0.0, 60.0), method="bounded", options={"xatol": 0.25, "maxiter": 25})
    qb_h2 = float(res_h2.x)
    rmse_h2 = float(res_h2.fun)

    # H3: Mixed W1 + W3
    def obj_h3(qp: np.ndarray) -> float:
        return _fit_rmse(
            time_s, h1_cm, h2_cm, h3_cm, h0, areas, g12, g23,
            make_pulse_flow(t_start, t_end, float(qp[0]), ramp_s=0.5),
            make_pulse_flow(t_start, t_end, float(qp[1]), ramp_s=0.5),
        )
    res_h3 = minimize(
        obj_h3,
        x0=np.array([max(1.0, ql_h1 * 0.5), max(1.0, qb_h2 * 0.5)]),
        bounds=[(0.0, 60.0), (0.0, 60.0)],
        method="L-BFGS-B",
        options={"maxiter": 25, "ftol": 1e-4},
    )
    ql_h3, qb_h3 = float(res_h3.x[0]), float(res_h3.x[1])
    rmse_h3 = float(res_h3.fun)

    # Complexity-penalized objective (prevents H3 from trivially beating H1/H2)
    pen_h0 = rmse_h0
    pen_h1 = rmse_h1 + 0.04
    pen_h2 = rmse_h2 + 0.04
    pen_h3 = rmse_h3 + 0.12

    raw_items = [
        ("H0", pen_h0, rmse_h0, 0.0, 0.0),
        ("H1", pen_h1, rmse_h1, ql_h1, 0.0),
        ("H2", pen_h2, rmse_h2, 0.0, qb_h2),
        ("H3", pen_h3, rmse_h3, ql_h3, qb_h3),
    ]
    raw_items.sort(key=lambda x: x[1])

    # Relative fit score (softmax over negative penalized RMSE; NOT a probability)
    pens = np.array([x[1] for x in raw_items], dtype=float)
    exp_s = np.exp(-6.0 * (pens - np.min(pens)))
    rel_scores = exp_s / np.sum(exp_s)

    hypotheses = [
        {
            "id": item[0],
            "fit_score": round(float(rel_scores[idx]), 4),
            "rank": idx + 1,
            "rmse_cm": round(item[2], 4),
            "estimated_ql_ml_s": round(item[3], 2),
            "estimated_qb_ml_s": round(item[4], 2),
        }
        for idx, item in enumerate(raw_items)
    ]

    best_id = raw_items[0][0]
    best_rmse = raw_items[0][2]
    second_pen = raw_items[1][1]
    margin = second_pen - raw_items[0][1]

    reason_codes: List[str] = []
    # Check calibration mismatch / outside-model disturbance
    if best_rmse > max(0.65, 3.0 * noise_floor_cm):
        hydraulic_class = "indeterminate"
        reason_codes.append("HIGH_MODEL_RESIDUAL_POSSIBLE_VALVE_SHIFT")
        rec_ev = "check_valve_configuration_and_recalibrate"
    elif rmse_h0 <= max(0.28, 1.3 * noise_floor_cm):
        hydraulic_class = "normal"
        reason_codes.append("WITHIN_NO_WITHDRAWAL_BASELINE")
        rec_ev = None
    elif margin < 0.03 and best_id in ("H1", "H2", "H3"):
        hydraulic_class = "indeterminate"
        reason_codes.append("HYPOTHESES_TOO_CLOSE")
        rec_ev = "collect_independent_discharge_or_current"
    elif best_id == "H1":
        hydraulic_class = "probable_local_withdrawal"
        reason_codes.extend(["W1_LEADS", "H1_FITS_BEST"])
        rec_ev = "verify_w1_optical_and_outlet_discharge"
    elif best_id == "H2":
        hydraulic_class = "probable_background_withdrawal"
        reason_codes.extend(["W3_LEADS", "H2_FITS_BEST"])
        rec_ev = "verify_w3_boundary_drain"
    elif best_id == "H3":
        hydraulic_class = "probable_mixed"
        reason_codes.extend(["BOTH_W1_W3_ACTIVE", "H3_FITS_BEST"])
        rec_ev = "measure_both_w1_and_w3_volumes"
    else:
        hydraulic_class = "normal"
        reason_codes.append("H0_FITS_BEST")
        rec_ev = None

    return HypothesisResult(
        run_id=run_id,
        hydraulic_class=hydraulic_class,
        decision_status="provisional",
        hypotheses=hypotheses,
        confidence_kind="relative_fit_not_probability",
        cause_verification="unverified",
        sensor_quality="usable",
        calibration_id=cal_id,
        model_version=model_version,
        reason_codes=reason_codes,
        recommended_evidence=rec_ev,
    )
