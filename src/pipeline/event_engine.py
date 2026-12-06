"""
Phase 6: Blind Hydraulic Event Segmentation Engine.

Detects disturbance windows from observed W1/W2/W3 water-level residuals
without inspecting `pump_commanded_on`, `scenario_truth`, or `actual_volume_ml`.
State lifecycle: IDLE -> CANDIDATE -> ACTIVE -> RECOVERY -> COMPLETE (or SENSOR_FAULT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from src.core.hydraulic_model import solve_three_chamber_ode
from src.core.schemas import SensorHealthReport, SiteCalibration


@dataclass
class DetectedEventWindow:
    start_idx: int
    end_idx: int
    start_s: float
    end_s: float
    peak_residual_cm: float
    state: str


def detect_hydraulic_events(
    time_s: np.ndarray,
    h1_cm: np.ndarray,
    h2_cm: np.ndarray,
    h3_cm: np.ndarray,
    health: Optional[SensorHealthReport] = None,
    calibration: Optional[SiteCalibration] = None,
    residual_thresh_cm: float = 0.45,
    min_persist_samples: int = 4,
) -> List[DetectedEventWindow]:
    """
    Segment disturbance events using no-withdrawal expected-level residuals.
    """
    n = len(time_s)
    if n < 10:
        return []

    if health is not None and not health.usable_for_hydraulic_fit:
        return [
            DetectedEventWindow(
                start_idx=0,
                end_idx=n - 1,
                start_s=float(time_s[0]),
                end_s=float(time_s[-1]),
                peak_residual_cm=0.0,
                state="SENSOR_FAULT",
            )
        ]

    k_base = min(6, max(3, n // 15))
    h0 = (
        float(np.nanmedian(h1_cm[:k_base])),
        float(np.nanmedian(h2_cm[:k_base])),
        float(np.nanmedian(h3_cm[:k_base])),
    )
    g12 = calibration.g12_cm2_s if calibration is not None else 12.0
    g23 = calibration.g23_cm2_s if calibration is not None else 7.0
    areas = calibration.area_cm2 if calibration is not None else (150.0, 150.0, 150.0)

    sim_h0 = solve_three_chamber_ode(
        areas_cm2=areas,
        g12_cm2_s=g12,
        g23_cm2_s=g23,
        h0_cm=h0,
        q_local_ml_s=0.0,
        q_background_ml_s=0.0,
        time_s=time_s,
    )

    # Positive drop below expected level
    drop1 = np.nan_to_num(sim_h0.h1_cm - h1_cm, nan=0.0)
    drop2 = np.nan_to_num(sim_h0.h2_cm - h2_cm, nan=0.0)
    drop3 = np.nan_to_num(sim_h0.h3_cm - h3_cm, nan=0.0)
    max_drop = np.maximum(drop1, np.maximum(drop2, drop3))

    # Rate of change of drop (active withdrawal vs post-withdrawal flat offset)
    d_drop = np.gradient(max_drop, time_s)

    state = "IDLE"
    cand_count = 0
    quiet_count = 0
    start_idx = 0
    peak_res = 0.0
    events: List[DetectedEventWindow] = []

    for i in range(n):
        above = max_drop[i] >= residual_thresh_cm
        active_falling = d_drop[i] > 0.01

        if state == "IDLE":
            if above:
                cand_count += 1
                if cand_count == 1:
                    start_idx = max(0, i - 2)
                if cand_count >= min_persist_samples:
                    state = "ACTIVE"
                    peak_res = float(max_drop[i])
                    quiet_count = 0
            else:
                cand_count = 0

        elif state == "ACTIVE":
            peak_res = max(peak_res, float(max_drop[i]))
            if not active_falling:
                quiet_count += 1
                if quiet_count >= 5:
                    state = "RECOVERY"
                    quiet_count = 0
            else:
                quiet_count = 0

        elif state == "RECOVERY":
            peak_res = max(peak_res, float(max_drop[i]))
            # Closed system stays at lower equalized level, so recovery completes
            # once slope settles near zero for several samples
            if abs(d_drop[i]) < 0.008:
                quiet_count += 1
                if quiet_count >= 6:
                    events.append(
                        DetectedEventWindow(
                            start_idx=start_idx,
                            end_idx=i,
                            start_s=float(time_s[start_idx]),
                            end_s=float(time_s[i]),
                            peak_residual_cm=round(peak_res, 4),
                            state="COMPLETE",
                        )
                    )
                    state = "IDLE"
                    cand_count = 0
                    quiet_count = 0
            else:
                quiet_count = 0

    if state in ("ACTIVE", "RECOVERY"):
        events.append(
            DetectedEventWindow(
                start_idx=start_idx,
                end_idx=n - 1,
                start_s=float(time_s[start_idx]),
                end_s=float(time_s[-1]),
                peak_residual_cm=round(peak_res, 4),
                state="COMPLETE",
            )
        )

    return events
