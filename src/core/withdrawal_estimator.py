"""
Phase 9: Hydraulic Mass-Balance Withdrawal Volume Estimator.

W1 mass-balance equation:
    V_L = A1 * [h1(t0) - h1(t1)] + integral_{t0}^{t1} G12 * [h2(t) - h1(t)] dt

W3 mass-balance equation:
    V_B = A3 * [h3(t0) - h3(t1)] + integral_{t0}^{t1} G23 * [h2(t) - h3(t)] dt

Whole-system check:
    V_total = sum_{i=1}^3 A_i * [h_i(t0) - h_i(t1)]
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import SensorHealthReport, SiteCalibration


@dataclass
class VolumeEstimate:
    w1_volume_ml: float
    w3_volume_ml: float
    total_storage_loss_ml: float
    w1_uncertainty_ml: float
    reliability_status: str  # reliable | provisional | diagnostic_failure | unavailable
    flags: List[str]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def estimate_withdrawal_volumes(
    time_s: np.ndarray,
    h1_cm: np.ndarray,
    h2_cm: np.ndarray,
    h3_cm: np.ndarray,
    calibration: Optional[SiteCalibration],
    health: Optional[SensorHealthReport] = None,
    areas_cm2: Tuple[float, float, float] = (150.0, 150.0, 150.0),
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    noise_std_cm: float = 0.12,
) -> VolumeEstimate:
    """
    Estimate W1 local withdrawal volume, W3 background drain volume,
    and whole-system storage loss over [start_idx, end_idx].
    """
    n = len(time_s)
    if end_idx is None:
        end_idx = n - 1
    if n < 6 or end_idx <= start_idx + 2:
        return VolumeEstimate(
            w1_volume_ml=0.0,
            w3_volume_ml=0.0,
            total_storage_loss_ml=0.0,
            w1_uncertainty_ml=0.0,
            reliability_status="unavailable",
            flags=["INSUFFICIENT_SAMPLES"],
            details={},
        )

    flags: List[str] = []
    if health is not None and not health.usable_for_volume_estimate:
        flags.append("SENSOR_NOT_USABLE_FOR_VOLUME")
    if calibration is None:
        flags.append("NO_SITE_CALIBRATION_USING_DEFAULTS")
    elif not calibration.identifiable:
        flags.append("CALIBRATION_NOT_IDENTIFIABLE")

    a1, a2, a3 = calibration.area_cm2 if calibration else areas_cm2
    g12 = calibration.g12_cm2_s if calibration else 12.0
    g23 = calibration.g23_cm2_s if calibration else 7.0

    t = time_s[start_idx : end_idx + 1]
    s1 = h1_cm[start_idx : end_idx + 1]
    s2 = h2_cm[start_idx : end_idx + 1]
    s3 = h3_cm[start_idx : end_idx + 1]

    # Use short median endpoints to suppress ultrasonic jitter at t0 and t1
    k_end = min(5, max(2, len(t) // 10))
    h1_0 = float(np.nanmedian(s1[:k_end]))
    h1_1 = float(np.nanmedian(s1[-k_end:]))
    h2_0 = float(np.nanmedian(s2[:k_end]))
    h2_1 = float(np.nanmedian(s2[-k_end:]))
    h3_0 = float(np.nanmedian(s3[:k_end]))
    h3_1 = float(np.nanmedian(s3[-k_end:]))

    if any(np.isnan(v) for v in (h1_0, h1_1, h2_0, h2_1, h3_0, h3_1)):
        return VolumeEstimate(
            w1_volume_ml=0.0,
            w3_volume_ml=0.0,
            total_storage_loss_ml=0.0,
            w1_uncertainty_ml=0.0,
            reliability_status="unavailable",
            flags=flags + ["MISSING_ENDPOINT_LEVELS"],
            details={},
        )

    # Valid mask for integrals
    m12 = (~np.isnan(s1)) & (~np.isnan(s2))
    m23 = (~np.isnan(s2)) & (~np.isnan(s3))
    if np.sum(m12) < 3 or np.sum(m23) < 3:
        return VolumeEstimate(
            w1_volume_ml=0.0,
            w3_volume_ml=0.0,
            total_storage_loss_ml=0.0,
            w1_uncertainty_ml=0.0,
            reliability_status="unavailable",
            flags=flags + ["INSUFFICIENT_VALID_OVERLAP"],
            details={},
        )

    inflow_2_to_1 = _trapz(g12 * (s2[m12] - s1[m12]), t[m12])
    inflow_2_to_3 = _trapz(g23 * (s2[m23] - s3[m23]), t[m23])

    v_w1 = a1 * (h1_0 - h1_1) + inflow_2_to_1
    v_w3 = a3 * (h3_0 - h3_1) + inflow_2_to_3
    total_loss = a1 * (h1_0 - h1_1) + a2 * (h2_0 - h2_1) + a3 * (h3_0 - h3_1)

    # Uncertainty propagation: endpoint level noise + 10% G12 uncertainty
    dur = max(1.0, float(t[-1] - t[0]))
    sigma_end = a1 * np.sqrt(2.0 / k_end) * noise_std_cm
    sigma_int = 0.10 * abs(inflow_2_to_1) + g12 * noise_std_cm * np.sqrt(dur)
    unc_w1 = float(np.sqrt(sigma_end ** 2 + sigma_int ** 2))

    # Surface negative/unphysical estimates as diagnostic failure (never clamp fake zero)
    if v_w1 < -max(35.0, 2.0 * unc_w1):
        status = "diagnostic_failure"
        flags.append("NEGATIVE_W1_ESTIMATE")
    elif flags:
        status = "provisional"
    else:
        status = "reliable"

    return VolumeEstimate(
        w1_volume_ml=round(float(v_w1), 2),
        w3_volume_ml=round(float(v_w3), 2),
        total_storage_loss_ml=round(float(total_loss), 2),
        w1_uncertainty_ml=round(unc_w1, 2),
        reliability_status=status,
        flags=flags,
        details={
            "w1_local_storage_drop_ml": round(a1 * (h1_0 - h1_1), 2),
            "inflow_w2_to_w1_ml": round(inflow_2_to_1, 2),
            "w3_local_storage_drop_ml": round(a3 * (h3_0 - h3_1), 2),
            "inflow_w2_to_w3_ml": round(inflow_2_to_3, 2),
            "duration_s": round(dur, 2),
        },
    )
