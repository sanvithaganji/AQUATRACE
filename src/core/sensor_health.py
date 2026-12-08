"""
Phase 4: Multi-Sensor Preprocessing and Health Monitoring for AQUATRACE.

Reuses the Hampel MAD outlier logic from `src/ml/preprocessing.py` per sensor,
and adds three-chamber cross-sensor checks (stuck detection, W1 ultrasonic vs
optical disagreement, temperature speed-of-sound compensation, and health contracts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import SensorHealthReport, TelemetryFrame


def hampel_filter_1d(
    values: np.ndarray,
    k: int = 3,
    n_sigmas: float = 3.5,
    min_mad: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hampel filter (Median Absolute Deviation outlier detector).
    Preserves true drawdown slope while flagging isolated ultrasonic spikes.
    """
    n = len(values)
    filtered = values.astype(float).copy()
    spike_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        start = max(0, i - k)
        end = min(n, i + k + 1)
        win = values[start:end]
        valid = win[~np.isnan(win)]
        if len(valid) < 3:
            continue
        med = float(np.median(valid))
        mad = float(1.4826 * np.median(np.abs(valid - med)))
        thresh = n_sigmas * max(mad, min_mad)
        val = values[i]
        if not np.isnan(val) and abs(val - med) > thresh:
            spike_mask[i] = True
            filtered[i] = med
    return filtered, spike_mask


def compensate_ultrasonic_distance(
    distance_cm: float,
    air_temperature_c: Optional[float],
    ref_temp_c: float = 20.0,
) -> float:
    """
    Approximate speed-of-sound compensation: c(T) = 331.3 + 0.606 * T (m/s).
    Only applies if air_temperature_c is provided and plausible (-10 to 60 C).
    """
    if air_temperature_c is None or not (-10.0 <= air_temperature_c <= 60.0):
        return distance_cm
    c_ref = 331.3 + 0.606 * ref_temp_c
    c_actual = 331.3 + 0.606 * air_temperature_c
    return float(distance_cm * (c_actual / c_ref))


@dataclass
class ChannelGeometry:
    area_cm2: float = 150.0
    sensor_datum_cm: float = 33.0
    max_safe_level_cm: float = 30.0
    blind_zone_cm: float = 2.0
    max_jump_rate_cm_s: float = 3.0


def _check_channel(
    time_s: np.ndarray,
    raw_dist: np.ndarray,
    raw_valid_flags: np.ndarray,
    geom: ChannelGeometry,
    max_gap_samples: int = 3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = len(time_s)
    levels = np.full(n, np.nan, dtype=float)
    repaired = np.zeros(n, dtype=bool)
    flags: List[str] = []

    missing_count = 0
    blind_count = 0
    range_count = 0
    jump_count = 0

    for i in range(n):
        d = raw_dist[i]
        if np.isnan(d) or not raw_valid_flags[i]:
            missing_count += 1
            continue
        if d < geom.blind_zone_cm:
            blind_count += 1
            continue
        h = geom.sensor_datum_cm - d
        if h < -0.5 or h > geom.max_safe_level_cm + 5.0:
            range_count += 1
            continue
        levels[i] = h

    # Rate-of-change check relative to last valid point
    last_valid_idx: Optional[int] = None
    for i in range(n):
        if np.isnan(levels[i]):
            continue
        if last_valid_idx is not None:
            dt = max(0.1, float(time_s[i] - time_s[last_valid_idx]))
            rate = abs(levels[i] - levels[last_valid_idx]) / dt
            if rate > geom.max_jump_rate_cm_s:
                jump_count += 1
                levels[i] = np.nan
                continue
        last_valid_idx = i

    # Hampel spike removal
    filtered, spike_mask = hampel_filter_1d(levels, k=3, n_sigmas=3.5, min_mad=0.12)
    spike_count = int(np.sum(spike_mask))
    repaired |= spike_mask

    # Short gap linear interpolation (<= max_gap_samples)
    out = filtered.copy()
    i = 0
    long_gap_count = 0
    while i < n:
        if np.isnan(out[i]):
            j = i
            while j < n and np.isnan(out[j]):
                j += 1
            gap_len = j - i
            if gap_len <= max_gap_samples and i > 0 and j < n:
                x0, x1 = float(time_s[i - 1]), float(time_s[j])
                y0, y1 = float(out[i - 1]), float(out[j])
                for m in range(i, j):
                    alpha = (float(time_s[m]) - x0) / max(1e-6, x1 - x0)
                    out[m] = y0 + alpha * (y1 - y0)
                    repaired[m] = True
            else:
                long_gap_count += gap_len
            i = j
        else:
            i += 1

    valid_frac = float(np.mean(~np.isnan(out))) if n > 0 else 0.0
    repair_frac = float(np.mean(repaired)) if n > 0 else 0.0

    if missing_count > 0:
        flags.append("MISSING_ECHOES")
    if blind_count > 0:
        flags.append("BLIND_ZONE")
    if range_count > 0:
        flags.append("OUT_OF_RANGE")
    if spike_count > 0 or jump_count > 0:
        flags.append("SPIKES_DETECTED")
    if long_gap_count > 0:
        flags.append("LONG_GAP")

    return out, {
        "valid_frac": valid_frac,
        "repair_frac": repair_frac,
        "spike_count": spike_count + jump_count,
        "missing_count": missing_count,
        "long_gap_count": long_gap_count,
        "flags": flags,
    }


def evaluate_run_health(
    frames: List[TelemetryFrame],
    geometries: Optional[Dict[str, ChannelGeometry]] = None,
    apply_temp_compensation: bool = False,
    optical_float_offset_cm: float = 0.0,
    optical_agreement_tol_cm: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, SensorHealthReport]:
    """
    Process a sequence of `TelemetryFrame` objects into cleaned water levels
    (h1, h2, h3, h1_optical) and a `SensorHealthReport`.
    """
    if not frames:
        raise ValueError("Cannot evaluate health of empty frame list")

    geoms = geometries or {
        "W1": ChannelGeometry(),
        "W2": ChannelGeometry(),
        "W3": ChannelGeometry(),
    }

    n = len(frames)
    t0 = frames[0].elapsed_ms
    time_s = np.array([(f.elapsed_ms - t0) / 1000.0 for f in frames], dtype=float)

    d1 = np.full(n, np.nan, dtype=float)
    d2 = np.full(n, np.nan, dtype=float)
    d3 = np.full(n, np.nan, dtype=float)
    v1 = np.ones(n, dtype=bool)
    v2 = np.ones(n, dtype=bool)
    v3 = np.ones(n, dtype=bool)
    h1_opt = np.full(n, np.nan, dtype=float)

    for i, f in enumerate(frames):
        temp = f.air_temperature_c if apply_temp_compensation else None
        if f.w1_distance_cm is not None:
            d1[i] = compensate_ultrasonic_distance(f.w1_distance_cm, temp)
        if f.w2_distance_cm is not None:
            d2[i] = compensate_ultrasonic_distance(f.w2_distance_cm, temp)
        if f.w3_distance_cm is not None:
            d3[i] = compensate_ultrasonic_distance(f.w3_distance_cm, temp)
        v1[i] = f.sensor_valid.get("w1_ultrasonic", f.w1_distance_cm is not None)
        v2[i] = f.sensor_valid.get("w2_ultrasonic", f.w2_distance_cm is not None)
        v3[i] = f.sensor_valid.get("w3_ultrasonic", f.w3_distance_cm is not None)
        if f.w1_optical_level_cm is not None and f.sensor_valid.get("w1_optical", True):
            h1_opt[i] = f.w1_optical_level_cm - optical_float_offset_cm

    h1, m1 = _check_channel(time_s, d1, v1, geoms["W1"])
    h2, m2 = _check_channel(time_s, d2, v2, geoms["W2"])
    h3, m3 = _check_channel(time_s, d3, v3, geoms["W3"])

    flags: List[str] = []
    validity: Dict[str, str] = {}

    def _has_stuck_window(
        own: np.ndarray,
        neigh1: np.ndarray,
        neigh2: np.ndarray,
        win_len: int = 12,
    ) -> bool:
        n_pts = len(own)
        if n_pts < win_len:
            return False
        for idx_i in range(0, n_pts - win_len + 1):
            w = own[idx_i : idx_i + win_len]
            if np.any(np.isnan(w)):
                continue
            if float(np.ptp(w)) < 1e-6:
                n1 = neigh1[idx_i : idx_i + win_len]
                n2 = neigh2[idx_i : idx_i + win_len]
                n1_ptp = float(np.nanmax(n1) - np.nanmin(n1)) if np.sum(~np.isnan(n1)) >= 4 else 0.0
                n2_ptp = float(np.nanmax(n2) - np.nanmin(n2)) if np.sum(~np.isnan(n2)) >= 4 else 0.0
                if max(n1_ptp, n2_ptp) > 0.08:
                    return True
        return False


    # Determine per-channel status & stuck detection
    channels = [
        ("w1_ultrasonic", h1, m1, h2, h3),
        ("w2_ultrasonic", h2, m2, h1, h3),
        ("w3_ultrasonic", h3, m3, h1, h2),
    ]

    for cname, harr, meta, neigh_a, neigh_b in channels:
        if meta["valid_frac"] < 0.5 or np.sum(~np.isnan(harr)) < 3:
            validity[cname] = "invalid" if meta["missing_count"] < n else "not_available"
            flags.append(f"{cname.upper()}_UNAVAILABLE_OR_INVALID")
        elif _has_stuck_window(harr, neigh_a, neigh_b, win_len=12):
            validity[cname] = "suspect"
            flags.append(f"{cname.upper()}_STUCK")
        elif meta["long_gap_count"] >= 5:
            validity[cname] = "suspect"
            flags.append(f"{cname.upper()}_LONG_GAP")
        elif meta["repair_frac"] > 0.20 or meta["spike_count"] >= max(3, int(0.08 * n)):
            validity[cname] = "suspect"
            flags.append(f"{cname.upper()}_NOISY_OR_SPIKY")
        else:
            validity[cname] = "valid"

    # Optical check & W1 cross-check
    opt_valid_mask = ~np.isnan(h1_opt)
    if np.sum(opt_valid_mask) < max(3, int(0.3 * n)):
        validity["w1_optical"] = "not_available"
        flags.append("W1_OPTICAL_UNAVAILABLE")
    else:
        both_mask = opt_valid_mask & (~np.isnan(h1))
        if np.sum(both_mask) >= 5:
            diff = np.abs(h1[both_mask] - h1_opt[both_mask])
            med_diff = float(np.median(diff))
            p90_diff = float(np.percentile(diff, 90))
            if med_diff > optical_agreement_tol_cm or p90_diff > optical_agreement_tol_cm * 2.0:
                flags.append("W1_LEVEL_DISAGREEMENT")
                validity["w1_optical"] = "suspect"
                if validity["w1_ultrasonic"] == "valid":
                    validity["w1_ultrasonic"] = "suspect"
            else:
                validity["w1_optical"] = "valid"
        else:
            validity["w1_optical"] = "valid"

    # Pump current availability
    cur_vals = [f.pump_current_a for f in frames if f.pump_current_a is not None]
    if len(cur_vals) < max(3, int(0.3 * n)):
        validity["pump_current"] = "not_available"
    else:
        validity["pump_current"] = "valid"

    repair_fraction = float(np.mean([m1["repair_frac"], m2["repair_frac"], m3["repair_frac"]]))
    us_states = [validity["w1_ultrasonic"], validity["w2_ultrasonic"], validity["w3_ultrasonic"]]
    usable_fit = all(s in ("valid", "suspect") for s in us_states) and (
        sum(s == "valid" for s in us_states) >= 2
    )
    usable_vol = (validity["w1_ultrasonic"] == "valid") and (validity["w2_ultrasonic"] in ("valid", "suspect"))

    report = SensorHealthReport(
        run_id=frames[0].run_id,
        validity=validity,
        flags=sorted(set(flags)),
        repair_fraction=round(repair_fraction, 4),
        usable_for_hydraulic_fit=usable_fit,
        usable_for_volume_estimate=usable_vol,
    )
    return time_s, h1, h2, h3, h1_opt, report
