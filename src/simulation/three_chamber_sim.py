"""
Ground-Truth Three-Chamber Numerical Simulator.
Exposes `simulate_run` and pulse/step flow schedule builders.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple
import numpy as np

from src.core.hydraulic_model import (
    FlowFunc,
    SimulationTruth,
    solve_three_chamber_ode,
)


def make_pulse_flow(
    start_s: float,
    end_s: float,
    rate_ml_s: float,
    ramp_s: float = 0.0,
) -> Callable[[float], float]:
    """
    Create a smooth (or step when ramp_s == 0) non-negative withdrawal schedule.
    """
    if end_s < start_s:
        raise ValueError(f"end_s ({end_s}) must be >= start_s ({start_s})")
    rate = max(0.0, float(rate_ml_s))
    if rate == 0.0 or end_s == start_s:
        return lambda t: 0.0

    def _q(t: float) -> float:
        if t < start_s or t > end_s:
            return 0.0
        if ramp_s > 0.0:
            if t < start_s + ramp_s:
                return rate * (t - start_s) / ramp_s
            if t > end_s - ramp_s:
                return rate * (end_s - t) / ramp_s
        return rate

    return _q


def simulate_run(
    areas_cm2: Tuple[float, float, float] = (150.0, 150.0, 150.0),
    g12_cm2_s: float = 12.0,
    g23_cm2_s: float = 7.0,
    h0_cm: Tuple[float, float, float] = (20.0, 20.0, 20.0),
    q_local_ml_s: FlowFunc = 0.0,
    q_background_ml_s: FlowFunc = 0.0,
    duration_s: float = 300.0,
    sample_dt_s: float = 1.0,
    time_s: Optional[np.ndarray] = None,
    min_level_cm: float = 0.0,
    max_level_cm: float = 35.0,
) -> SimulationTruth:
    """
    Run a three-chamber ground-truth hydraulic simulation.
    Does NOT add sensor noise (see `src/simulation/virtual_sensors.py`).
    """
    return solve_three_chamber_ode(
        areas_cm2=areas_cm2,
        g12_cm2_s=g12_cm2_s,
        g23_cm2_s=g23_cm2_s,
        h0_cm=h0_cm,
        q_local_ml_s=q_local_ml_s,
        q_background_ml_s=q_background_ml_s,
        time_s=time_s,
        duration_s=duration_s,
        sample_dt_s=sample_dt_s,
        min_level_cm=min_level_cm,
        max_level_cm=max_level_cm,
    )
