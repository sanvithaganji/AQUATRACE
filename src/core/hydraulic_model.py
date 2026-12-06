"""
Three-Chamber Coupled Hydraulic Model (Linear Conductance ODEs).

Physical layout:
    W1 (local/extract) <--G12--> W2 (observation) <--G23--> W3 (reference/drain)
    No direct W1 <-> W3 path. No automatic recharge during a run.

Units:
    - Levels h_i: cm
    - Areas A_i: cm^2
    - Conductances G12, G23: cm^2/s  (so Q_ij = G_ij * (h_i - h_j) is in cm^3/s = mL/s)
    - Withdrawals Q_L, Q_B: mL/s (>= 0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple, List, Dict, Any, Union
import numpy as np
from scipy.integrate import solve_ivp


FlowFunc = Union[float, Callable[[float], float]]


def _as_callable(q: FlowFunc) -> Callable[[float], float]:
    if callable(q):
        return lambda t: max(0.0, float(q(t)))
    val = max(0.0, float(q))
    return lambda t: val


def linear_rhs(
    t: float,
    h: Sequence[float],
    areas_cm2: Tuple[float, float, float],
    g12_cm2_s: float,
    g23_cm2_s: float,
    q_local: Callable[[float], float],
    q_background: Callable[[float], float],
) -> List[float]:
    """
    Right-hand side of the 3-chamber linear hydraulic ODE:
        A1 * dh1/dt = -Q12 - Q_L
        A2 * dh2/dt =  Q12 - Q23
        A3 * dh3/dt =  Q23 - Q_B
    where Q12 = G12 * (h1 - h2) and Q23 = G23 * (h2 - h3).
    """
    h1, h2, h3 = float(h[0]), float(h[1]), float(h[2])
    a1, a2, a3 = areas_cm2
    q12 = g12_cm2_s * (h1 - h2)
    q23 = g23_cm2_s * (h2 - h3)
    ql = max(0.0, float(q_local(t)))
    qb = max(0.0, float(q_background(t)))
    return [
        (-q12 - ql) / a1,
        (q12 - q23) / a2,
        (q23 - qb) / a3,
    ]


@dataclass
class SimulationTruth:
    time_s: np.ndarray
    h1_cm: np.ndarray
    h2_cm: np.ndarray
    h3_cm: np.ndarray
    q_local_ml_s: np.ndarray
    q_background_ml_s: np.ndarray
    w1_collected_ml: float
    w3_collected_ml: float
    areas_cm2: Tuple[float, float, float]
    g12_cm2_s: float
    g23_cm2_s: float
    conservation_diagnostics: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    boundary_violation: bool = False

    @property
    def levels_cm(self) -> np.ndarray:
        """Shape (N, 3) array of [h1, h2, h3]."""
        return np.column_stack([self.h1_cm, self.h2_cm, self.h3_cm])


def solve_three_chamber_ode(
    areas_cm2: Tuple[float, float, float],
    g12_cm2_s: float,
    g23_cm2_s: float,
    h0_cm: Tuple[float, float, float],
    q_local_ml_s: FlowFunc = 0.0,
    q_background_ml_s: FlowFunc = 0.0,
    time_s: Optional[np.ndarray] = None,
    duration_s: float = 300.0,
    sample_dt_s: float = 1.0,
    min_level_cm: float = 0.0,
    max_level_cm: float = 35.0,
) -> SimulationTruth:
    """
    Integrate the 3-chamber linear hydraulic system over `time_s` (or [0, duration_s]).
    Checks mass conservation and flags any physical boundary violations without
    silently clamping levels while pretending full pump flow continued.
    """
    a1, a2, a3 = (float(areas_cm2[0]), float(areas_cm2[1]), float(areas_cm2[2]))
    if a1 <= 0 or a2 <= 0 or a3 <= 0:
        raise ValueError(f"Chamber areas must be positive, got {areas_cm2}")
    if g12_cm2_s < 0 or g23_cm2_s < 0:
        raise ValueError(f"Conductances must be non-negative, got G12={g12_cm2_s}, G23={g23_cm2_s}")

    if time_s is None:
        if duration_s <= 0 or sample_dt_s <= 0:
            raise ValueError("duration_s and sample_dt_s must be positive")
        n_steps = int(round(duration_s / sample_dt_s)) + 1
        t_eval = np.linspace(0.0, duration_s, n_steps)
    else:
        t_eval = np.asarray(time_s, dtype=float)
        if t_eval.ndim != 1 or len(t_eval) < 2:
            raise ValueError("time_s must be a 1D array with at least 2 timestamps")
        if np.any(np.diff(t_eval) <= 0):
            raise ValueError("time_s must be strictly increasing")

    ql_fn = _as_callable(q_local_ml_s)
    qb_fn = _as_callable(q_background_ml_s)

    h0 = [float(h0_cm[0]), float(h0_cm[1]), float(h0_cm[2])]
    t_span = (float(t_eval[0]), float(t_eval[-1]))

    # Integrate on a dense internal grid if needed for accurate flow integration
    sol = solve_ivp(
        fun=lambda t, y: linear_rhs(t, y, (a1, a2, a3), g12_cm2_s, g23_cm2_s, ql_fn, qb_fn),
        t_span=t_span,
        y0=h0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
        max_step=min(0.5, float(np.min(np.diff(t_eval)))),
    )

    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    h1 = sol.y[0]
    h2 = sol.y[1]
    h3 = sol.y[2]

    # Evaluate exact withdrawal rates on a fine grid for accurate integral
    t_fine = np.linspace(t_span[0], t_span[1], max(len(t_eval) * 5, 501))
    ql_fine = np.array([ql_fn(float(t)) for t in t_fine], dtype=float)
    qb_fine = np.array([qb_fn(float(t)) for t in t_fine], dtype=float)

    ql_eval = np.array([ql_fn(float(t)) for t in t_eval], dtype=float)
    qb_eval = np.array([qb_fn(float(t)) for t in t_eval], dtype=float)

    w1_collected_ml = float(np.trapezoid(ql_fine, t_fine) if hasattr(np, "trapezoid") else np.trapz(ql_fine, t_fine))
    w3_collected_ml = float(np.trapezoid(qb_fine, t_fine) if hasattr(np, "trapezoid") else np.trapz(qb_fine, t_fine))

    initial_vol = a1 * h1[0] + a2 * h2[0] + a3 * h3[0]
    final_vol = a1 * h1[-1] + a2 * h2[-1] + a3 * h3[-1]
    storage_loss = float(initial_vol - final_vol)
    total_withdrawn = w1_collected_ml + w3_collected_ml
    mass_error_ml = float(storage_loss - total_withdrawn)

    warnings: List[str] = []
    boundary_violation = False
    for name, arr in (("W1", h1), ("W2", h2), ("W3", h3)):
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        if min_v <= min_level_cm:
            boundary_violation = True
            warnings.append(f"{name} reached or fell below minimum level ({min_v:.3f} <= {min_level_cm:.3f} cm)")
        if max_v > max_level_cm:
            boundary_violation = True
            warnings.append(f"{name} exceeded maximum level ({max_v:.3f} > {max_level_cm:.3f} cm)")

    diagnostics = {
        "initial_volume_ml": float(initial_vol),
        "final_volume_ml": float(final_vol),
        "storage_loss_ml": storage_loss,
        "w1_withdrawn_ml": w1_collected_ml,
        "w3_withdrawn_ml": w3_collected_ml,
        "total_withdrawn_ml": float(total_withdrawn),
        "mass_balance_error_ml": mass_error_ml,
        "rel_error": abs(mass_error_ml) / max(1.0, initial_vol),
    }

    return SimulationTruth(
        time_s=t_eval,
        h1_cm=h1,
        h2_cm=h2,
        h3_cm=h3,
        q_local_ml_s=ql_eval,
        q_background_ml_s=qb_eval,
        w1_collected_ml=w1_collected_ml,
        w3_collected_ml=w3_collected_ml,
        areas_cm2=(a1, a2, a3),
        g12_cm2_s=float(g12_cm2_s),
        g23_cm2_s=float(g23_cm2_s),
        conservation_diagnostics=diagnostics,
        warnings=warnings,
        boundary_violation=boundary_violation,
    )
