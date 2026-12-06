"""
Phase 5: Site-Specific System Identification (G12, G23 Calibration).

Fits inter-chamber conductances G12 and G23 > 0 from controlled calibration
runs where chamber areas and calibration withdrawal schedules are known,
checks Jacobian identifiability, and validates on held-out runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
from scipy.optimize import least_squares

from src.core.hydraulic_model import FlowFunc, solve_three_chamber_ode
from src.core.schemas import SiteCalibration


@dataclass
class CalibrationRunData:
    run_id: str
    time_s: np.ndarray
    h1_obs_cm: np.ndarray
    h2_obs_cm: np.ndarray
    h3_obs_cm: np.ndarray
    areas_cm2: Tuple[float, float, float]
    q_local_ml_s: FlowFunc = 0.0
    q_background_ml_s: FlowFunc = 0.0
    h0_cm: Optional[Tuple[float, float, float]] = None


def _estimate_h0(run: CalibrationRunData) -> Tuple[float, float, float]:
    if run.h0_cm is not None:
        return run.h0_cm
    k = min(5, len(run.time_s))
    return (
        float(np.nanmedian(run.h1_obs_cm[:k])),
        float(np.nanmedian(run.h2_obs_cm[:k])),
        float(np.nanmedian(run.h3_obs_cm[:k])),
    )


def _eval_residuals_for_runs(
    params_log: np.ndarray,
    runs: Sequence[CalibrationRunData],
) -> np.ndarray:
    g12 = float(np.exp(params_log[0]))
    g23 = float(np.exp(params_log[1]))
    res_list: List[np.ndarray] = []
    for run in runs:
        h0 = _estimate_h0(run)
        sim = solve_three_chamber_ode(
            areas_cm2=run.areas_cm2,
            g12_cm2_s=g12,
            g23_cm2_s=g23,
            h0_cm=h0,
            q_local_ml_s=run.q_local_ml_s,
            q_background_ml_s=run.q_background_ml_s,
            time_s=run.time_s,
        )
        for obs, pred in ((run.h1_obs_cm, sim.h1_cm), (run.h2_obs_cm, sim.h2_cm), (run.h3_obs_cm, sim.h3_cm)):
            mask = ~np.isnan(obs)
            if np.any(mask):
                res_list.append(obs[mask] - pred[mask])
    if not res_list:
        raise ValueError("No valid observations in calibration runs")
    return np.concatenate(res_list)


def calibrate_site_conductances(
    calibration_runs: Sequence[CalibrationRunData],
    validation_runs: Sequence[CalibrationRunData] = (),
    calibration_id: str = "CAL-SIM-A-001",
    configuration_id: str = "VALVE-A",
    source: str = "synthetic",
    bounds_cm2_s: Tuple[float, float] = (0.05, 100.0),
) -> SiteCalibration:
    """
    Fit G12 and G23 using multi-start bounded nonlinear least squares in log-space.
    Evaluates Jacobian singular values for identifiability and held-out RMSE.
    """
    if not calibration_runs:
        raise ValueError("At least one calibration run is required")

    low_log = np.log(bounds_cm2_s[0])
    high_log = np.log(bounds_cm2_s[1])

    initial_guesses = [
        np.log([10.0, 6.0]),
        np.log([3.0, 2.0]),
        np.log([18.0, 12.0]),
    ]

    best_result = None
    spread_solutions: List[Tuple[float, float]] = []

    for x0 in initial_guesses:
        x0_clipped = np.clip(x0, low_log + 0.05, high_log - 0.05)
        res = least_squares(
            _eval_residuals_for_runs,
            x0=x0_clipped,
            args=(calibration_runs,),
            bounds=([low_log, low_log], [high_log, high_log]),
            method="trf",
            ftol=1e-6,
            xtol=1e-6,
            max_nfev=80,
        )
        g_pair = (float(np.exp(res.x[0])), float(np.exp(res.x[1])))
        spread_solutions.append(g_pair)
        if best_result is None or res.cost < best_result.cost:
            best_result = res

    assert best_result is not None
    g12_hat = float(np.exp(best_result.x[0]))
    g23_hat = float(np.exp(best_result.x[1]))
    train_rmse = float(np.sqrt(np.mean(best_result.fun ** 2)))

    # Identifiability diagnostics from Jacobian singular values and multi-start consistency
    svals = np.linalg.svd(best_result.jac, compute_uv=False)
    cond_number = float(svals[0] / max(svals[-1], 1e-12)) if len(svals) >= 2 else float("inf")
    g12_spread = max(p[0] for p in spread_solutions) - min(p[0] for p in spread_solutions)
    g23_spread = max(p[1] for p in spread_solutions) - min(p[1] for p in spread_solutions)

    identifiable = bool(
        np.isfinite(cond_number)
        and cond_number < 200.0
        and float(svals[-1]) > 0.5
        and g12_spread < max(1.5, 0.25 * g12_hat)
        and g23_spread < max(1.5, 0.25 * g23_hat)
    )

    val_rmse: Optional[float] = None
    if validation_runs:
        val_res = _eval_residuals_for_runs(best_result.x, validation_runs)
        val_rmse = float(np.sqrt(np.mean(val_res ** 2)))

    return SiteCalibration(
        calibration_id=calibration_id,
        configuration_id=configuration_id,
        source=source,
        area_cm2=calibration_runs[0].areas_cm2,
        g12_cm2_s=round(g12_hat, 4),
        g23_cm2_s=round(g23_hat, 4),
        calibration_runs=[r.run_id for r in calibration_runs],
        validation_runs=[r.run_id for r in validation_runs],
        training_rmse_cm=round(train_rmse, 4),
        validation_rmse_cm=round(val_rmse, 4) if val_rmse is not None else None,
        identifiable=identifiable,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        diagnostics={
            "jacobian_singular_values": [round(float(s), 4) for s in svals],
            "condition_number": round(cond_number, 3),
            "multistart_g12_spread": round(g12_spread, 4),
            "multistart_g23_spread": round(g23_spread, 4),
        },
    )


def save_site_calibration(cal: SiteCalibration, path: str | Path = "models/site_parameters.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cal.to_dict(), f, indent=2)
    return p


def load_site_calibration(path: str | Path = "models/site_parameters.json") -> SiteCalibration:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    areas = d["area_cm2"]
    return SiteCalibration(
        calibration_id=d["calibration_id"],
        configuration_id=d["configuration_id"],
        source=d["source"],
        area_cm2=(float(areas["W1"]), float(areas["W2"]), float(areas["W3"])),
        g12_cm2_s=float(d["G12_cm2_s"]),
        g23_cm2_s=float(d["G23_cm2_s"]),
        calibration_runs=list(d.get("calibration_runs", [])),
        validation_runs=list(d.get("validation_runs", [])),
        training_rmse_cm=float(d["training_rmse_cm"]),
        validation_rmse_cm=d.get("validation_rmse_cm"),
        identifiable=bool(d["identifiable"]),
        created_at_utc=d["created_at_utc"],
        model_type=d.get("model_type", "linear_3_chamber"),
        diagnostics=d.get("diagnostics", {}),
    )
