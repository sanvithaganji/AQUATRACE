"""
Fair Controlled Benchmark for AQUATRACE (Section 22.2).

Compares:
  - B0: Fixed drawdown threshold (water levels only)
  - B1: Isolation Forest (3-well hydraulic features only)
  - B2: Physics fixed G (VALVE-A calibration applied to all runs, including VALVE-B)
  - B3: Physics recalibrated G (uses legitimate configuration calibration)
  - B4: Full AQUATRACE (B3 + separate evidence verification)

Usage:
    python benchmark.py --source synthetic --config VALVE-A --seed 42
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from src.core.evidence_verification import verify_cause_with_evidence
from src.core.hypothesis_engine import evaluate_hypotheses
from src.core.schemas import SiteCalibration
from src.core.sensor_health import evaluate_run_health
from src.core.site_calibration import CalibrationRunData, calibrate_site_conductances
from src.core.withdrawal_estimator import estimate_withdrawal_volumes
from src.pipeline.fingerprint_features import extract_three_chamber_features
from src.pipeline.ml_baseline import ThreeChamberIFBaseline
from src.simulation.scenarios import generate_scenario_run
from src.simulation.three_chamber_sim import make_pulse_flow, simulate_run
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry


def _calibrate_config(config_id: str, g12: float, g23: float, seed: int) -> SiteCalibration:
    areas = (150.0, 150.0, 150.0)
    q1 = make_pulse_flow(20.0, 65.0, 16.0, ramp_s=1.0)
    t1 = simulate_run(areas_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
                      h0_cm=(21.0, 21.0, 21.0), q_local_ml_s=q1, duration_s=160.0)
    f1 = generate_virtual_telemetry(t1, VirtualSensorConfig(run_id=f"CAL-{config_id}-1"), seed=seed)
    ts1, h1_1, h2_1, h3_1, _, _ = evaluate_run_health(f1)

    q2 = make_pulse_flow(20.0, 65.0, 14.0, ramp_s=1.0)
    t2 = simulate_run(areas_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
                      h0_cm=(21.0, 21.0, 21.0), q_background_ml_s=q2, duration_s=160.0)
    f2 = generate_virtual_telemetry(t2, VirtualSensorConfig(run_id=f"CAL-{config_id}-2"), seed=seed + 1)
    ts2, h1_2, h2_2, h3_2, _, _ = evaluate_run_health(f2)

    return calibrate_site_conductances(
        calibration_runs=[
            CalibrationRunData(f"CAL-{config_id}-1", ts1, h1_1, h2_1, h3_1, areas, q_local_ml_s=q1),
            CalibrationRunData(f"CAL-{config_id}-2", ts2, h1_2, h2_2, h3_2, areas, q_background_ml_s=q2),
        ],
        calibration_id=f"CAL-SIM-{config_id}-001",
        configuration_id=config_id,
        source="synthetic",
    )


def run_benchmark(seed: int = 42, n_test_per_scenario: int = 4) -> Dict[str, Any]:
    cal_a = _calibrate_config("VALVE-A", 12.0, 7.0, seed=seed + 10)
    cal_b = _calibrate_config("VALVE-B", 4.2, 2.4, seed=seed + 20)

    # Fit Isolation Forest ONLY on normal training runs
    train_normal_feats: List[Dict[str, float]] = []
    train_ids: List[str] = []
    for i in range(18):
        r = generate_scenario_run("S00", f"TR-NORM-{i}", seed=seed * 100 + i, split="train", duration_s=150.0)
        ts, h1, h2, h3, _, _ = evaluate_run_health(r.frames)
        train_normal_feats.append(extract_three_chamber_features(ts, h1, h2, h3, cal_a))
        train_ids.append(r.run_id)

    val_normal_feats: List[Dict[str, float]] = []
    for i in range(6):
        r = generate_scenario_run("S00", f"VAL-NORM-{i}", seed=seed * 200 + i, split="validation", duration_s=150.0)
        ts, h1, h2, h3, _, _ = evaluate_run_health(r.frames)
        val_normal_feats.append(extract_three_chamber_features(ts, h1, h2, h3, cal_a))

    if_model = ThreeChamberIFBaseline(random_state=seed)
    if_model.fit(train_normal_feats, val_normal_feats, train_run_ids=train_ids, seed=seed)
    if_model.save("models/anomaly_model.joblib")

    # Held-out test scenarios across normal, local, background, mixed, valve-shift, fault
    eval_scenarios = ["S00", "S01", "S02", "S03", "S04", "S05", "S06", "S13"]
    b0_correct = 0
    b1_correct = 0
    b2_correct = 0
    b3_correct = 0
    b4_corroborated_when_s01 = 0
    b4_total_s01 = 0
    vol_errors_ml: List[float] = []
    total_runs = 0

    for sc in eval_scenarios:
        for k in range(n_test_per_scenario):
            total_runs += 1
            r = generate_scenario_run(
                sc, f"TEST-{sc}-{k}", seed=seed * 1000 + total_runs, split="test", duration_s=150.0
            )
            ts, h1, h2, h3, _, health = evaluate_run_health(r.frames)
            is_event_truth = sc in ("S01", "S02", "S03", "S04", "S05")

            # B0: Fixed drawdown threshold (> 1.5 cm drop in any chamber)
            feats = extract_three_chamber_features(ts, h1, h2, h3, cal_a)
            max_dd = max(feats["w1_max_drawdown_cm"], feats["w2_max_drawdown_cm"], feats["w3_max_drawdown_cm"])
            b0_pred = max_dd > 1.5
            if b0_pred == is_event_truth:
                b0_correct += 1

            # B1: Isolation Forest
            b1_pred = if_model.score(feats)["is_anomaly"]
            if b1_pred == is_event_truth:
                b1_correct += 1

            # B2: Physics fixed G (always cal_a)
            hyp_b2 = evaluate_hypotheses(r.run_id, ts, h1, h2, h3, health, cal_a)
            b2_pred = hyp_b2.hydraulic_class in (
                "probable_local_withdrawal", "probable_background_withdrawal", "probable_mixed"
            )
            if b2_pred == is_event_truth:
                b2_correct += 1

            # B3: Physics recalibrated G
            cal_use = cal_b if r.metadata.hydraulic_configuration_id == "VALVE-B" else cal_a
            hyp_b3 = evaluate_hypotheses(r.run_id, ts, h1, h2, h3, health, cal_use)
            b3_pred = hyp_b3.hydraulic_class in (
                "probable_local_withdrawal", "probable_background_withdrawal", "probable_mixed"
            )
            if b3_pred == is_event_truth:
                b3_correct += 1

            # Volume accuracy on valid local/mixed events
            if sc in ("S01", "S02", "S05"):
                est = estimate_withdrawal_volumes(ts, h1, h2, h3, cal_use, health)
                if est.reliability_status != "unavailable":
                    vol_errors_ml.append(abs(est.w1_volume_ml - r.truth.w1_collected_ml))

            # B4: Evidence verification on S01
            if sc == "S01":
                b4_total_s01 += 1
                ver = verify_cause_with_evidence(
                    hyp_b3, health, r.frames, measured_outlet_volume_ml=r.truth.w1_collected_ml
                )
                if ver.after_evidence_cause == "measured_discharge_corroborated":
                    b4_corroborated_when_s01 += 1

    report = {
        "provenance": {
            "source": "synthetic_simulation_only",
            "disclaimer": "Synthetic held-out evaluation only; NOT measured hardware performance.",
            "seed": seed,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "calibration_a": cal_a.to_dict(),
            "calibration_b": cal_b.to_dict(),
        },
        "total_held_out_runs": total_runs,
        "event_detection_accuracy": {
            "B0_fixed_threshold": {"correct": b0_correct, "total": total_runs, "accuracy": round(b0_correct / total_runs, 4)},
            "B1_isolation_forest": {"correct": b1_correct, "total": total_runs, "accuracy": round(b1_correct / total_runs, 4)},
            "B2_physics_fixed_G": {"correct": b2_correct, "total": total_runs, "accuracy": round(b2_correct / total_runs, 4)},
            "B3_physics_recalibrated_G": {"correct": b3_correct, "total": total_runs, "accuracy": round(b3_correct / total_runs, 4)},
        },
        "B4_evidence_corroboration": {
            "s01_corroborated": b4_corroborated_when_s01,
            "s01_total": b4_total_s01,
        },
        "volume_estimation": {
            "w1_mae_ml": round(float(np.mean(vol_errors_ml)), 2) if vol_errors_ml else None,
            "count": len(vol_errors_ml),
        },
    }

    out_path = Path("models/evaluation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AQUATRACE synthetic benchmark (B0-B4).")
    parser.add_argument("--source", default="synthetic")
    parser.add_argument("--config", default="VALVE-A")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_benchmark(seed=args.seed)
    print(json.dumps(report["event_detection_accuracy"], indent=2))
    print(f"Saved report to models/evaluation_report.json (volume MAE: {report['volume_estimation']['w1_mae_ml']} mL)")


if __name__ == "__main__":
    main()
