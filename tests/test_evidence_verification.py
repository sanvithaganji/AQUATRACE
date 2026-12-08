"""
Phase 10 Unit Tests: Evidence Verification & Pump-vs-Leak Separation.
"""

import unittest

from src.core.evidence_verification import verify_cause_with_evidence
from src.core.hypothesis_engine import evaluate_hypotheses
from src.core.schemas import SiteCalibration
from src.core.sensor_health import evaluate_run_health
from src.simulation.three_chamber_sim import simulate_run, make_pulse_flow
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry


class TestEvidenceVerification(unittest.TestCase):
    def test_matched_pump_vs_leak_same_hydraulic_class_cause_depends_on_evidence(self):
        areas = (150.0, 150.0, 150.0)
        g12, g23 = 12.0, 7.0
        q_w1 = make_pulse_flow(20.0, 65.0, 16.0, ramp_s=1.0)
        truth = simulate_run(areas_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
                             h0_cm=(21.0, 21.0, 21.0), q_local_ml_s=q_w1, duration_s=150.0)
        cal = SiteCalibration(
            calibration_id="CAL-EV", configuration_id="VALVE-A", source="synthetic",
            area_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
            calibration_runs=[], validation_runs=[], training_rmse_cm=0.1,
            validation_rmse_cm=0.1, identifiable=True, created_at_utc="2026-12-06T00:00:00Z",
        )

        # Case A: Unmonitored withdrawal (no current)
        frames_leak = generate_virtual_telemetry(
            truth, VirtualSensorConfig(run_id="EV-LEAK", instrumented_pump_active=False), seed=901
        )
        ts_a, h1_a, h2_a, h3_a, _, health_a = evaluate_run_health(frames_leak)
        hyp_a = evaluate_hypotheses("EV-LEAK", ts_a, h1_a, h2_a, h3_a, health_a, cal)
        ver_a = verify_cause_with_evidence(hyp_a, health_a, frames_leak)

        # Case B: Monitored pump (with current)
        frames_pump = generate_virtual_telemetry(
            truth, VirtualSensorConfig(run_id="EV-PUMP", instrumented_pump_active=True), seed=901
        )
        ts_b, h1_b, h2_b, h3_b, _, health_b = evaluate_run_health(frames_pump)
        hyp_b = evaluate_hypotheses("EV-PUMP", ts_b, h1_b, h2_b, h3_b, health_b, cal)
        ver_b_before = verify_cause_with_evidence(hyp_b, health_b, frames_pump)
        ver_b_after = verify_cause_with_evidence(
            hyp_b, health_b, frames_pump, measured_outlet_volume_ml=truth.w1_collected_ml
        )

        # Same hydraulic class!
        self.assertEqual(hyp_a.hydraulic_class, "probable_local_withdrawal")
        self.assertEqual(hyp_b.hydraulic_class, "probable_local_withdrawal")

        # Cause differs strictly by legitimate evidence
        self.assertEqual(ver_a.after_evidence_cause, "unverified")
        self.assertEqual(ver_b_before.after_evidence_cause, "instrumented_electrical_activity_detected")
        self.assertEqual(ver_b_after.after_evidence_cause, "measured_discharge_corroborated")


if __name__ == "__main__":
    unittest.main()
