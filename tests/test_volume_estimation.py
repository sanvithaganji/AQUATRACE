"""
Phase 9 Unit Tests: Hydraulic Mass-Balance Withdrawal Volume Estimation.
"""

import unittest

from src.core.schemas import SiteCalibration
from src.core.sensor_health import evaluate_run_health
from src.core.withdrawal_estimator import estimate_withdrawal_volumes
from src.simulation.three_chamber_sim import simulate_run, make_pulse_flow
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry


class TestVolumeEstimation(unittest.TestCase):
    def test_known_w1_withdrawal_volume_within_tolerance(self):
        areas = (150.0, 150.0, 150.0)
        g12, g23 = 12.0, 7.0
        q_w1 = make_pulse_flow(20.0, 65.0, 15.0, ramp_s=1.0)
        truth = simulate_run(areas_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
                             h0_cm=(21.0, 21.0, 21.0), q_local_ml_s=q_w1, duration_s=150.0)
        frames = generate_virtual_telemetry(truth, VirtualSensorConfig(run_id="VOL-1", ultrasonic_noise_std_cm=0.1), seed=801)
        ts, h1, h2, h3, _, health = evaluate_run_health(frames)
        cal = SiteCalibration(
            calibration_id="CAL-V1", configuration_id="VALVE-A", source="synthetic",
            area_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
            calibration_runs=[], validation_runs=[], training_rmse_cm=0.1,
            validation_rmse_cm=0.1, identifiable=True, created_at_utc="2026-12-06T00:00:00Z",
        )
        est = estimate_withdrawal_volumes(ts, h1, h2, h3, cal, health)
        self.assertEqual(est.reliability_status, "reliable")
        rel_err = abs(est.w1_volume_ml - truth.w1_collected_ml) / truth.w1_collected_ml
        self.assertLess(rel_err, 0.12)

    def test_zero_withdrawal_does_not_produce_large_fake_volume(self):
        areas = (150.0, 150.0, 150.0)
        g12, g23 = 12.0, 7.0
        truth = simulate_run(areas_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
                             h0_cm=(20.0, 20.0, 20.0), duration_s=150.0)
        frames = generate_virtual_telemetry(truth, VirtualSensorConfig(run_id="VOL-0", ultrasonic_noise_std_cm=0.1), seed=802)
        ts, h1, h2, h3, _, health = evaluate_run_health(frames)
        cal = SiteCalibration(
            calibration_id="CAL-V0", configuration_id="VALVE-A", source="synthetic",
            area_cm2=areas, g12_cm2_s=g12, g23_cm2_s=g23,
            calibration_runs=[], validation_runs=[], training_rmse_cm=0.1,
            validation_rmse_cm=0.1, identifiable=True, created_at_utc="2026-12-06T00:00:00Z",
        )
        est = estimate_withdrawal_volumes(ts, h1, h2, h3, cal, health)
        self.assertLess(abs(est.w1_volume_ml), 60.0)


if __name__ == "__main__":
    unittest.main()
