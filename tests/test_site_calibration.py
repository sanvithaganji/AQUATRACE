"""
Phase 5 Unit Tests: Site-Specific System Identification (G12, G23 Calibration).
"""

import tempfile
import unittest
from pathlib import Path

from src.core.sensor_health import evaluate_run_health
from src.core.site_calibration import (
    CalibrationRunData,
    calibrate_site_conductances,
    save_site_calibration,
    load_site_calibration,
)
from src.simulation.three_chamber_sim import simulate_run, make_pulse_flow
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry


class TestSiteCalibration(unittest.TestCase):
    def test_recovers_known_conductances_and_validates_held_out(self):
        true_g12, true_g23 = 12.0, 7.0
        areas = (150.0, 150.0, 150.0)

        # Calibration run 1: W1 pulse
        q_cal1 = make_pulse_flow(20.0, 65.0, 18.0, ramp_s=1.0)
        t_cal1 = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                              h0_cm=(21.0, 21.0, 21.0), q_local_ml_s=q_cal1, duration_s=180.0)
        f_cal1 = generate_virtual_telemetry(t_cal1, VirtualSensorConfig(run_id="CAL-1", ultrasonic_noise_std_cm=0.08), seed=11)
        ts1, h1_1, h2_1, h3_1, _, _ = evaluate_run_health(f_cal1)

        # Calibration run 2: W3 pulse (helps identify G23 strongly)
        q_cal2 = make_pulse_flow(25.0, 70.0, 15.0, ramp_s=1.0)
        t_cal2 = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                              h0_cm=(20.0, 20.0, 20.0), q_background_ml_s=q_cal2, duration_s=180.0)
        f_cal2 = generate_virtual_telemetry(t_cal2, VirtualSensorConfig(run_id="CAL-2", ultrasonic_noise_std_cm=0.08), seed=12)
        ts2, h1_2, h2_2, h3_2, _, _ = evaluate_run_health(f_cal2)

        # Held-out validation run
        q_val = make_pulse_flow(30.0, 80.0, 14.0, ramp_s=1.0)
        t_val = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                             h0_cm=(22.0, 22.0, 22.0), q_local_ml_s=q_val, duration_s=180.0)
        f_val = generate_virtual_telemetry(t_val, VirtualSensorConfig(run_id="VAL-1", ultrasonic_noise_std_cm=0.08), seed=13)
        tsv, h1_v, h2_v, h3_v, _, _ = evaluate_run_health(f_val)

        cal = calibrate_site_conductances(
            calibration_runs=[
                CalibrationRunData("CAL-1", ts1, h1_1, h2_1, h3_1, areas, q_local_ml_s=q_cal1),
                CalibrationRunData("CAL-2", ts2, h1_2, h2_2, h3_2, areas, q_background_ml_s=q_cal2),
            ],
            validation_runs=[
                CalibrationRunData("VAL-1", tsv, h1_v, h2_v, h3_v, areas, q_local_ml_s=q_val),
            ],
        )

        self.assertTrue(cal.identifiable)
        self.assertAlmostEqual(cal.g12_cm2_s, true_g12, delta=1.5)
        self.assertAlmostEqual(cal.g23_cm2_s, true_g23, delta=1.5)
        self.assertIsNotNone(cal.validation_rmse_cm)
        self.assertLess(cal.validation_rmse_cm, 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            p = save_site_calibration(cal, Path(tmp) / "site_parameters.json")
            loaded = load_site_calibration(p)
            self.assertEqual(loaded.calibration_id, cal.calibration_id)
            self.assertAlmostEqual(loaded.g12_cm2_s, cal.g12_cm2_s)

    def test_unperturbed_run_is_not_identifiable(self):
        areas = (150.0, 150.0, 150.0)
        t_flat = simulate_run(areas_cm2=areas, g12_cm2_s=12.0, g23_cm2_s=7.0,
                              h0_cm=(20.0, 20.0, 20.0), duration_s=90.0)
        f_flat = generate_virtual_telemetry(t_flat, VirtualSensorConfig(run_id="FLAT-1", ultrasonic_noise_std_cm=0.08), seed=21)
        ts, h1, h2, h3, _, _ = evaluate_run_health(f_flat)
        cal = calibrate_site_conductances([CalibrationRunData("FLAT-1", ts, h1, h2, h3, areas)])
        self.assertFalse(cal.identifiable)


if __name__ == "__main__":
    unittest.main()
