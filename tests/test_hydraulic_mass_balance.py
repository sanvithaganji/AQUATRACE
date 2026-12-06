"""
Phase 1 Unit Tests: Three-Chamber Hydraulic Physics & Mass Conservation.
Covers all 10 required tests from Section 8.5 of AQUATRACE_COMPLETE_SOFTWARE_WALKTHROUGH.md.
"""

import unittest
import numpy as np

from src.simulation.three_chamber_sim import simulate_run, make_pulse_flow


class TestHydraulicMassBalance(unittest.TestCase):
    def test_01_equal_levels_no_withdrawal_stay_stable(self):
        truth = simulate_run(
            areas_cm2=(150.0, 150.0, 150.0),
            g12_cm2_s=12.0,
            g23_cm2_s=7.0,
            h0_cm=(20.0, 20.0, 20.0),
            q_local_ml_s=0.0,
            q_background_ml_s=0.0,
            duration_s=120.0,
            sample_dt_s=1.0,
        )
        np.testing.assert_allclose(truth.h1_cm, 20.0, atol=1e-9)
        np.testing.assert_allclose(truth.h2_cm, 20.0, atol=1e-9)
        np.testing.assert_allclose(truth.h3_cm, 20.0, atol=1e-9)
        self.assertAlmostEqual(truth.conservation_diagnostics["mass_balance_error_ml"], 0.0, places=6)

    def test_02_unequal_levels_no_withdrawal_redistribution_conserves_volume(self):
        truth = simulate_run(
            areas_cm2=(150.0, 150.0, 150.0),
            g12_cm2_s=12.0,
            g23_cm2_s=7.0,
            h0_cm=(24.0, 20.0, 16.0),
            q_local_ml_s=0.0,
            q_background_ml_s=0.0,
            duration_s=300.0,
            sample_dt_s=1.0,
        )
        # Should approach common mean 20.0 cm
        self.assertAlmostEqual(float(truth.h1_cm[-1]), 20.0, places=2)
        self.assertAlmostEqual(float(truth.h2_cm[-1]), 20.0, places=2)
        self.assertAlmostEqual(float(truth.h3_cm[-1]), 20.0, places=2)
        self.assertAlmostEqual(truth.conservation_diagnostics["mass_balance_error_ml"], 0.0, places=4)

    def test_03_w1_pumping_propagates_without_artificial_recharge(self):
        q_w1 = make_pulse_flow(start_s=20.0, end_s=60.0, rate_ml_s=15.0)
        truth = simulate_run(
            areas_cm2=(150.0, 150.0, 150.0),
            g12_cm2_s=12.0,
            g23_cm2_s=7.0,
            h0_cm=(20.0, 20.0, 20.0),
            q_local_ml_s=q_w1,
            q_background_ml_s=0.0,
            duration_s=300.0,
            sample_dt_s=1.0,
        )
        # W1 drops first and deepest during pumping
        self.assertLess(truth.h1_cm[60], truth.h2_cm[60])
        self.assertLess(truth.h2_cm[60], truth.h3_cm[60])
        # Final equalized level is lower than 20.0 (no artificial recharge!)
        expected_final = 20.0 - (15.0 * 40.0) / 450.0
        self.assertAlmostEqual(float(truth.h1_cm[-1]), expected_final, places=2)
        self.assertAlmostEqual(float(truth.h2_cm[-1]), expected_final, places=2)
        self.assertAlmostEqual(float(truth.h3_cm[-1]), expected_final, places=2)

    def test_04_w3_draining_propagates_from_w3_not_w1(self):
        q_w3 = make_pulse_flow(start_s=20.0, end_s=60.0, rate_ml_s=12.0)
        truth = simulate_run(
            areas_cm2=(150.0, 150.0, 150.0),
            g12_cm2_s=12.0,
            g23_cm2_s=7.0,
            h0_cm=(20.0, 20.0, 20.0),
            q_local_ml_s=0.0,
            q_background_ml_s=q_w3,
            duration_s=180.0,
            sample_dt_s=1.0,
        )
        # W3 drops deepest, W1 lags behind W2
        self.assertLess(truth.h3_cm[60], truth.h2_cm[60])
        self.assertLess(truth.h2_cm[60], truth.h1_cm[60])
        self.assertAlmostEqual(truth.w1_collected_ml, 0.0, places=6)
        self.assertAlmostEqual(truth.w3_collected_ml, 480.0, delta=5.0)

    def test_05_v1_nearly_closed_weak_w1_w2_propagation(self):
        q_w1 = make_pulse_flow(start_s=10.0, end_s=50.0, rate_ml_s=15.0)
        open_v1 = simulate_run(g12_cm2_s=12.0, g23_cm2_s=7.0, q_local_ml_s=q_w1, duration_s=100.0)
        closed_v1 = simulate_run(g12_cm2_s=0.5, g23_cm2_s=7.0, q_local_ml_s=q_w1, duration_s=100.0)
        # With V1 nearly closed, W2 drops much less by t=50s and W1 drops more
        drop_w2_open = 20.0 - open_v1.h2_cm[50]
        drop_w2_closed = 20.0 - closed_v1.h2_cm[50]
        self.assertLess(drop_w2_closed, drop_w2_open * 0.25)

    def test_06_v2_nearly_closed_weak_w2_w3_propagation(self):
        q_w1 = make_pulse_flow(start_s=10.0, end_s=50.0, rate_ml_s=15.0)
        open_v2 = simulate_run(g12_cm2_s=12.0, g23_cm2_s=7.0, q_local_ml_s=q_w1, duration_s=100.0)
        closed_v2 = simulate_run(g12_cm2_s=12.0, g23_cm2_s=0.3, q_local_ml_s=q_w1, duration_s=100.0)
        drop_w3_open = 20.0 - open_v2.h3_cm[60]
        drop_w3_closed = 20.0 - closed_v2.h3_cm[60]
        self.assertLess(drop_w3_closed, drop_w3_open * 0.25)

    def test_07_larger_area_smaller_level_change(self):
        q_w1 = make_pulse_flow(start_s=10.0, end_s=50.0, rate_ml_s=15.0)
        small_a = simulate_run(areas_cm2=(100.0, 100.0, 100.0), q_local_ml_s=q_w1, duration_s=100.0)
        large_a = simulate_run(areas_cm2=(250.0, 250.0, 250.0), q_local_ml_s=q_w1, duration_s=100.0)
        self.assertLess(20.0 - large_a.h1_cm[50], 20.0 - small_a.h1_cm[50])

    def test_08_known_volume_removal_matches_storage_loss(self):
        # Smooth ramp so trapezoidal integral & ODE match tightly
        q_w1 = make_pulse_flow(start_s=10.0, end_s=70.0, rate_ml_s=15.0, ramp_s=2.0)
        q_w3 = make_pulse_flow(start_s=30.0, end_s=80.0, rate_ml_s=8.0, ramp_s=2.0)
        truth = simulate_run(
            areas_cm2=(145.0, 155.0, 160.0),
            g12_cm2_s=10.0,
            g23_cm2_s=6.0,
            h0_cm=(22.0, 21.0, 20.5),
            q_local_ml_s=q_w1,
            q_background_ml_s=q_w3,
            duration_s=150.0,
            sample_dt_s=1.0,
        )
        diag = truth.conservation_diagnostics
        self.assertLess(abs(diag["mass_balance_error_ml"]), 2.0)
        self.assertLess(diag["rel_error"], 1e-3)

    def test_09_zero_withdrawal_never_drifts(self):
        truth = simulate_run(
            areas_cm2=(140.0, 150.0, 160.0),
            g12_cm2_s=9.0,
            g23_cm2_s=5.0,
            h0_cm=(18.0, 22.0, 19.0),
            q_local_ml_s=0.0,
            q_background_ml_s=0.0,
            duration_s=600.0,
            sample_dt_s=2.0,
        )
        self.assertLess(abs(truth.conservation_diagnostics["storage_loss_ml"]), 1e-5)

    def test_10_boundary_minimum_level_violation_surfaced(self):
        q_w1 = make_pulse_flow(start_s=0.0, end_s=100.0, rate_ml_s=50.0)
        truth = simulate_run(
            areas_cm2=(100.0, 100.0, 100.0),
            g12_cm2_s=2.0,
            g23_cm2_s=2.0,
            h0_cm=(10.0, 10.0, 10.0),
            q_local_ml_s=q_w1,
            duration_s=100.0,
            min_level_cm=0.5,
        )
        self.assertTrue(truth.boundary_violation)
        self.assertTrue(len(truth.warnings) > 0)


if __name__ == "__main__":
    unittest.main()
