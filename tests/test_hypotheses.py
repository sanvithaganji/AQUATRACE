"""
Phase 8 Unit Tests: Competing Hydraulic Hypotheses (H0/H1/H2/H3/H4/UNK).
"""

import unittest

from src.core.hypothesis_engine import evaluate_hypotheses
from src.core.sensor_health import evaluate_run_health
from src.core.schemas import SiteCalibration
from src.simulation.scenarios import generate_scenario_run


class TestHypotheses(unittest.TestCase):
    def setUp(self):
        self.cal = SiteCalibration(
            calibration_id="CAL-TEST",
            configuration_id="VALVE-A",
            source="synthetic",
            area_cm2=(150.0, 150.0, 150.0),
            g12_cm2_s=12.0,
            g23_cm2_s=7.0,
            calibration_runs=[],
            validation_runs=[],
            training_rmse_cm=0.1,
            validation_rmse_cm=0.1,
            identifiable=True,
            created_at_utc="2026-12-06T00:00:00Z",
        )

    def test_normal_run_classified_normal(self):
        run = generate_scenario_run("S00", "HYP-S00", seed=700, duration_s=150.0)
        ts, h1, h2, h3, _, health = evaluate_run_health(run.frames)
        cal = SiteCalibration(**{**self.cal.__dict__, "area_cm2": run.truth.areas_cm2,
                                 "g12_cm2_s": run.metadata.true_G12_cm2_s, "g23_cm2_s": run.metadata.true_G23_cm2_s})
        res = evaluate_hypotheses(run.run_id, ts, h1, h2, h3, health, cal)
        self.assertEqual(res.hydraulic_class, "normal")

    def test_local_withdrawal_classified_h1(self):
        run = generate_scenario_run("S01", "HYP-S01", seed=701, duration_s=150.0)
        ts, h1, h2, h3, _, health = evaluate_run_health(run.frames)
        cal = SiteCalibration(**{**self.cal.__dict__, "area_cm2": run.truth.areas_cm2,
                                 "g12_cm2_s": run.metadata.true_G12_cm2_s, "g23_cm2_s": run.metadata.true_G23_cm2_s})
        res = evaluate_hypotheses(run.run_id, ts, h1, h2, h3, health, cal)
        self.assertEqual(res.hydraulic_class, "probable_local_withdrawal")
        self.assertEqual(res.hypotheses[0]["id"], "H1")

    def test_background_drain_classified_h2(self):
        run = generate_scenario_run("S03", "HYP-S03", seed=703, duration_s=150.0)
        ts, h1, h2, h3, _, health = evaluate_run_health(run.frames)
        cal = SiteCalibration(**{**self.cal.__dict__, "area_cm2": run.truth.areas_cm2,
                                 "g12_cm2_s": run.metadata.true_G12_cm2_s, "g23_cm2_s": run.metadata.true_G23_cm2_s})
        res = evaluate_hypotheses(run.run_id, ts, h1, h2, h3, health, cal)
        self.assertEqual(res.hydraulic_class, "probable_background_withdrawal")
        self.assertEqual(res.hypotheses[0]["id"], "H2")

    def test_sensor_fault_classified_sensor_suspect(self):
        run = generate_scenario_run("S13", "HYP-S13", seed=713, duration_s=120.0)
        ts, h1, h2, h3, _, health = evaluate_run_health(run.frames)
        res = evaluate_hypotheses(run.run_id, ts, h1, h2, h3, health, self.cal)
        self.assertEqual(res.hydraulic_class, "sensor_suspect")


if __name__ == "__main__":
    unittest.main()
