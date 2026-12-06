"""
Phase 2 Unit Tests: Virtual Sensors, Scenario Matrix S00-S14, and Dataset Generator.
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.core.schemas import TelemetryFrame
from src.simulation.scenarios import SCENARIO_IDS, generate_scenario_run
from src.simulation.generate_dataset import generate_dataset


class TestSimulatedSensors(unittest.TestCase):
    def test_deterministic_by_seed(self):
        r1 = generate_scenario_run("S01", "SIM-TEST-1", seed=1234)
        r2 = generate_scenario_run("S01", "SIM-TEST-1", seed=1234)
        self.assertEqual(len(r1.frames), len(r2.frames))
        for f1, f2 in zip(r1.frames, r2.frames):
            self.assertEqual(f1.to_dict(), f2.to_dict())

    def test_all_scenarios_produce_valid_packets_without_truth_leakage(self):
        for i, sc in enumerate(SCENARIO_IDS):
            run = generate_scenario_run(sc, f"SIM-{i:03d}", seed=500 + i, duration_s=120.0)
            self.assertGreater(len(run.frames), 100)
            for fr in run.frames:
                d = fr.to_dict()
                # Re-validate through canonical contract
                validated = TelemetryFrame.from_dict(d)
                self.assertEqual(validated.source, "simulator")
                # Ensure no truth fields leaked into packet
                self.assertNotIn("scenario_truth", d)
                self.assertNotIn("true_w1_volume_ml", d)
                self.assertNotIn("actual_w1_volume_ml", d)

    def test_ultrasonic_and_optical_have_independent_noise(self):
        run = generate_scenario_run("S00", "SIM-NOISE", seed=999, duration_s=150.0)
        us_h1 = np.array([33.0 - f.w1_distance_cm for f in run.frames if f.w1_distance_cm is not None])
        opt_h1 = np.array([f.w1_optical_level_cm for f, g in zip(run.frames, run.frames) if f.w1_distance_cm is not None])
        # Residuals around 20 cm should not be identical
        self.assertGreater(float(np.std(us_h1 - opt_h1)), 0.05)

    def test_dataset_generator_creates_manifest_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = generate_dataset(num_runs=30, seed=7, out_dir=tmp, duration_s=90.0)
            self.assertTrue(manifest_path.exists())
            with manifest_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 30)
            splits = {r["split"] for r in rows}
            self.assertTrue({"calibration", "train", "validation", "test"}.issubset(splits))
            # Check no shared run_id across splits
            run_ids = [r["run_id"] for r in rows]
            self.assertEqual(len(run_ids), len(set(run_ids)))
            # Verify telemetry CSV has no scenario_truth column
            tel_path = Path(tmp) / f"{rows[0]['run_id']}.telemetry.csv"
            with tel_path.open("r", encoding="utf-8") as tf:
                header = next(csv.reader(tf))
            self.assertNotIn("scenario_truth", header)


if __name__ == "__main__":
    unittest.main()
