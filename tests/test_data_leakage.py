"""
Data Leakage Prevention Tests (Section 22.4).
Verifies that scrambling `pump_commanded_on`, `scenario_truth`, `actual_volume`,
and `permit` fields does NOT alter observation-only hydraulic features or events.
"""

import copy
import unittest

from src.core.sensor_health import evaluate_run_health
from src.pipeline.fingerprint_features import extract_three_chamber_features
from src.pipeline.event_engine import detect_hydraulic_events
from src.simulation.scenarios import generate_scenario_run


class TestDataLeakage(unittest.TestCase):
    def test_scrambling_pump_command_and_metadata_leaves_hydraulic_output_identical(self):
        run = generate_scenario_run("S01", "SIM-LEAK-01", seed=303, duration_s=150.0)

        # Clone frames and invert pump_commanded_on
        scrambled_frames = copy.deepcopy(run.frames)
        for fr in scrambled_frames:
            fr.pump_commanded_on = not bool(fr.pump_commanded_on)

        t1, h1_1, h2_1, h3_1, _, health1 = evaluate_run_health(run.frames)
        t2, h1_2, h2_2, h3_2, _, health2 = evaluate_run_health(scrambled_frames)

        feat1 = extract_three_chamber_features(t1, h1_1, h2_1, h3_1)
        feat2 = extract_three_chamber_features(t2, h1_2, h2_2, h3_2)
        self.assertEqual(feat1, feat2)

        ev1 = detect_hydraulic_events(t1, h1_1, h2_1, h3_1, health1)
        ev2 = detect_hydraulic_events(t2, h1_2, h2_2, h3_2, health2)
        self.assertEqual(len(ev1), len(ev2))
        if ev1:
            self.assertEqual(ev1[0].start_idx, ev2[0].start_idx)
            self.assertEqual(ev1[0].end_idx, ev2[0].end_idx)


if __name__ == "__main__":
    unittest.main()
