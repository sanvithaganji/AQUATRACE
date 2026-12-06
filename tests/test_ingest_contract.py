"""
Phase 3 & 4 Tests: Canonical Telemetry Contract, Idempotent Ingestion,
SQLite Persistence, Replay, and Sensor Health Fault Detection.
"""

import tempfile
import unittest
from pathlib import Path

from src.core.schemas import TelemetryFrame
from src.core.sensor_health import evaluate_run_health
from src.pipeline.telemetry_ingest import TelemetryIngestor, ConflictingSequenceError
from src.pipeline.run_replay import replay_packets
from src.simulation.scenarios import generate_scenario_run
from src.storage.sqlite_store import SQLiteStore


class TestIngestContractAndHealth(unittest.TestCase):
    def test_minimal_packet_and_missing_values_allowed(self):
        pkt = {
            "schema_version": "1.0",
            "source": "simulator",
            "node_id": "AQUATRACE-SIM",
            "run_id": "SIM-MIN-01",
            "sequence": 0,
            "elapsed_ms": 0,
            "w1_distance_cm": 15.0,
            "w2_distance_cm": 15.0,
            "w3_distance_cm": 15.0,
        }
        fr = TelemetryFrame.from_dict(pkt)
        self.assertIsNone(fr.w1_optical_level_cm)
        self.assertIsNone(fr.pump_current_a)

    def test_nan_or_bad_version_rejected(self):
        with self.assertRaises(ValueError):
            TelemetryFrame.from_dict({
                "schema_version": "2.0",
                "source": "simulator",
                "node_id": "N1",
                "run_id": "R1",
                "sequence": 0,
                "elapsed_ms": 0,
            })
        with self.assertRaises(ValueError):
            TelemetryFrame.from_dict({
                "schema_version": "1.0",
                "source": "simulator",
                "node_id": "N1",
                "run_id": "R1",
                "sequence": 0,
                "elapsed_ms": 0,
                "w1_distance_cm": float("nan"),
            })

    def test_idempotent_ingestion_and_replay(self):
        run = generate_scenario_run("S01", "SIM-ING-01", seed=42, duration_s=60.0)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            store = SQLiteStore(str(db_path))
            ingestor = TelemetryIngestor(store=store)
            for fr in run.frames:
                res = ingestor.process(fr.to_dict())
                self.assertEqual(res["status"], "ok")

            # Duplicate exact frame is ignored idempotently
            dup_res = ingestor.process(run.frames[0].to_dict())
            self.assertEqual(dup_res["status"], "duplicate_ignored")

            # Conflicting payload raises
            bad = run.frames[0].to_dict()
            bad["w1_distance_cm"] = 99.9
            with self.assertRaises(ConflictingSequenceError):
                ingestor.process(bad)

            # Verify stored count == len(frames)
            raw = store.get_run_raw_telemetry("SIM-ING-01")
            self.assertEqual(len(raw), len(run.frames))

            # Replay into a new run_id
            replay_pkts = [{**d, "run_id": "REPLAY-01"} for d in raw]
            rep_res = replay_packets(replay_pkts, ingestor, playback_speed=0.0)
            self.assertEqual(len(rep_res), len(run.frames))
            self.assertEqual(rep_res[0]["source"], "replay")

    def test_sensor_health_catches_faults_and_disagreement(self):
        # S07: W1 stuck while W2/W3 change
        s07 = generate_scenario_run("S07", "SIM-S07", seed=101, duration_s=120.0)
        _, _, _, _, _, h07 = evaluate_run_health(s07.frames)
        self.assertIn("W1_ULTRASONIC_STUCK", h07.flags)
        self.assertEqual(h07.validity["w1_ultrasonic"], "suspect")

        # S08: W2 dropout
        s08 = generate_scenario_run("S08", "SIM-S08", seed=102, duration_s=120.0)
        _, _, _, _, _, h08 = evaluate_run_health(s08.frames)
        self.assertIn(h08.validity["w2_ultrasonic"], ("suspect", "invalid", "not_available"))

        # S13: Optical fault causes disagreement flag
        s13 = generate_scenario_run("S13", "SIM-S13", seed=103, duration_s=120.0)
        _, _, _, _, _, h13 = evaluate_run_health(s13.frames)
        self.assertIn("W1_LEVEL_DISAGREEMENT", h13.flags)


if __name__ == "__main__":
    unittest.main()
