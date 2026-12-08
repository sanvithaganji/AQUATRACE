"""
Phase 12 Integration Tests: Flask REST API, SQLite Persistence, Replay, Evidence, and Safety.
"""

import tempfile
import unittest
from pathlib import Path

from server import app as server_module


class TestAPIIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.tmp_dir.name) / "api_test.db"
        server_module.store = server_module.SQLiteStore(str(db_path))
        server_module.ingestor = server_module.TelemetryIngestor(
            store=server_module.store,
            geometries=server_module.geometries,
        )
        self.client = server_module.app.test_client()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_simulate_calibrate_evidence_replay_and_pump_safety(self):
        # 1. Calibrate
        res_cal = self.client.post("/api/calibrate", json={"configuration_id": "VALVE-A", "seed": 42})
        self.assertEqual(res_cal.status_code, 200)
        cal_data = res_cal.get_json()
        self.assertTrue(cal_data["identifiable"])

        # 2. Simulate S01
        res_sim = self.client.post("/api/simulate_scenario", json={"scenario": "S01", "seed": 123, "duration_s": 120.0})
        self.assertEqual(res_sim.status_code, 200)
        sim_data = res_sim.get_json()
        self.assertEqual(sim_data["hypothesis"]["hydraulic_class"], "probable_local_withdrawal")
        event_id = sim_data["event_id"]
        run_id = sim_data["run_id"]

        # 3. Add manual scale evidence -> corroborated
        res_ev = self.client.post(
            f"/api/events/{event_id}/evidence",
            json={"measured_outlet_volume_ml": 550.0, "source": "manual_scale"},
        )
        self.assertEqual(res_ev.status_code, 200)
        ev_data = res_ev.get_json()
        self.assertEqual(ev_data["verification"]["after_evidence_cause"], "measured_discharge_corroborated")

        # 4. Replay
        res_rep = self.client.post("/api/replay", json={"run_id": run_id})
        self.assertEqual(res_rep.status_code, 200)
        rep_data = res_rep.get_json()
        self.assertEqual(rep_data["source_mode"], "replay")

        # 5. Pump ON blocked in simulation mode
        res_pump = self.client.post("/api/pump_control", json={"command": "ON"})
        self.assertEqual(res_pump.status_code, 403)


if __name__ == "__main__":
    unittest.main()
