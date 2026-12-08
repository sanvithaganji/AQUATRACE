"""
Phase 3: Replay Adapter for Stored CSV / SQLite Runs.
Replays packets through the exact same `TelemetryIngestor` with source='replay'.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.pipeline.telemetry_ingest import TelemetryIngestor


def _parse_opt_float(val: str) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _parse_opt_bool(val: str) -> Optional[bool]:
    if val is None or val == "":
        return None
    return bool(int(val))


def load_telemetry_csv(csv_path: str | Path, override_run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    path = Path(csv_path)
    packets: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sv = json.loads(row["sensor_valid_json"]) if row.get("sensor_valid_json") else {}
            packets.append({
                "schema_version": row["schema_version"],
                "source": "replay",
                "node_id": row["node_id"],
                "run_id": override_run_id or row["run_id"],
                "sequence": int(row["sequence"]),
                "elapsed_ms": int(row["elapsed_ms"]),
                "w1_distance_cm": _parse_opt_float(row.get("w1_distance_cm", "")),
                "w2_distance_cm": _parse_opt_float(row.get("w2_distance_cm", "")),
                "w3_distance_cm": _parse_opt_float(row.get("w3_distance_cm", "")),
                "w1_optical_level_cm": _parse_opt_float(row.get("w1_optical_level_cm", "")),
                "air_temperature_c": _parse_opt_float(row.get("air_temperature_c", "")),
                "pump_current_a": _parse_opt_float(row.get("pump_current_a", "")),
                "pump_voltage_v": _parse_opt_float(row.get("pump_voltage_v", "")),
                "pump_commanded_on": _parse_opt_bool(row.get("pump_commanded_on", "")),
                "pump_safe_level": _parse_opt_bool(row.get("pump_safe_level", "")),
                "sensor_valid": sv,
            })
    return packets


def replay_packets(
    packets: List[Dict[str, Any]],
    ingestor: TelemetryIngestor,
    playback_speed: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Replay packets through `ingestor`.
    playback_speed <= 0 means `instant` mode (for CI tests / fast replay).
    """
    results: List[Dict[str, Any]] = []
    prev_ms: Optional[int] = None
    for pkt in packets:
        pkt_copy = dict(pkt)
        pkt_copy["source"] = "replay"
        if playback_speed > 0.0 and prev_ms is not None:
            dt_s = max(0.0, (pkt_copy["elapsed_ms"] - prev_ms) / 1000.0) / playback_speed
            if dt_s > 0:
                time.sleep(min(dt_s, 2.0))
        prev_ms = pkt_copy["elapsed_ms"]
        results.append(ingestor.process(pkt_copy))
    return results
