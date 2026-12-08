"""
Phase 3: Source-Neutral Telemetry Ingestion Adapter.

All four modes (simulation, replay, live_wifi, live_usb) route packets
through `TelemetryIngestor.process(packet)`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from src.core.schemas import TelemetryFrame
from src.core.sensor_health import ChannelGeometry, evaluate_run_health
from src.storage.sqlite_store import SQLiteStore, utc_now_iso


class DuplicateSequenceError(Exception):
    pass


class ConflictingSequenceError(Exception):
    pass


class TelemetryIngestor:
    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        geometries: Optional[Dict[str, ChannelGeometry]] = None,
    ):
        self.store = store or SQLiteStore()
        self.geometries = geometries or {
            "W1": ChannelGeometry(),
            "W2": ChannelGeometry(),
            "W3": ChannelGeometry(),
        }
        self._run_buffers: Dict[str, List[TelemetryFrame]] = {}
        self._last_elapsed: Dict[str, int] = {}

    def process(self, packet: Dict[str, Any]) -> Dict[str, Any]:
        """
        1. Validate canonical schema and units.
        2. Check node/run IDs and sequence/time monotonicity.
        3. Persist unmodified raw packet with idempotency key.
        4. Convert distances to heights using per-sensor geometry.
        5. Evaluate live run buffer health without erasing raw evidence.
        6. Persist processed state and return dashboard-safe summary.
        """
        frame = TelemetryFrame.from_dict(packet)
        received_at = frame.received_at_utc or utc_now_iso()
        raw_payload = frame.to_dict()
        raw_payload.pop("received_at_utc", None)
        frame.received_at_utc = received_at

        self.store.ensure_run(
            run_id=frame.run_id,
            origin=frame.source,
            status="active",
        )

        # Idempotency check on (node_id, run_id, sequence)
        raw_status = self.store.insert_raw_telemetry(
            node_id=frame.node_id,
            run_id=frame.run_id,
            sequence=frame.sequence,
            elapsed_ms=frame.elapsed_ms,
            received_at_utc=received_at,
            payload=raw_payload,
        )
        if raw_status == "duplicate":
            return {
                "status": "duplicate_ignored",
                "run_id": frame.run_id,
                "sequence": frame.sequence,
                "source": frame.source,
            }
        if raw_status == "conflict":
            raise ConflictingSequenceError(
                f"Conflicting payload for ({frame.node_id}, {frame.run_id}, {frame.sequence})"
            )

        # Update run buffer (keep sorted by sequence if slightly out of order)
        buf = self._run_buffers.setdefault(frame.run_id, [])
        buf.append(frame)
        if len(buf) > 1 and buf[-1].sequence < buf[-2].sequence:
            buf.sort(key=lambda f: f.sequence)

        # Instant height conversion for current frame
        h1_now = (
            self.geometries["W1"].sensor_datum_cm - frame.w1_distance_cm
            if frame.w1_distance_cm is not None
            else None
        )
        h2_now = (
            self.geometries["W2"].sensor_datum_cm - frame.w2_distance_cm
            if frame.w2_distance_cm is not None
            else None
        )
        h3_now = (
            self.geometries["W3"].sensor_datum_cm - frame.w3_distance_cm
            if frame.w3_distance_cm is not None
            else None
        )

        # Evaluate health over buffer
        _, h1_arr, h2_arr, h3_arr, _, health = evaluate_run_health(buf, self.geometries)

        h1_clean = float(h1_arr[-1]) if not np.isnan(h1_arr[-1]) else h1_now
        h2_clean = float(h2_arr[-1]) if not np.isnan(h2_arr[-1]) else h2_now
        h3_clean = float(h3_arr[-1]) if not np.isnan(h3_arr[-1]) else h3_now

        self.store.insert_processed_telemetry(
            node_id=frame.node_id,
            run_id=frame.run_id,
            sequence=frame.sequence,
            elapsed_ms=frame.elapsed_ms,
            h1_cm=h1_clean,
            h2_cm=h2_clean,
            h3_cm=h3_clean,
            h1_optical_cm=frame.w1_optical_level_cm,
            pump_current_a=frame.pump_current_a,
            health=health.to_dict(),
        )

        return {
            "status": "ok",
            "run_id": frame.run_id,
            "node_id": frame.node_id,
            "sequence": frame.sequence,
            "source": frame.source,
            "elapsed_ms": frame.elapsed_ms,
            "h1_cm": round(h1_clean, 3) if h1_clean is not None else None,
            "h2_cm": round(h2_clean, 3) if h2_clean is not None else None,
            "h3_cm": round(h3_clean, 3) if h3_clean is not None else None,
            "h1_optical_cm": frame.w1_optical_level_cm,
            "pump_current_a": frame.pump_current_a,
            "health": health.to_dict(),
        }

    def get_run_frames(self, run_id: str) -> List[TelemetryFrame]:
        if run_id in self._run_buffers and self._run_buffers[run_id]:
            return list(self._run_buffers[run_id])
        raw_dicts = self.store.get_run_raw_telemetry(run_id)
        return [TelemetryFrame.from_dict(d) for d in raw_dicts]
