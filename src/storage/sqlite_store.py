"""
SQLite Persistence Layer for AQUATRACE.
Stores runs, raw telemetry (with idempotency key), processed telemetry,
calibrations, events, evidence, evaluations, and demo permit records.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  origin TEXT NOT NULL,
  configuration_id TEXT,
  calibration_id TEXT,
  created_at_utc TEXT NOT NULL,
  finished_at_utc TEXT,
  status TEXT NOT NULL,
  notes TEXT
);

CREATE TABLE IF NOT EXISTS telemetry_raw (
  node_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  sequence INTEGER NOT NULL,
  elapsed_ms INTEGER NOT NULL,
  received_at_utc TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  PRIMARY KEY (node_id, run_id, sequence)
);

CREATE TABLE IF NOT EXISTS telemetry_processed (
  node_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  sequence INTEGER NOT NULL,
  elapsed_ms INTEGER NOT NULL,
  h1_cm REAL,
  h2_cm REAL,
  h3_cm REAL,
  h1_optical_cm REAL,
  pump_current_a REAL,
  health_json TEXT NOT NULL,
  PRIMARY KEY (node_id, run_id, sequence)
);

CREATE TABLE IF NOT EXISTS calibrations (
  calibration_id TEXT PRIMARY KEY,
  configuration_id TEXT NOT NULL,
  source TEXT NOT NULL,
  parameters_json TEXT NOT NULL,
  validation_json TEXT,
  created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  start_elapsed_ms INTEGER NOT NULL,
  end_elapsed_ms INTEGER,
  hydraulic_class TEXT,
  cause_verification TEXT,
  volume_estimate_ml REAL,
  status TEXT NOT NULL,
  result_json TEXT
);

CREATE TABLE IF NOT EXISTS evidence (
  evidence_id TEXT PRIMARY KEY,
  event_id TEXT NOT NULL,
  source TEXT NOT NULL,
  value_json TEXT NOT NULL,
  quality TEXT NOT NULL,
  captured_at_utc TEXT,
  FOREIGN KEY (event_id) REFERENCES events(event_id)
);

CREATE TABLE IF NOT EXISTS evaluations (
  eval_id TEXT PRIMARY KEY,
  run_id TEXT,
  created_at_utc TEXT NOT NULL,
  report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS permit_rules (
  permit_id TEXT PRIMARY KEY,
  well_id TEXT NOT NULL,
  valid_from TEXT NOT NULL,
  valid_to TEXT NOT NULL,
  allowed_volume_ml REAL NOT NULL,
  allowed_start_time TEXT,
  allowed_end_time TEXT,
  source TEXT NOT NULL,
  is_demo INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS permit_checks (
  check_id TEXT PRIMARY KEY,
  event_id TEXT NOT NULL,
  permit_id TEXT,
  verified_volume_ml REAL,
  conclusion TEXT NOT NULL,
  rationale TEXT NOT NULL,
  created_at_utc TEXT NOT NULL
);
"""


class SQLiteStore:
    def __init__(self, db_path: str = "server/aquatrace.db"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def ensure_run(
        self,
        run_id: str,
        origin: str,
        configuration_id: Optional[str] = None,
        calibration_id: Optional[str] = None,
        status: str = "active",
        notes: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO runs (
                    run_id, origin, configuration_id, calibration_id, created_at_utc, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, origin, configuration_id, calibration_id, utc_now_iso(), status, notes),
            )

    def update_run_status(self, run_id: str, status: str, calibration_id: Optional[str] = None) -> None:
        with self.connect() as conn:
            if calibration_id is not None:
                conn.execute(
                    "UPDATE runs SET status = ?, calibration_id = ?, finished_at_utc = ? WHERE run_id = ?",
                    (status, calibration_id, utc_now_iso(), run_id),
                )
            else:
                conn.execute(
                    "UPDATE runs SET status = ?, finished_at_utc = ? WHERE run_id = ?",
                    (status, utc_now_iso(), run_id),
                )

    def list_runs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at_utc DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_raw_telemetry(
        self,
        node_id: str,
        run_id: str,
        sequence: int,
        elapsed_ms: int,
        received_at_utc: str,
        payload: Dict[str, Any],
    ) -> str:
        """
        Insert raw telemetry with idempotency key (node_id, run_id, sequence).
        Returns:
            'inserted' if new,
            'duplicate' if identical payload already exists,
            'conflict' if same key exists with different payload.
        """
        payload_json = json.dumps(payload, sort_keys=True)
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT payload_json FROM telemetry_raw WHERE node_id = ? AND run_id = ? AND sequence = ?",
                (node_id, run_id, sequence),
            ).fetchone()
            if existing is not None:
                if existing["payload_json"] == payload_json:
                    return "duplicate"
                return "conflict"

            conn.execute(
                """
                INSERT INTO telemetry_raw (node_id, run_id, sequence, elapsed_ms, received_at_utc, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (node_id, run_id, sequence, elapsed_ms, received_at_utc, payload_json),
            )
            return "inserted"

    def insert_processed_telemetry(
        self,
        node_id: str,
        run_id: str,
        sequence: int,
        elapsed_ms: int,
        h1_cm: Optional[float],
        h2_cm: Optional[float],
        h3_cm: Optional[float],
        h1_optical_cm: Optional[float],
        pump_current_a: Optional[float],
        health: Dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_processed (
                    node_id, run_id, sequence, elapsed_ms,
                    h1_cm, h2_cm, h3_cm, h1_optical_cm, pump_current_a, health_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id, run_id, sequence, elapsed_ms,
                    h1_cm, h2_cm, h3_cm, h1_optical_cm, pump_current_a,
                    json.dumps(health, sort_keys=True),
                ),
            )

    def get_run_raw_telemetry(self, run_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT payload_json, received_at_utc FROM telemetry_raw WHERE run_id = ? ORDER BY sequence ASC",
                (run_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = json.loads(r["payload_json"])
                d["received_at_utc"] = r["received_at_utc"]
                out.append(d)
            return out

    def get_run_processed_telemetry(self, run_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_processed WHERE run_id = ? ORDER BY sequence ASC",
                (run_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["health"] = json.loads(d.pop("health_json"))
                out.append(d)
            return out

    def save_calibration(
        self,
        calibration_id: str,
        configuration_id: str,
        source: str,
        parameters: Dict[str, Any],
        validation: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO calibrations (
                    calibration_id, configuration_id, source, parameters_json, validation_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    calibration_id,
                    configuration_id,
                    source,
                    json.dumps(parameters, sort_keys=True),
                    json.dumps(validation, sort_keys=True) if validation is not None else None,
                    utc_now_iso(),
                ),
            )

    def list_calibrations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calibrations ORDER BY created_at_utc DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["parameters"] = json.loads(d.pop("parameters_json"))
                vj = d.pop("validation_json")
                d["validation"] = json.loads(vj) if vj else None
                out.append(d)
            return out

    def save_event(
        self,
        event_id: str,
        run_id: str,
        start_elapsed_ms: int,
        end_elapsed_ms: Optional[int],
        hydraulic_class: Optional[str],
        cause_verification: Optional[str],
        volume_estimate_ml: Optional[float],
        status: str,
        result: Dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, run_id, start_elapsed_ms, end_elapsed_ms,
                    hydraulic_class, cause_verification, volume_estimate_ml, status, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id, run_id, start_elapsed_ms, end_elapsed_ms,
                    hydraulic_class, cause_verification, volume_estimate_ml, status,
                    json.dumps(result, sort_keys=True),
                ),
            )

    def list_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                rj = d.pop("result_json")
                d["result"] = json.loads(rj) if rj else {}
                out.append(d)
            return out

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            rj = d.pop("result_json")
            d["result"] = json.loads(rj) if rj else {}
            ev_rows = conn.execute(
                "SELECT * FROM evidence WHERE event_id = ? ORDER BY captured_at_utc ASC",
                (event_id,),
            ).fetchall()
            evidence_list = []
            for er in ev_rows:
                ed = dict(er)
                ed["value"] = json.loads(ed.pop("value_json"))
                evidence_list.append(ed)
            d["evidence"] = evidence_list
            return d

    def add_evidence(
        self,
        evidence_id: str,
        event_id: str,
        source: str,
        value: Dict[str, Any],
        quality: str = "valid",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evidence (
                    evidence_id, event_id, source, value_json, quality, captured_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (evidence_id, event_id, source, json.dumps(value, sort_keys=True), quality, utc_now_iso()),
            )
