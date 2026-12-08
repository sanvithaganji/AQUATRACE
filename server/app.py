"""
AQUATRACE — Three-Chamber Decision Support, Telemetry Ingestion, & Replay Server.

Preserves legacy endpoints while upgrading the core backend to the three-chamber
physics-guided, site-calibrated, evidence-adaptive architecture.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, jsonify, render_template, request
import numpy as np

from src.core.evidence_verification import verify_cause_with_evidence
from src.core.hypothesis_engine import evaluate_hypotheses
from src.core.permit_registry import evaluate_demo_permit
from src.core.schemas import SiteCalibration, TelemetryFrame
from src.core.sensor_health import ChannelGeometry, evaluate_run_health
from src.core.site_calibration import (
    CalibrationRunData,
    calibrate_site_conductances,
    load_site_calibration,
    save_site_calibration,
)
from src.core.withdrawal_estimator import estimate_withdrawal_volumes
from src.pipeline.event_engine import detect_hydraulic_events
from src.pipeline.fingerprint_features import extract_three_chamber_features
from src.pipeline.run_replay import replay_packets
from src.pipeline.telemetry_ingest import ConflictingSequenceError, TelemetryIngestor
from src.simulation.scenarios import SCENARIO_IDS, generate_scenario_run
from src.simulation.three_chamber_sim import make_pulse_flow, simulate_run
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry
from src.storage.sqlite_store import SQLiteStore

try:
    from src.ml.inference import StreamingInferenceEngine  # legacy single-tank fallback
except ImportError:
    StreamingInferenceEngine = None  # type: ignore


APP_MODE = os.environ.get("AQUATRACE_MODE", "simulation")
HARDWARE_PRESENT = APP_MODE in ("live_wifi", "live_usb")
DB_PATH = os.environ.get("AQUATRACE_DB", "server/aquatrace.db")
CAL_PATH = Path("models/site_parameters.json")

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates"),
    static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static"),
)

store = SQLiteStore(DB_PATH)
geometries = {
    "W1": ChannelGeometry(area_cm2=150.0, sensor_datum_cm=33.0),
    "W2": ChannelGeometry(area_cm2=150.0, sensor_datum_cm=33.0),
    "W3": ChannelGeometry(area_cm2=150.0, sensor_datum_cm=33.0),
}
ingestor = TelemetryIngestor(store=store, geometries=geometries)
legacy_engine = StreamingInferenceEngine(model_dir="models") if StreamingInferenceEngine else None

# Load persisted site calibration if available, else default simulation calibration
def _load_or_default_calibration() -> SiteCalibration:
    if CAL_PATH.exists():
        try:
            return load_site_calibration(CAL_PATH)
        except Exception:
            pass
    return SiteCalibration(
        calibration_id="CAL-SIM-A-DEFAULT",
        configuration_id="VALVE-A",
        source="synthetic",
        area_cm2=(150.0, 150.0, 150.0),
        g12_cm2_s=12.0,
        g23_cm2_s=7.0,
        calibration_runs=[],
        validation_runs=[],
        training_rmse_cm=0.0,
        validation_rmse_cm=None,
        identifiable=True,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


active_calibration: SiteCalibration = _load_or_default_calibration()

runtime_state: Dict[str, Any] = {
    "mode": APP_MODE,
    "active_run_id": None,
    "node_id": "AQUATRACE-SIM",
    "last_seen": None,
    "pump_command": "NONE",
    "last_analysis": None,
}


def _analyze_run(
    run_id: str,
    measured_outlet_ml: Optional[float] = None,
    measured_w3_ml: Optional[float] = None,
) -> Dict[str, Any]:
    frames = ingestor.get_run_frames(run_id)
    if not frames:
        raise ValueError(f"No telemetry frames found for run_id '{run_id}'")

    ts, h1, h2, h3, h1_opt, health = evaluate_run_health(frames, geometries)
    hyp = evaluate_hypotheses(run_id, ts, h1, h2, h3, health, active_calibration)
    events = detect_hydraulic_events(ts, h1, h2, h3, health, active_calibration)
    vol = estimate_withdrawal_volumes(ts, h1, h2, h3, active_calibration, health)
    ver = verify_cause_with_evidence(
        hyp, health, frames,
        measured_outlet_volume_ml=measured_outlet_ml,
        measured_w3_drain_volume_ml=measured_w3_ml,
    )
    feats = extract_three_chamber_features(ts, h1, h2, h3, active_calibration)

    event_id = f"EVT-{run_id}-01"
    permit = evaluate_demo_permit(
        store,
        event_id=event_id,
        hydraulic_class=hyp.hydraulic_class,
        cause_verification=ver.after_evidence_cause,
        estimated_volume_ml=vol.w1_volume_ml if vol.reliability_status != "unavailable" else None,
        uncertainty_ml=vol.w1_uncertainty_ml,
    )

    result_payload = {
        "event_id": event_id,
        "run_id": run_id,
        "source_mode": frames[0].source,
        "calibration_id": active_calibration.calibration_id,
        "configuration_id": active_calibration.configuration_id,
        "health": health.to_dict(),
        "hypothesis": hyp.to_dict(),
        "volume_estimate": vol.to_dict(),
        "verification": ver.to_dict(),
        "permit_check": permit.to_dict(),
        "features": feats,
        "detected_windows": [
            {"start_s": e.start_s, "end_s": e.end_s, "peak_residual_cm": e.peak_residual_cm, "state": e.state}
            for e in events
        ],
        "series": {
            "time_s": [round(float(x), 2) for x in ts],
            "h1_cm": [None if np.isnan(x) else round(float(x), 3) for x in h1],
            "h2_cm": [None if np.isnan(x) else round(float(x), 3) for x in h2],
            "h3_cm": [None if np.isnan(x) else round(float(x), 3) for x in h3],
            "h1_optical_cm": [None if np.isnan(x) else round(float(x), 3) for x in h1_opt],
            "pump_current_a": [f.pump_current_a for f in frames],
            "pump_commanded_on": [f.pump_commanded_on for f in frames],
        },
    }

    store.save_event(
        event_id=event_id,
        run_id=run_id,
        start_elapsed_ms=int(frames[0].elapsed_ms),
        end_elapsed_ms=int(frames[-1].elapsed_ms),
        hydraulic_class=hyp.hydraulic_class,
        cause_verification=ver.after_evidence_cause,
        volume_estimate_ml=vol.w1_volume_ml,
        status=ver.decision_status,
        result=result_payload,
    )
    runtime_state["last_analysis"] = result_payload
    return result_payload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/config", methods=["GET"])
def get_config():
    return jsonify({
        "schema_version": "1.0",
        "mode": runtime_state["mode"],
        "hardware_present": HARDWARE_PRESENT,
        "chambers": {
            k: {"area_cm2": v.area_cm2, "sensor_datum_cm": v.sensor_datum_cm}
            for k, v in geometries.items()
        },
        "active_calibration": active_calibration.to_dict(),
    })


@app.route("/api/telemetry", methods=["POST"])
def receive_telemetry():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid or missing JSON payload"}), 400

    # Support canonical 1.0 packet; adapt minimal legacy packet if schema_version omitted
    if "schema_version" not in data:
        if legacy_engine is not None and "distance_cm" in data:
            res = legacy_engine.process_telemetry(
                distance_cm=float(data.get("distance_cm", 15.0)),
                pump_state=int(data.get("pump_state", 0)),
                is_registered=int(data.get("is_registered", 1)),
            )
            return jsonify({"status": "ok", "legacy": True, "processed": res})
        return jsonify({"error": "Missing required 'schema_version'"}), 400

    try:
        processed = ingestor.process(data)
    except ConflictingSequenceError as exc:
        return jsonify({"error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    runtime_state["last_seen"] = time.time()
    runtime_state["active_run_id"] = processed["run_id"]
    runtime_state["node_id"] = processed.get("node_id", runtime_state["node_id"])
    runtime_state["mode"] = processed.get("source", runtime_state["mode"])

    cmd = runtime_state["pump_command"]
    runtime_state["pump_command"] = "NONE"
    return jsonify({"status": "ok", "processed": processed, "command": cmd})


@app.route("/api/status", methods=["GET"])
def get_status():
    run_id = runtime_state["active_run_id"]
    series = []
    if run_id:
        series = store.get_run_processed_telemetry(run_id)[-180:]
    last_seen = runtime_state["last_seen"]
    online = (last_seen is not None) and ((time.time() - last_seen) < 10.0)
    return jsonify({
        "mode": runtime_state["mode"],
        "hardware_present": HARDWARE_PRESENT,
        "node_id": runtime_state["node_id"],
        "online": online,
        "active_run_id": run_id,
        "calibration": active_calibration.to_dict(),
        "recent_series": series,
        "last_analysis": runtime_state["last_analysis"],
    })


@app.route("/api/simulate_scenario", methods=["POST"])
def simulate_scenario():
    body = request.get_json(silent=True) or {}
    raw_sc = request.args.get("scenario") or body.get("scenario") or "S01"
    legacy_map = {"normal": "S01", "excessive": "S04", "unregistered": "S02"}
    scenario_id = legacy_map.get(raw_sc, raw_sc)
    if scenario_id not in SCENARIO_IDS:
        return jsonify({"error": f"Invalid scenario '{raw_sc}'; expected one of {SCENARIO_IDS}"}), 400

    seed = int(body.get("seed", int(time.time()) % 100000))
    config_id = body.get("config_id")
    run_id = f"SIM-{scenario_id}-{seed}"

    gen = generate_scenario_run(
        scenario_id=scenario_id,
        run_id=run_id,
        seed=seed,
        config_id=config_id,
        duration_s=float(body.get("duration_s", 150.0)),
    )
    store.ensure_run(
        run_id=run_id,
        origin="simulator",
        configuration_id=gen.metadata.hydraulic_configuration_id,
        calibration_id=active_calibration.calibration_id,
        notes=gen.metadata.notes,
    )
    for fr in gen.frames:
        ingestor.process(fr.to_dict())

    runtime_state["mode"] = "simulation"
    runtime_state["active_run_id"] = run_id
    runtime_state["last_seen"] = time.time()

    analysis = _analyze_run(run_id)
    store.update_run_status(run_id, "completed", active_calibration.calibration_id)

    # Reveal synthetic ground truth post-hoc for evaluation display only
    analysis["evaluation_truth_post_hoc"] = {
        "scenario_id": scenario_id,
        "scenario_truth": gen.metadata.scenario_truth,
        "true_G12_cm2_s": gen.metadata.true_G12_cm2_s,
        "true_G23_cm2_s": gen.metadata.true_G23_cm2_s,
        "true_w1_volume_ml": gen.metadata.true_w1_volume_ml,
        "true_w3_volume_ml": gen.metadata.true_w3_volume_ml,
        "disclaimer": "Synthetic ground truth revealed post-hoc; hidden from inference.",
    }
    return jsonify(analysis)


@app.route("/api/calibrate", methods=["POST"])
def calibrate():
    global active_calibration
    body = request.get_json(silent=True) or {}
    config_id = body.get("configuration_id", "VALVE-A")
    seed = int(body.get("seed", 42))

    # Ground-truth parameters only used to synthesize calibration pulses in simulation mode
    true_g12, true_g23 = (4.2, 2.4) if config_id == "VALVE-B" else (12.0, 7.0)
    areas = (150.0, 150.0, 150.0)

    q_c1 = make_pulse_flow(20.0, 65.0, 16.0, ramp_s=1.0)
    t_c1 = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                        h0_cm=(21.0, 21.0, 21.0), q_local_ml_s=q_c1, duration_s=150.0)
    f_c1 = generate_virtual_telemetry(t_c1, VirtualSensorConfig(run_id=f"CAL-{config_id}-1"), seed=seed)
    ts1, h1_1, h2_1, h3_1, _, _ = evaluate_run_health(f_c1)

    q_c2 = make_pulse_flow(20.0, 65.0, 14.0, ramp_s=1.0)
    t_c2 = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                        h0_cm=(21.0, 21.0, 21.0), q_background_ml_s=q_c2, duration_s=150.0)
    f_c2 = generate_virtual_telemetry(t_c2, VirtualSensorConfig(run_id=f"CAL-{config_id}-2"), seed=seed + 1)
    ts2, h1_2, h2_2, h3_2, _, _ = evaluate_run_health(f_c2)

    q_val = make_pulse_flow(25.0, 70.0, 15.0, ramp_s=1.0)
    t_val = simulate_run(areas_cm2=areas, g12_cm2_s=true_g12, g23_cm2_s=true_g23,
                         h0_cm=(22.0, 22.0, 22.0), q_local_ml_s=q_val, duration_s=150.0)
    f_val = generate_virtual_telemetry(t_val, VirtualSensorConfig(run_id=f"VAL-{config_id}-1"), seed=seed + 2)
    tsv, h1_v, h2_v, h3_v, _, _ = evaluate_run_health(f_val)

    cal_id = f"CAL-SIM-{config_id}-{int(time.time()) % 10000}"
    cal = calibrate_site_conductances(
        calibration_runs=[
            CalibrationRunData(f"CAL-{config_id}-1", ts1, h1_1, h2_1, h3_1, areas, q_local_ml_s=q_c1),
            CalibrationRunData(f"CAL-{config_id}-2", ts2, h1_2, h2_2, h3_2, areas, q_background_ml_s=q_c2),
        ],
        validation_runs=[
            CalibrationRunData(f"VAL-{config_id}-1", tsv, h1_v, h2_v, h3_v, areas, q_local_ml_s=q_val),
        ],
        calibration_id=cal_id,
        configuration_id=config_id,
        source="synthetic",
    )
    active_calibration = cal
    save_site_calibration(cal, CAL_PATH)
    store.save_calibration(
        calibration_id=cal.calibration_id,
        configuration_id=cal.configuration_id,
        source=cal.source,
        parameters=cal.to_dict(),
        validation={"validation_rmse_cm": cal.validation_rmse_cm, "identifiable": cal.identifiable},
    )
    return jsonify(cal.to_dict())


@app.route("/api/calibrations", methods=["GET"])
def list_calibrations():
    return jsonify({"calibrations": store.list_calibrations()})


@app.route("/api/runs", methods=["GET"])
def list_runs():
    return jsonify({"runs": store.list_runs()})


@app.route("/api/events", methods=["GET"])
def list_events():
    return jsonify({"events": store.list_events()})


@app.route("/api/events/<event_id>", methods=["GET"])
def get_event_detail(event_id: str):
    ev = store.get_event(event_id)
    if ev is None:
        return jsonify({"error": f"Event '{event_id}' not found"}), 404
    return jsonify(ev)


@app.route("/api/events/<event_id>/evidence", methods=["POST"])
def add_event_evidence(event_id: str):
    ev = store.get_event(event_id)
    if ev is None:
        return jsonify({"error": f"Event '{event_id}' not found"}), 404
    body = request.get_json(silent=True) or {}
    measured_w1 = body.get("measured_outlet_volume_ml")
    measured_w3 = body.get("measured_w3_drain_volume_ml")
    source = str(body.get("source", "manual_scale"))

    store.add_evidence(
        evidence_id=f"EVD-{event_id}-{int(time.time() * 1000) % 100000}",
        event_id=event_id,
        source=source,
        value={
            "measured_outlet_volume_ml": measured_w1,
            "measured_w3_drain_volume_ml": measured_w3,
        },
        quality="valid",
    )
    updated = _analyze_run(
        ev["run_id"],
        measured_outlet_ml=float(measured_w1) if measured_w1 is not None else None,
        measured_w3_ml=float(measured_w3) if measured_w3 is not None else None,
    )
    return jsonify(updated)


@app.route("/api/replay", methods=["POST"])
def replay_run():
    body = request.get_json(silent=True) or {}
    source_run_id = body.get("run_id") or runtime_state["active_run_id"]
    if not source_run_id:
        return jsonify({"error": "No run_id provided or active"}), 400

    raw = store.get_run_raw_telemetry(source_run_id)
    if not raw:
        return jsonify({"error": f"No raw telemetry found for '{source_run_id}'"}), 404

    replay_id = f"RPL-{source_run_id}-{int(time.time()) % 10000}"
    pkts = [{**d, "run_id": replay_id, "source": "replay"} for d in raw]
    replay_packets(pkts, ingestor, playback_speed=0.0)

    runtime_state["mode"] = "replay"
    runtime_state["active_run_id"] = replay_id
    runtime_state["last_seen"] = time.time()

    analysis = _analyze_run(replay_id)
    store.update_run_status(replay_id, "completed", active_calibration.calibration_id)
    return jsonify(analysis)


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    eval_path = Path("models/evaluation_report.json")
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    tank_path = Path("models/tank_metrics.json")
    if tank_path.exists():
        with tank_path.open("r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No evaluation report generated yet; run benchmark.py"}), 404


@app.route("/api/pump_control", methods=["POST"])
def pump_control():
    body = request.get_json(silent=True) or {}
    cmd = str(request.args.get("command") or body.get("command") or "").upper()
    if cmd not in ("ON", "OFF"):
        return jsonify({"error": "Command must be ON or OFF"}), 400
    if cmd == "ON" and (not HARDWARE_PRESENT or not body.get("armed", False)):
        return jsonify({
            "error": "Pump ON disabled in simulation mode or without explicit hardware arming.",
            "mode": runtime_state["mode"],
        }), 403
    runtime_state["pump_command"] = cmd
    return jsonify({"status": "queued", "command": cmd, "mode": runtime_state["mode"]})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
