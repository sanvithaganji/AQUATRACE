"""
Canonical Telemetry, Metadata, Health, Calibration, and Decision Contracts
for the AQUATRACE Three-Chamber Prototype.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Literal, Any, Tuple
import math


SCHEMA_VERSION = "1.0"
VALID_SOURCES = ("simulator", "esp32_wifi", "esp32_usb", "replay")
VALID_SENSOR_STATES = ("valid", "suspect", "invalid", "not_available")
VALID_HYDRAULIC_CLASSES = (
    "normal",
    "probable_local_withdrawal",
    "probable_background_withdrawal",
    "probable_mixed",
    "sensor_suspect",
    "indeterminate",
)
VALID_CAUSE_VERIFICATIONS = (
    "unverified",
    "instrumented_electrical_activity_detected",
    "measured_discharge_corroborated",
    "inconsistent_evidence",
    "unavailable",
)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _opt_float(data: Dict[str, Any], key: str) -> Optional[float]:
    val = data.get(key)
    if val is None:
        return None
    if not _is_finite_number(val):
        raise ValueError(f"Field '{key}' must be a finite number or null, got {val!r}")
    return float(val)


def _opt_bool(data: Dict[str, Any], key: str) -> Optional[bool]:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ValueError(f"Field '{key}' must be a boolean or null, got {val!r}")
    return val


@dataclass
class TelemetryFrame:
    """
    Canonical telemetry packet shared identically by simulator, replay,
    ESP32 Wi-Fi HTTP POST, and ESP32 USB serial ingestion.
    """
    schema_version: str
    source: Literal["simulator", "esp32_wifi", "esp32_usb", "replay"]
    node_id: str
    run_id: str
    sequence: int
    elapsed_ms: int
    w1_distance_cm: Optional[float] = None
    w2_distance_cm: Optional[float] = None
    w3_distance_cm: Optional[float] = None
    w1_optical_level_cm: Optional[float] = None
    air_temperature_c: Optional[float] = None
    pump_current_a: Optional[float] = None
    pump_voltage_v: Optional[float] = None
    pump_commanded_on: Optional[bool] = None
    pump_safe_level: Optional[bool] = None
    sensor_valid: Dict[str, bool] = field(default_factory=dict)
    received_at_utc: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TelemetryFrame":
        if not isinstance(data, dict):
            raise ValueError("Telemetry packet must be a JSON object")

        schema_version = str(data.get("schema_version", ""))
        if not schema_version:
            raise ValueError("Missing required field 'schema_version'")
        major = schema_version.split(".")[0]
        if major != "1":
            raise ValueError(f"Incompatible schema_version '{schema_version}'; expected 1.x")

        source = data.get("source")
        if source not in VALID_SOURCES:
            raise ValueError(f"Invalid source '{source}'; must be one of {VALID_SOURCES}")

        node_id = data.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("Missing or invalid 'node_id'")

        run_id = data.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Missing or invalid 'run_id'")

        seq = data.get("sequence")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError(f"'sequence' must be a non-negative integer, got {seq!r}")

        elapsed_ms = data.get("elapsed_ms")
        if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, int) or elapsed_ms < 0:
            raise ValueError(f"'elapsed_ms' must be a non-negative integer, got {elapsed_ms!r}")

        sensor_valid_raw = data.get("sensor_valid") or {}
        if not isinstance(sensor_valid_raw, dict):
            raise ValueError("'sensor_valid' must be a dict if provided")
        sensor_valid = {str(k): bool(v) for k, v in sensor_valid_raw.items()}

        return cls(
            schema_version=schema_version,
            source=source,
            node_id=node_id.strip(),
            run_id=run_id.strip(),
            sequence=seq,
            elapsed_ms=elapsed_ms,
            w1_distance_cm=_opt_float(data, "w1_distance_cm"),
            w2_distance_cm=_opt_float(data, "w2_distance_cm"),
            w3_distance_cm=_opt_float(data, "w3_distance_cm"),
            w1_optical_level_cm=_opt_float(data, "w1_optical_level_cm"),
            air_temperature_c=_opt_float(data, "air_temperature_c"),
            pump_current_a=_opt_float(data, "pump_current_a"),
            pump_voltage_v=_opt_float(data, "pump_voltage_v"),
            pump_commanded_on=_opt_bool(data, "pump_commanded_on"),
            pump_safe_level=_opt_bool(data, "pump_safe_level"),
            sensor_valid=sensor_valid,
            received_at_utc=data.get("received_at_utc"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunMetadata:
    """
    Experiment metadata stored separately from live telemetry.
    Ground-truth fields (true_*, scenario_truth) must never be fed into blind inference.
    """
    run_id: str
    data_origin: Literal["synthetic", "hardware", "replay"]
    hydraulic_configuration_id: str
    valve_12_setting: str
    valve_23_setting: str
    initial_h1_cm: float
    initial_h2_cm: float
    initial_h3_cm: float
    simulation_seed: Optional[int] = None
    scenario_truth: Optional[str] = None
    start_time_utc: Optional[str] = None
    calibration_id: Optional[str] = None
    true_G12_cm2_s: Optional[float] = None
    true_G23_cm2_s: Optional[float] = None
    true_w1_volume_ml: Optional[float] = None
    true_w3_volume_ml: Optional[float] = None
    actual_w1_volume_ml: Optional[float] = None
    actual_w3_volume_ml: Optional[float] = None
    measurement_method: str = "simulation_truth"
    split: str = "unspecified"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SensorHealthReport:
    run_id: str
    validity: Dict[str, str]
    flags: List[str]
    repair_fraction: float
    usable_for_hydraulic_fit: bool
    usable_for_volume_estimate: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SiteCalibration:
    calibration_id: str
    configuration_id: str
    source: str
    area_cm2: Tuple[float, float, float]
    g12_cm2_s: float
    g23_cm2_s: float
    calibration_runs: List[str]
    validation_runs: List[str]
    training_rmse_cm: float
    validation_rmse_cm: Optional[float]
    identifiable: bool
    created_at_utc: str
    model_type: str = "linear_3_chamber"
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "configuration_id": self.configuration_id,
            "source": self.source,
            "model_type": self.model_type,
            "area_cm2": {
                "W1": self.area_cm2[0],
                "W2": self.area_cm2[1],
                "W3": self.area_cm2[2],
            },
            "G12_cm2_s": self.g12_cm2_s,
            "G23_cm2_s": self.g23_cm2_s,
            "calibration_runs": self.calibration_runs,
            "validation_runs": self.validation_runs,
            "training_rmse_cm": self.training_rmse_cm,
            "validation_rmse_cm": self.validation_rmse_cm,
            "identifiable": self.identifiable,
            "created_at_utc": self.created_at_utc,
            "diagnostics": self.diagnostics,
        }


@dataclass
class HypothesisScore:
    id: str
    fit_score: float
    rank: int
    rmse_cm: float = 0.0
    estimated_ql_ml_s: float = 0.0
    estimated_qb_ml_s: float = 0.0


@dataclass
class HypothesisResult:
    run_id: str
    hydraulic_class: str
    decision_status: str
    hypotheses: List[Dict[str, Any]]
    confidence_kind: str
    cause_verification: str
    sensor_quality: str
    calibration_id: Optional[str]
    model_version: str
    reason_codes: List[str]
    recommended_evidence: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
