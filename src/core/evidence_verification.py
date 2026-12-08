"""
Phase 10: Adaptive Evidence & Cause Verification Engine.

Strictly separates hydraulic conclusion from physical cause verification.
Tracks before-evidence and after-evidence decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import numpy as np

from src.core.schemas import HypothesisResult, SensorHealthReport, TelemetryFrame


@dataclass
class VerificationOutcome:
    before_evidence_cause: str
    after_evidence_cause: str
    decision_status: str
    recommended_next_evidence: Optional[str]
    evidence_summary: Dict[str, Any]
    rationale: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_cause_with_evidence(
    hypothesis_result: HypothesisResult,
    health: SensorHealthReport,
    frames: List[TelemetryFrame],
    measured_outlet_volume_ml: Optional[float] = None,
    measured_w3_drain_volume_ml: Optional[float] = None,
    current_active_threshold_a: float = 0.15,
) -> VerificationOutcome:
    """
    Apply deterministic evidence rules (Section 17.2) to separate
    hydraulic observations from physical cause corroboration.
    """
    h_class = hypothesis_result.hydraulic_class
    before_cause = hypothesis_result.cause_verification
    rationale: List[str] = []

    # Check monitored pump current from valid frames
    cur_vals = [f.pump_current_a for f in frames if f.pump_current_a is not None]
    has_current_sensor = health.validity.get("pump_current") == "valid" and len(cur_vals) > 0
    max_current_a = float(max(cur_vals)) if cur_vals else 0.0
    current_detected = has_current_sensor and (max_current_a >= current_active_threshold_a)

    opt_state = health.validity.get("w1_optical", "not_available")
    optical_agrees = opt_state == "valid"
    optical_disagrees = "W1_LEVEL_DISAGREEMENT" in health.flags

    ev_summary = {
        "w1_optical_state": opt_state,
        "pump_current_available": has_current_sensor,
        "max_pump_current_a": round(max_current_a, 3) if has_current_sensor else None,
        "instrumented_current_detected": current_detected,
        "measured_outlet_volume_ml": measured_outlet_volume_ml,
        "measured_w3_drain_volume_ml": measured_w3_drain_volume_ml,
    }

    # Rule 8 & Rule 1: Sensor discrepancy or bad ultrasonic quality
    if h_class == "sensor_suspect" or optical_disagrees:
        if current_detected:
            rationale.append("W1 sensor discrepancy detected while monitored pump current is active; do not suppress fault investigation.")
            return VerificationOutcome(
                before_evidence_cause=before_cause,
                after_evidence_cause="inconsistent_evidence",
                decision_status="provisional",
                recommended_next_evidence="manual_ruler_level_check",
                evidence_summary=ev_summary,
                rationale=rationale,
            )
        rationale.append("Ultrasonic/optical sensor quality degraded; request manual ruler or optical check.")
        return VerificationOutcome(
            before_evidence_cause=before_cause,
            after_evidence_cause="unavailable",
            decision_status="provisional",
            recommended_next_evidence="manual_ruler_level_check",
            evidence_summary=ev_summary,
            rationale=rationale,
        )

    # Normal hydraulic state
    if h_class == "normal":
        if current_detected:
            rationale.append("Monitored pump current detected without corresponding hydraulic drawdown.")
            return VerificationOutcome(
                before_evidence_cause=before_cause,
                after_evidence_cause="inconsistent_evidence",
                decision_status="provisional",
                recommended_next_evidence="check_pump_prime_and_outlet",
                evidence_summary=ev_summary,
                rationale=rationale,
            )
        rationale.append("No unexplained hydraulic disturbance detected.")
        return VerificationOutcome(
            before_evidence_cause=before_cause,
            after_evidence_cause="unverified",
            decision_status="settled",
            recommended_next_evidence=None,
            evidence_summary=ev_summary,
            rationale=rationale,
        )

    # Indeterminate hydraulic state
    if h_class == "indeterminate":
        rationale.append("Hydraulic hypotheses are not sufficiently separated; additional evidence required.")
        return VerificationOutcome(
            before_evidence_cause=before_cause,
            after_evidence_cause="unverified",
            decision_status="provisional",
            recommended_next_evidence="measure_outlet_discharge_and_check_valves",
            evidence_summary=ev_summary,
            rationale=rationale,
        )

    # Local or mixed withdrawal
    if h_class in ("probable_local_withdrawal", "probable_mixed"):
        # Rule 4: Independently measured outlet discharge is strongest corroboration
        if measured_outlet_volume_ml is not None and measured_outlet_volume_ml > 20.0:
            rationale.append(f"Measured outlet discharge ({measured_outlet_volume_ml:.1f} mL) corroborates local withdrawal.")
            if current_detected:
                rationale.append("Instrumented pump current also detected.")
            return VerificationOutcome(
                before_evidence_cause=before_cause,
                after_evidence_cause="measured_discharge_corroborated",
                decision_status="corroborated",
                recommended_next_evidence=None if optical_agrees else "verify_w1_optical",
                evidence_summary=ev_summary,
                rationale=rationale,
            )

        # Rule 3: Current detected, but no measured outlet discharge yet
        if current_detected:
            rationale.append("Instrumented pump electrical activity detected, but outlet discharge not yet measured.")
            return VerificationOutcome(
                before_evidence_cause=before_cause,
                after_evidence_cause="instrumented_electrical_activity_detected",
                decision_status="provisional",
                recommended_next_evidence="measure_outlet_discharge",
                evidence_summary=ev_summary,
                rationale=rationale,
            )

        # Rule 5: Local withdrawal without instrumented current -> cause unverified (NOT leak, NOT no pump)
        rationale.append("Local withdrawal observed hydraulically without instrumented pump current; cause remains unverified.")
        rec = "measure_outlet_discharge" if optical_agrees else "verify_w1_optical"
        return VerificationOutcome(
            before_evidence_cause=before_cause,
            after_evidence_cause="unverified",
            decision_status="provisional",
            recommended_next_evidence=rec,
            evidence_summary=ev_summary,
            rationale=rationale,
        )

    # Background W3 withdrawal
    if h_class == "probable_background_withdrawal":
        if measured_w3_drain_volume_ml is not None and measured_w3_drain_volume_ml > 20.0:
            rationale.append(f"Measured W3 drain volume ({measured_w3_drain_volume_ml:.1f} mL) corroborates background disturbance.")
            return VerificationOutcome(
                before_evidence_cause=before_cause,
                after_evidence_cause="measured_discharge_corroborated",
                decision_status="corroborated",
                recommended_next_evidence=None,
                evidence_summary=ev_summary,
                rationale=rationale,
            )
        rationale.append("W3-leading background disturbance detected; verify W3 drain vessel.")
        return VerificationOutcome(
            before_evidence_cause=before_cause,
            after_evidence_cause="unverified",
            decision_status="provisional",
            recommended_next_evidence="measure_w3_drain_volume",
            evidence_summary=ev_summary,
            rationale=rationale,
        )

    return VerificationOutcome(
        before_evidence_cause=before_cause,
        after_evidence_cause="unverified",
        decision_status="provisional",
        recommended_next_evidence="manual_inspection",
        evidence_summary=ev_summary,
        rationale=["Fallback verification state."],
    )
