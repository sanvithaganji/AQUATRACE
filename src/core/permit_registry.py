"""
Phase 11: Demonstration Permit and Authorization Registry.

Strictly a post-analysis demonstration check (never a detector input feature,
and never claims legal/regulatory violation).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from src.storage.sqlite_store import SQLiteStore, utc_now_iso


@dataclass
class PermitCheckResult:
    event_id: str
    permit_id: Optional[str]
    verified_volume_ml: Optional[float]
    conclusion: str  # within_demo_allowance | potential_exceedance_for_demo_review | cannot_assess
    rationale: str
    is_demo: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_default_demo_permit(store: SQLiteStore) -> None:
    with store.connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO permit_rules (
                permit_id, well_id, valid_from, valid_to, allowed_volume_ml,
                allowed_start_time, allowed_end_time, source, is_demo
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "DEMO-PERMIT-W1-001",
                "W1",
                "2026-01-01T00:00:00Z",
                "2027-12-31T23:59:59Z",
                500.0,
                "06:00",
                "18:00",
                "demonstration_placeholder_only",
                1,
            ),
        )


def evaluate_demo_permit(
    store: SQLiteStore,
    event_id: str,
    hydraulic_class: str,
    cause_verification: str,
    estimated_volume_ml: Optional[float],
    uncertainty_ml: Optional[float] = None,
    well_id: str = "W1",
) -> PermitCheckResult:
    """
    Evaluate a post-analysis demo permit check.
    If hydraulic class is uncertain or volume is unreliable/unavailable,
    returns `cannot_assess`.
    """
    ensure_default_demo_permit(store)
    with store.connect() as conn:
        row = conn.execute(
            "SELECT * FROM permit_rules WHERE well_id = ? LIMIT 1", (well_id,)
        ).fetchone()

    if row is None:
        res = PermitCheckResult(
            event_id=event_id,
            permit_id=None,
            verified_volume_ml=estimated_volume_ml,
            conclusion="cannot_assess",
            rationale="No demonstration permit record found for well.",
        )
    elif hydraulic_class not in ("probable_local_withdrawal", "probable_mixed") or estimated_volume_ml is None:
        res = PermitCheckResult(
            event_id=event_id,
            permit_id=row["permit_id"],
            verified_volume_ml=estimated_volume_ml,
            conclusion="cannot_assess",
            rationale=f"Hydraulic class '{hydraulic_class}' or missing volume cannot be assessed against allowance.",
        )
    else:
        allowed = float(row["allowed_volume_ml"])
        unc = float(uncertainty_ml or 0.0)
        if estimated_volume_ml - unc > allowed:
            conclusion = "potential_exceedance_for_demo_review"
            rationale = (
                f"Estimated volume ({estimated_volume_ml:.1f} ± {unc:.1f} mL) exceeds "
                f"demo allowance ({allowed:.1f} mL). Cause status: {cause_verification}."
            )
        elif estimated_volume_ml + unc <= allowed:
            conclusion = "within_demo_allowance"
            rationale = (
                f"Estimated volume ({estimated_volume_ml:.1f} ± {unc:.1f} mL) is within "
                f"demo allowance ({allowed:.1f} mL)."
            )
        else:
            conclusion = "cannot_assess"
            rationale = (
                f"Estimated volume ({estimated_volume_ml:.1f} ± {unc:.1f} mL) overlaps "
                f"demo allowance ({allowed:.1f} mL) within uncertainty."
            )

        res = PermitCheckResult(
            event_id=event_id,
            permit_id=row["permit_id"],
            verified_volume_ml=estimated_volume_ml,
            conclusion=conclusion,
            rationale=rationale,
        )

    with store.connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO permit_checks (
                check_id, event_id, permit_id, verified_volume_ml, conclusion, rationale, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"CHK-{event_id}",
                res.event_id,
                res.permit_id,
                res.verified_volume_ml,
                res.conclusion,
                res.rationale,
                utc_now_iso(),
            ),
        )
    return res
