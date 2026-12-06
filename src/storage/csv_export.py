"""
CSV Audit Export Utilities for AQUATRACE.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Dict, Any


def export_processed_to_csv(rows: List[Dict[str, Any]], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "node_id", "run_id", "sequence", "elapsed_ms",
        "h1_cm", "h2_cm", "h3_cm", "h1_optical_cm", "pump_current_a",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return path
