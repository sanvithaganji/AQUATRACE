"""
Synthetic Dataset Generator CLI for AQUATRACE Three-Chamber Prototype.

Usage:
    python -m src.simulation.generate_dataset --runs 200 --seed 42 --out data/prototype/synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from src.simulation.scenarios import SCENARIO_IDS, generate_scenario_run


TELEMETRY_CSV_FIELDS = [
    "schema_version",
    "source",
    "node_id",
    "run_id",
    "sequence",
    "elapsed_ms",
    "w1_distance_cm",
    "w2_distance_cm",
    "w3_distance_cm",
    "w1_optical_level_cm",
    "air_temperature_c",
    "pump_current_a",
    "pump_voltage_v",
    "pump_commanded_on",
    "pump_safe_level",
    "sensor_valid_json",
]


def write_generated_run(out_dir: Path, run) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Telemetry CSV (no hidden truth labels!)
    telemetry_path = out_dir / f"{run.run_id}.telemetry.csv"
    with telemetry_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TELEMETRY_CSV_FIELDS)
        writer.writeheader()
        for fr in run.frames:
            writer.writerow({
                "schema_version": fr.schema_version,
                "source": fr.source,
                "node_id": fr.node_id,
                "run_id": fr.run_id,
                "sequence": fr.sequence,
                "elapsed_ms": fr.elapsed_ms,
                "w1_distance_cm": "" if fr.w1_distance_cm is None else fr.w1_distance_cm,
                "w2_distance_cm": "" if fr.w2_distance_cm is None else fr.w2_distance_cm,
                "w3_distance_cm": "" if fr.w3_distance_cm is None else fr.w3_distance_cm,
                "w1_optical_level_cm": "" if fr.w1_optical_level_cm is None else fr.w1_optical_level_cm,
                "air_temperature_c": "" if fr.air_temperature_c is None else fr.air_temperature_c,
                "pump_current_a": "" if fr.pump_current_a is None else fr.pump_current_a,
                "pump_voltage_v": "" if fr.pump_voltage_v is None else fr.pump_voltage_v,
                "pump_commanded_on": "" if fr.pump_commanded_on is None else int(fr.pump_commanded_on),
                "pump_safe_level": "" if fr.pump_safe_level is None else int(fr.pump_safe_level),
                "sensor_valid_json": json.dumps(fr.sensor_valid, sort_keys=True),
            })

    # 2. Truth JSON (eval only)
    truth_path = out_dir / f"{run.run_id}.truth.json"
    with truth_path.open("w", encoding="utf-8") as f:
        json.dump({
            "run_id": run.run_id,
            "scenario_id": run.scenario_id,
            "scenario_truth": run.metadata.scenario_truth,
            "true_G12_cm2_s": run.metadata.true_G12_cm2_s,
            "true_G23_cm2_s": run.metadata.true_G23_cm2_s,
            "true_w1_volume_ml": run.metadata.true_w1_volume_ml,
            "true_w3_volume_ml": run.metadata.true_w3_volume_ml,
            "areas_cm2": list(run.truth.areas_cm2),
            "conservation_diagnostics": run.truth.conservation_diagnostics,
        }, f, indent=2)

    # 3. Summary JSON (geometry, seed, provenance)
    summary_path = out_dir / f"{run.run_id}.summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(run.metadata.to_dict(), f, indent=2)

    return {
        "run_id": run.run_id,
        "config_id": run.metadata.hydraulic_configuration_id,
        "scenario": run.scenario_id,
        "seed": run.metadata.simulation_seed,
        "split": run.metadata.split,
        "source": "synthetic",
        "duration_s": float(run.truth.time_s[-1] - run.truth.time_s[0]),
        "sample_count": len(run.frames),
    }


def generate_dataset(
    num_runs: int = 200,
    seed: int = 42,
    out_dir: str = "data/prototype/synthetic",
    duration_s: float = 180.0,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    # Whole-run splits: 10% calibration, 50% train, 20% validation, 20% test
    for idx in range(num_runs):
        frac = idx / max(1, num_runs)
        if frac < 0.10:
            split = "calibration"
            scenario_id = "S01" if idx % 2 == 0 else "S03"
        elif frac < 0.60:
            split = "train"
            scenario_id = SCENARIO_IDS[idx % len(SCENARIO_IDS)]
        elif frac < 0.80:
            split = "validation"
            scenario_id = SCENARIO_IDS[(idx * 3) % len(SCENARIO_IDS)]
        else:
            split = "test"
            scenario_id = SCENARIO_IDS[(idx * 7) % len(SCENARIO_IDS)]

        run_id = f"SIM-{idx + 1:04d}"
        run_seed = seed * 10000 + idx + 1
        stress = (split == "test" and idx % 5 == 0)

        run = generate_scenario_run(
            scenario_id=scenario_id,
            run_id=run_id,
            seed=run_seed,
            split=split,
            duration_s=duration_s,
            stress_shift=stress,
        )
        row = write_generated_run(out_path, run)
        manifest_rows.append(row)

    manifest_path = out_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_id", "config_id", "scenario", "seed", "split", "source", "duration_s", "sample_count"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AQUATRACE 3-chamber synthetic dataset.")
    parser.add_argument("--runs", type=int, default=200, help="Number of independent runs to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--out", type=str, default="data/prototype/synthetic", help="Output directory.")
    parser.add_argument("--duration", type=float, default=180.0, help="Run duration in seconds.")
    args = parser.parse_args()

    manifest = generate_dataset(
        num_runs=args.runs,
        seed=args.seed,
        out_dir=args.out,
        duration_s=args.duration,
    )
    print(f"Generated {args.runs} synthetic runs. Manifest: {manifest}")


if __name__ == "__main__":
    main()
