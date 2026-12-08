"""
Randomized Scenario Matrix (S00-S14) for AQUATRACE Three-Chamber Simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import RunMetadata, TelemetryFrame
from src.core.hydraulic_model import SimulationTruth
from src.simulation.three_chamber_sim import simulate_run, make_pulse_flow
from src.simulation.virtual_sensors import VirtualSensorConfig, generate_virtual_telemetry


SCENARIO_IDS = [
    "S00", "S01", "S02", "S03", "S04", "S05", "S06", "S07",
    "S08", "S09", "S10", "S11", "S12", "S13", "S14",
]

SCENARIO_TRUTH_MAP = {
    "S00": "normal",
    "S01": "local_withdrawal",
    "S02": "local_withdrawal",
    "S03": "background_withdrawal",
    "S04": "mixed_disturbance",
    "S05": "local_withdrawal",       # with VALVE-B conductances
    "S06": "sensor_fault",
    "S07": "sensor_fault",
    "S08": "sensor_fault",
    "S09": "local_withdrawal",       # command ON, no measured current
    "S10": "normal",                 # current ON, no hydraulic discharge
    "S11": "local_withdrawal",       # pump vs leak matched hydraulic effect
    "S12": "sub_noise",
    "S13": "sensor_fault",           # contaminated optical reading
    "S14": "normal",                 # fresh refill initial condition
}


@dataclass
class GeneratedScenarioRun:
    run_id: str
    scenario_id: str
    truth: SimulationTruth
    frames: List[TelemetryFrame]
    metadata: RunMetadata


def generate_scenario_run(
    scenario_id: str,
    run_id: str,
    seed: int,
    split: str = "train",
    config_id: Optional[str] = None,
    duration_s: float = 180.0,
    sample_dt_s: float = 1.0,
    stress_shift: bool = False,
) -> GeneratedScenarioRun:
    """
    Generate one physically feasible, seeded three-chamber scenario run.
    Overlapping durations and intensities are used so ML cannot cheat.
    """
    if scenario_id not in SCENARIO_TRUTH_MAP:
        raise ValueError(f"Unknown scenario_id '{scenario_id}'; expected one of {SCENARIO_IDS}")

    rng = np.random.default_rng(seed)

    # Chamber areas
    areas = (
        float(round(rng.uniform(145.0, 155.0), 1)),
        float(round(rng.uniform(145.0, 155.0), 1)),
        float(round(rng.uniform(145.0, 155.0), 1)),
    )

    # Valve configuration
    if config_id is None:
        config_id = "VALVE-B" if scenario_id == "S05" else "VALVE-A"

    if config_id == "VALVE-B" or stress_shift:
        g12 = float(round(rng.uniform(3.2, 5.5), 2))
        g23 = float(round(rng.uniform(1.6, 3.5), 2))
        v12_setting, v23_setting = "restricted", "low"
    else:
        g12 = float(round(rng.uniform(10.5, 13.5), 2))
        g23 = float(round(rng.uniform(5.8, 8.2), 2))
        v12_setting, v23_setting = "medium", "medium"

    # Initial levels
    base_h = float(round(rng.uniform(19.0, 24.0), 2))
    if scenario_id == "S14":
        # Fresh refill between runs (slight non-uniformity allowed)
        h0 = (
            float(round(base_h + rng.uniform(-0.4, 0.4), 2)),
            float(round(base_h + rng.uniform(-0.3, 0.3), 2)),
            float(round(base_h + rng.uniform(-0.4, 0.4), 2)),
        )
    else:
        h0 = (base_h, base_h, base_h)

    # Withdrawal schedules (overlapping intensities & durations across classes)
    start_s = float(round(rng.uniform(min(15.0, duration_s * 0.2), max(16.0, duration_s * 0.30)), 1))
    dur_s = float(round(rng.uniform(min(20.0, duration_s * 0.25), max(22.0, min(65.0, duration_s * 0.45))), 1))
    end_s = min(duration_s - 10.0, start_s + dur_s)
    if end_s <= start_s:
        end_s = min(duration_s - 2.0, start_s + 10.0)

    q_local = 0.0
    q_bg = 0.0
    instrumented_active = False
    cmd_override: Optional[bool] = None
    fault_mode = "none"
    fault_win = (start_s, end_s)

    if scenario_id in ("S01", "S02", "S05", "S09", "S11"):
        rate_l = float(round(rng.uniform(12.0, 24.0), 2))
        q_local = make_pulse_flow(start_s, end_s, rate_l, ramp_s=1.0)
        if scenario_id == "S01":
            instrumented_active = True
        elif scenario_id == "S02":
            instrumented_active = False
        elif scenario_id == "S05":
            instrumented_active = bool(rng.integers(0, 2))
        elif scenario_id == "S09":
            instrumented_active = True
            cmd_override = True
            fault_mode = "cmd_no_current"
        elif scenario_id == "S11":
            # Matched hydraulic effect: randomly pump-with-current or unmonitored leak
            instrumented_active = bool(seed % 2 == 0)
    elif scenario_id == "S03":
        rate_b = float(round(rng.uniform(10.0, 20.0), 2))
        q_bg = make_pulse_flow(start_s, end_s, rate_b, ramp_s=1.0)
    elif scenario_id == "S04":
        rate_l = float(round(rng.uniform(10.0, 18.0), 2))
        rate_b = float(round(rng.uniform(8.0, 16.0), 2))
        s2 = float(round(rng.uniform(min(15.0, duration_s * 0.2), max(16.0, duration_s * 0.35)), 1))
        e2 = min(duration_s - 10.0, s2 + float(round(rng.uniform(min(20.0, duration_s * 0.25), max(22.0, min(55.0, duration_s * 0.45))), 1)))
        if e2 <= s2:
            e2 = min(duration_s - 2.0, s2 + 10.0)
        q_local = make_pulse_flow(start_s, end_s, rate_l, ramp_s=1.0)
        q_bg = make_pulse_flow(s2, e2, rate_b, ramp_s=1.0)
        instrumented_active = bool(rng.integers(0, 2))
    elif scenario_id == "S06":
        fault_mode = "w1_spike"
    elif scenario_id == "S07":
        fault_mode = "w1_stuck"
        # Dynamic truth or stable truth; use mild background or redistribution so stuck differs
        h0 = (base_h + 1.0, base_h, base_h - 1.0)
    elif scenario_id == "S08":
        fault_mode = "w2_dropout"
    elif scenario_id == "S10":
        instrumented_active = True
        cmd_override = True  # current ON, no hydraulic discharge
    elif scenario_id == "S12":
        rate_l = float(round(rng.uniform(1.5, 3.0), 2))
        q_local = make_pulse_flow(start_s, start_s + float(rng.uniform(6.0, 10.0)), rate_l, ramp_s=0.5)
    elif scenario_id == "S13":
        fault_mode = "optical_fault"

    # Simulate physics
    truth = simulate_run(
        areas_cm2=areas,
        g12_cm2_s=g12,
        g23_cm2_s=g23,
        h0_cm=h0,
        q_local_ml_s=q_local,
        q_background_ml_s=q_bg,
        duration_s=duration_s,
        sample_dt_s=sample_dt_s,
    )

    # Virtual sensors
    us_noise = float(round(rng.uniform(0.08, 0.18), 3))
    opt_noise = float(round(rng.uniform(0.05, 0.12), 3))
    opt_bias = float(round(rng.uniform(-0.15, 0.15), 3))
    vs_cfg = VirtualSensorConfig(
        node_id="AQUATRACE-SIM",
        run_id=run_id,
        source="simulator",
        datums_cm=(33.0, 33.0, 33.0),
        ultrasonic_noise_std_cm=us_noise,
        optical_noise_std_cm=opt_noise,
        optical_bias_cm=opt_bias,
        instrumented_pump_active=instrumented_active,
        pump_commanded_override=cmd_override,
        fault_mode=fault_mode,
        fault_window_s=fault_win,
        dropout_prob=0.005 if fault_mode == "none" else 0.01,
        spike_prob=0.003 if fault_mode == "none" else 0.005,
    )
    frames = generate_virtual_telemetry(truth, vs_cfg, seed=seed + 100000)

    metadata = RunMetadata(
        run_id=run_id,
        data_origin="synthetic",
        hydraulic_configuration_id=config_id,
        valve_12_setting=v12_setting,
        valve_23_setting=v23_setting,
        initial_h1_cm=h0[0],
        initial_h2_cm=h0[1],
        initial_h3_cm=h0[2],
        simulation_seed=seed,
        scenario_truth=SCENARIO_TRUTH_MAP[scenario_id],
        true_G12_cm2_s=g12,
        true_G23_cm2_s=g23,
        true_w1_volume_ml=round(truth.w1_collected_ml, 3),
        true_w3_volume_ml=round(truth.w3_collected_ml, 3),
        measurement_method="simulation_truth",
        split=split,
        notes=f"Scenario {scenario_id} (fault_mode={fault_mode})",
    )

    return GeneratedScenarioRun(
        run_id=run_id,
        scenario_id=scenario_id,
        truth=truth,
        frames=frames,
        metadata=metadata,
    )
