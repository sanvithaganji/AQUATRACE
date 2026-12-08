"""
Virtual Sensor Layer for AQUATRACE Three-Chamber Simulator.

Converts ground-truth hydraulic trajectories (`SimulationTruth`) into
device-like `TelemetryFrame` packets with independent noise, bias,
resolution quantization, dropouts, spikes, stuck sensors, and
instrumented pump current readings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import SCHEMA_VERSION, TelemetryFrame
from src.core.hydraulic_model import SimulationTruth


@dataclass
class VirtualSensorConfig:
    node_id: str = "AQUATRACE-SIM"
    run_id: str = "SIM-0001"
    source: str = "simulator"
    datums_cm: Tuple[float, float, float] = (33.0, 33.0, 33.0)
    ultrasonic_noise_std_cm: float = 0.12
    ultrasonic_biases_cm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ultrasonic_resolution_cm: float = 0.05
    dropout_prob: float = 0.01
    spike_prob: float = 0.005
    optical_enabled: bool = True
    optical_noise_std_cm: float = 0.08
    optical_bias_cm: float = 0.0
    optical_float_offset_cm: float = 0.0
    air_temperature_c: float = 27.0
    current_idle_a: float = 0.02
    current_active_a: float = 0.44
    current_noise_a: float = 0.015
    voltage_nominal_v: float = 11.9
    instrumented_pump_active: bool = True
    pump_commanded_override: Optional[bool] = None
    fault_mode: str = "none"  # none | w1_spike | w1_stuck | w2_dropout | optical_fault
    fault_window_s: Tuple[float, float] = (30.0, 90.0)


def generate_virtual_telemetry(
    truth: SimulationTruth,
    cfg: VirtualSensorConfig,
    seed: int = 42,
) -> List[TelemetryFrame]:
    """
    Transform `SimulationTruth` into canonical `TelemetryFrame` packets.
    Ultrasonic and optical channels use independent RNG streams.
    """
    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(4)
    rng_us = np.random.default_rng(child_seeds[0])
    rng_opt = np.random.default_rng(child_seeds[1])
    rng_cur = np.random.default_rng(child_seeds[2])
    rng_flt = np.random.default_rng(child_seeds[3])

    t_arr = truth.time_s
    n = len(t_arr)
    levels = [truth.h1_cm, truth.h2_cm, truth.h3_cm]

    # Pre-generate independent ultrasonic distances
    dists: List[List[Optional[float]]] = [[None] * n, [None] * n, [None] * n]
    us_valid: List[List[bool]] = [[True] * n, [True] * n, [True] * n]

    stuck_val: Optional[float] = None
    f_start, f_end = cfg.fault_window_s

    for ch in range(3):
        datum = cfg.datums_cm[ch]
        bias = cfg.ultrasonic_biases_cm[ch]
        for i in range(n):
            t = float(t_arr[i])
            true_d = datum - float(levels[ch][i])
            noisy_d = true_d + bias + float(rng_us.normal(0.0, cfg.ultrasonic_noise_std_cm))
            noisy_d = round(noisy_d / cfg.ultrasonic_resolution_cm) * cfg.ultrasonic_resolution_cm

            # Random dropout
            if rng_flt.random() < cfg.dropout_prob:
                dists[ch][i] = None
                us_valid[ch][i] = False
                continue

            # Random isolated spike
            if rng_flt.random() < cfg.spike_prob:
                noisy_d += float(rng_flt.choice([-1.0, 1.0]) * rng_flt.uniform(4.0, 9.0))

            # Injected scenario faults
            if f_start <= t <= f_end:
                if ch == 0 and cfg.fault_mode == "w1_spike" and i % 4 == 0:
                    noisy_d += float(rng_flt.uniform(5.0, 10.0))
                elif ch == 0 and cfg.fault_mode == "w1_stuck":
                    if stuck_val is None:
                        stuck_val = round(noisy_d, 2)
                    noisy_d = stuck_val
                elif ch == 1 and cfg.fault_mode == "w2_dropout":
                    dists[ch][i] = None
                    us_valid[ch][i] = False
                    continue

            noisy_d = max(0.5, round(noisy_d, 2))
            dists[ch][i] = noisy_d

    # Independent W1 optical float level
    opt_levels: List[Optional[float]] = [None] * n
    opt_valid: List[bool] = [False] * n
    if cfg.optical_enabled:
        for i in range(n):
            t = float(t_arr[i])
            val = float(truth.h1_cm[i]) + cfg.optical_bias_cm + cfg.optical_float_offset_cm
            val += float(rng_opt.normal(0.0, cfg.optical_noise_std_cm))
            if cfg.fault_mode == "optical_fault" and f_start <= t <= f_end:
                val += float(rng_opt.uniform(3.5, 6.5))
            opt_levels[i] = round(max(0.0, val), 2)
            opt_valid[i] = True

    frames: List[TelemetryFrame] = []
    for i in range(n):
        t = float(t_arr[i])
        elapsed_ms = int(round((t - float(t_arr[0])) * 1000.0))
        ql_now = float(truth.q_local_ml_s[i])
        pump_phys_on = ql_now > 0.5

        if cfg.pump_commanded_override is not None:
            cmd_on = bool(cfg.pump_commanded_override)
        else:
            cmd_on = bool(pump_phys_on and cfg.instrumented_pump_active)

        # Current reading reflects the INSTRUMENTED pump only
        if cfg.instrumented_pump_active and (pump_phys_on or cfg.pump_commanded_override is True):
            # If command override is True but no real flow (e.g. S09 vs S10), allow caller control via fault_mode
            if cfg.fault_mode == "cmd_no_current":
                cur_mean = cfg.current_idle_a
            else:
                cur_mean = cfg.current_active_a
        else:
            cur_mean = cfg.current_idle_a

        pump_current = round(max(0.0, cur_mean + float(rng_cur.normal(0.0, cfg.current_noise_a))), 3)
        pump_voltage = round(cfg.voltage_nominal_v + float(rng_cur.normal(0.0, 0.05)), 2)
        air_temp = round(cfg.air_temperature_c + float(rng_cur.normal(0.0, 0.1)), 2)
        safe_lvl = bool(truth.h1_cm[i] > 2.0)

        frame = TelemetryFrame(
            schema_version=SCHEMA_VERSION,
            source=cfg.source,  # type: ignore[arg-type]
            node_id=cfg.node_id,
            run_id=cfg.run_id,
            sequence=i,
            elapsed_ms=elapsed_ms,
            w1_distance_cm=dists[0][i],
            w2_distance_cm=dists[1][i],
            w3_distance_cm=dists[2][i],
            w1_optical_level_cm=opt_levels[i],
            air_temperature_c=air_temp,
            pump_current_a=pump_current,
            pump_voltage_v=pump_voltage,
            pump_commanded_on=cmd_on,
            pump_safe_level=safe_lvl,
            sensor_valid={
                "w1_ultrasonic": us_valid[0][i],
                "w2_ultrasonic": us_valid[1][i],
                "w3_ultrasonic": us_valid[2][i],
                "w1_optical": opt_valid[i],
                "temperature": True,
                "pump_current": True,
            },
        )
        frames.append(frame)

    return frames
