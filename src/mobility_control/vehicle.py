"""Transparent point-mass longitudinal vehicle model (SI units throughout).

This is an educational control plant, not a calibrated vehicle model. The force
balance follows standard longitudinal dynamics; parameter ranges are explicit
engineering assumptions and are randomized for robustness experiments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class VehicleParameters:
    mass_kg: float = 1500.0
    max_power_w: float = 105_000.0
    max_traction_force_n: float = 4_800.0
    max_brake_force_n: float = 9_000.0
    drag_area_m2: float = 0.65  # Cd multiplied by frontal area (m^2)
    rolling_resistance: float = 0.012
    air_density_kg_m3: float = 1.225
    gravity_mps2: float = 9.80665
    drivetrain_efficiency: float = 0.90
    max_speed_mps: float = 33.33
    max_accel_mps2: float = 2.8
    max_decel_mps2: float = 5.5
    throttle_time_constant_s: float = 0.25
    brake_time_constant_s: float = 0.18

    def validate(self) -> None:
        positive = [self.mass_kg, self.max_power_w, self.max_traction_force_n,
                    self.max_brake_force_n, self.drag_area_m2, self.air_density_kg_m3,
                    self.gravity_mps2, self.max_speed_mps, self.max_accel_mps2,
                    self.max_decel_mps2, self.throttle_time_constant_s,
                    self.brake_time_constant_s]
        if any(x <= 0 for x in positive):
            raise ValueError("Vehicle parameters that represent magnitudes must be positive")
        if not 0 < self.drivetrain_efficiency <= 1:
            raise ValueError("drivetrain_efficiency must be in (0, 1]")
        if not 0 <= self.rolling_resistance < 0.1:
            raise ValueError("rolling_resistance must be in [0, 0.1)")

    def to_dict(self) -> dict:
        return asdict(self)


class LongitudinalVehicle:
    """Lumped-mass longitudinal point-mass model with first-order actuator lag.

    Positive road grade means uphill. The wheel-force balance is
      m*a = F_drive - F_brake - F_aero - F_roll - F_grade.
    Engine force is limited by both peak force and power (F <= P / v).
    Brake energy is treated as dissipated; regeneration is not modelled.
    """

    def __init__(self, params: VehicleParameters, dt_s: float):
        params.validate()
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        self.params = params
        self.dt_s = float(dt_s)
        self.speed_mps = 0.0
        self.acceleration_mps2 = 0.0
        self.distance_m = 0.0
        self.throttle_actual = 0.0
        self.brake_actual = 0.0
        self.last_forces: dict[str, float] = {}

    def reset(self, speed_mps: float = 0.0) -> None:
        self.speed_mps = float(min(max(speed_mps, 0.0), self.params.max_speed_mps))
        self.acceleration_mps2 = 0.0
        self.distance_m = 0.0
        self.throttle_actual = 0.0
        self.brake_actual = 0.0
        self.last_forces = {}

    def road_loads(self, speed_mps: float, grade_pct: float) -> dict[str, float]:
        p = self.params
        theta = math.atan(float(grade_pct) / 100.0)
        v = max(0.0, float(speed_mps))
        aero = 0.5 * p.air_density_kg_m3 * p.drag_area_m2 * v * v
        rolling = (p.rolling_resistance * p.mass_kg * p.gravity_mps2
                   * math.cos(theta)) if v > 1e-8 else 0.0
        grade = p.mass_kg * p.gravity_mps2 * math.sin(theta)
        return {"aero_force_n": aero, "rolling_force_n": rolling,
                "grade_force_n": grade}

    def step(self, signed_command: float, grade_pct: float) -> dict[str, float]:
        """Apply a signed normalized command in [-1, 1], positive=drive, negative=brake."""
        u = float(max(-1.0, min(1.0, signed_command)))
        throttle_cmd = max(0.0, u)
        brake_cmd = max(0.0, -u)
        p = self.params
        alpha_t = self.dt_s / (p.throttle_time_constant_s + self.dt_s)
        alpha_b = self.dt_s / (p.brake_time_constant_s + self.dt_s)
        self.throttle_actual += alpha_t * (throttle_cmd - self.throttle_actual)
        self.brake_actual += alpha_b * (brake_cmd - self.brake_actual)

        loads = self.road_loads(self.speed_mps, grade_pct)
        # Avoid singularity at standstill; peak force is the low-speed limit.
        power_limited_force = p.max_power_w / max(self.speed_mps, 1.0)
        drive_force = self.throttle_actual * min(p.max_traction_force_n, power_limited_force)
        brake_force = self.brake_actual * p.max_brake_force_n
        net_force = (drive_force - brake_force - loads["aero_force_n"]
                     - loads["rolling_force_n"] - loads["grade_force_n"])
        raw_acc = net_force / p.mass_kg
        acceleration = min(p.max_accel_mps2, max(-p.max_decel_mps2, raw_acc))
        old_speed = self.speed_mps
        new_speed = min(p.max_speed_mps, max(0.0, old_speed + acceleration * self.dt_s))
        # Report realized acceleration after enforcing physical speed boundaries.
        realized_acc = (new_speed - old_speed) / self.dt_s
        distance_increment = 0.5 * (old_speed + new_speed) * self.dt_s
        self.distance_m += distance_increment
        self.speed_mps = new_speed
        self.acceleration_mps2 = realized_acc

        wheel_power_w = drive_force * old_speed
        propulsion_energy_j = max(0.0, wheel_power_w) * self.dt_s / p.drivetrain_efficiency
        dissipated_brake_energy_j = brake_force * old_speed * self.dt_s
        self.last_forces = {
            **loads, "drive_force_n": drive_force, "brake_force_n": brake_force,
            "net_force_n": net_force, "raw_acceleration_mps2": raw_acc,
        }
        return {
            "speed_mps": self.speed_mps,
            "acceleration_mps2": self.acceleration_mps2,
            "distance_m": self.distance_m,
            "throttle_actual": self.throttle_actual,
            "brake_actual": self.brake_actual,
            "propulsion_energy_j": propulsion_energy_j,
            "dissipated_brake_energy_j": dissipated_brake_energy_j,
            **self.last_forces,
        }
