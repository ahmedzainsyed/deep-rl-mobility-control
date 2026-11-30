"""Gymnasium-compatible longitudinal vehicle speed-control environment."""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM_AVAILABLE = True
except ImportError:  # Allows local physics/training checks in restricted environments.
    GYMNASIUM_AVAILABLE = False
    class _FallbackEnv:
        def reset(self, *, seed=None, options=None):
            return None
    class _Box:
        def __init__(self, low, high, shape, dtype):
            self.low = np.broadcast_to(np.asarray(low, dtype=dtype), shape).copy()
            self.high = np.broadcast_to(np.asarray(high, dtype=dtype), shape).copy()
            self.shape, self.dtype = shape, dtype
        def contains(self, x):
            a = np.asarray(x)
            return a.shape == self.shape and a.dtype == self.dtype and np.all(a >= self.low) and np.all(a <= self.high)
    class _Discrete:
        def __init__(self, n): self.n = int(n)
        def contains(self, x): return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n
    class _Spaces: Box, Discrete = _Box, _Discrete
    class _Gym: Env = _FallbackEnv
    gym, spaces = _Gym(), _Spaces()

from .vehicle import LongitudinalVehicle, VehicleParameters

# Signed longitudinal command: negative brakes, positive drives.
ACTION_LEVELS = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
OBSERVATION_NAMES = [
    "speed_norm", "target_speed_norm", "speed_error_norm", "acceleration_norm",
    "road_grade_norm", "mass_offset_norm", "throttle_actual", "brake_actual",
    "previous_command", "drag_area_offset_norm", "rolling_resistance_offset_norm",
    "max_power_offset_norm", "max_brake_force_offset_norm",
]


class VehicleSpeedEnv(gym.Env):
    """Track one commanded speed per episode under randomized road/vehicle loads.

    A constant target per episode makes this a speed-regulation problem rather
    than trajectory planning. All randomized plant parameters are included as
    context in the observation, while measured channels retain small sensor noise.
    """
    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None, regime: str = "train"):
        super().__init__()
        self.cfg = config or {}
        self.sim = self.cfg.get("simulation", self.cfg)
        self.regime = regime
        self.dt_s = float(self.sim.get("dt_s", 0.1))
        self.episode_steps = int(self.sim.get("episode_steps", 180))
        self.max_speed = float(self.sim.get("max_speed_mps", 33.33))
        self.max_grade = 7.0
        self.sensor_noise_std = float(self.sim.get("sensor_noise_std", 0.005))
        self.action_space = spaces.Discrete(len(ACTION_LEVELS))
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(len(OBSERVATION_NAMES),), dtype=np.float32)
        # Gymnasium owns a read-only `np_random` property and initializes it
        # in `super().reset(seed=...)`. Only the offline fallback needs a local RNG.
        if not GYMNASIUM_AVAILABLE:
            self.np_random = np.random.default_rng()
        self.vehicle: LongitudinalVehicle | None = None
        self.params: VehicleParameters | None = None
        self.step_count = 0
        self.target_speed_mps = 0.0
        self.target_rate_mps2 = 0.0
        self.grade_pct = 0.0
        self.mass_kg = 1500.0
        self.previous_acceleration = 0.0
        self.previous_action = int(np.argmin(np.abs(ACTION_LEVELS)))
        self.previous_command = 0.0
        self.last_info: dict = {}

    def _sample_params(self) -> tuple[VehicleParameters, float, float]:
        rng = self.np_random
        ranges_key = "stress_randomization" if self.regime == "stress" else "domain_randomization"
        ranges = self.sim.get(ranges_key, self.sim.get("domain_randomization", {}))
        def sample(name, default):
            lo, hi = ranges.get(name, default)
            return float(rng.uniform(lo, hi))
        p = VehicleParameters(
            mass_kg=sample("mass_kg", [1200, 1800]),
            max_power_w=sample("max_power_kw", [85, 125]) * 1000,
            max_traction_force_n=float(self.sim.get("max_traction_force_n", 4800.0)),
            max_brake_force_n=sample("max_brake_force_n", [7500, 10500]),
            drag_area_m2=sample("drag_area_m2", [0.55, 0.75]),
            rolling_resistance=sample("rolling_resistance", [0.009, 0.015]),
            max_speed_mps=self.max_speed,
            max_accel_mps2=float(self.sim.get("max_accel_mps2", 2.8)),
            max_decel_mps2=float(self.sim.get("max_decel_mps2", 5.5)),
            throttle_time_constant_s=float(self.sim.get("actuator_throttle_tau_s", 0.25)),
            brake_time_constant_s=float(self.sim.get("actuator_brake_tau_s", 0.18)),
        )
        grade = sample("road_grade_pct", [-5, 5])
        return p, grade, p.mass_kg

    def _observation(self) -> np.ndarray:
        assert self.vehicle is not None and self.params is not None
        p = self.params
        vals = np.asarray([
            self.vehicle.speed_mps / self.max_speed,
            self.target_speed_mps / self.max_speed,
            (self.target_speed_mps - self.vehicle.speed_mps) / self.max_speed,
            self.vehicle.acceleration_mps2 / max(p.max_accel_mps2, p.max_decel_mps2),
            self.grade_pct / self.max_grade,
            (self.mass_kg - 1500.0) / 500.0,
            self.vehicle.throttle_actual,
            self.vehicle.brake_actual,
            self.previous_command,
            (p.drag_area_m2 - 0.66) / 0.18,
            (p.rolling_resistance - 0.0125) / 0.0045,
            (p.max_power_w / 1000.0 - 105.0) / 30.0,
            (p.max_brake_force_n - 9000.0) / 2200.0,
        ], dtype=np.float32)
        if self.sensor_noise_std > 0:
            # Observation noise is added to measured channels, not the simulator state.
            vals[:4] += self.np_random.normal(0.0, self.sensor_noise_std, size=4).astype(np.float32)
        return np.clip(vals, -1.0, 1.0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if GYMNASIUM_AVAILABLE:
            super().reset(seed=seed)
        elif seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.step_count = 0
        self.params, self.grade_pct, self.mass_kg = self._sample_params()
        self.vehicle = LongitudinalVehicle(self.params, self.dt_s)
        target_range = self.sim.get("target_speed_mps", [7.0, 25.0])
        self.target_speed_mps = float(self.np_random.uniform(*target_range))
        self.target_speed_mps = min(self.target_speed_mps, self.max_speed - 1.0)
        # Balance acceleration and braking experience. Earlier versions always
        # initialized below target, starving the replay buffer of overspeed states.
        low_speed_range = self.sim.get("initial_speed_mps", [0.0, 5.0])
        near_target_prob = float(self.sim.get("initial_speed_near_target_probability", 0.65))
        if self.np_random.random() < near_target_prob:
            offset_range = self.sim.get("initial_speed_target_offset_mps", [-5.0, 5.0])
            initial_speed = float(np.clip(self.target_speed_mps + self.np_random.uniform(*offset_range),
                                          0.0, self.max_speed - 0.5))
        else:
            initial_speed = float(self.np_random.uniform(*low_speed_range))
        self.target_rate_mps2 = 0.0
        self.vehicle.reset(initial_speed)
        self.previous_acceleration = 0.0
        self.previous_action = int(np.argmin(np.abs(ACTION_LEVELS)))
        self.previous_command = 0.0
        info = {"mass_kg": self.mass_kg, "road_grade_pct": self.grade_pct,
                "target_speed_mps": self.target_speed_mps, "initial_speed_mps": initial_speed,
                "vehicle_parameters": self.params.to_dict(), "regime": self.regime}
        return self._observation(), info

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer in [0, {len(ACTION_LEVELS)-1}]")
        return self._step_command(float(ACTION_LEVELS[int(action)]), int(action))

    def _step_command(self, u: float, action_index: int):
        assert self.vehicle is not None
        u = float(np.clip(u, -1.0, 1.0))
        previous_speed_error = self.target_speed_mps - self.vehicle.speed_mps
        out = self.vehicle.step(u, self.grade_pct)
        speed_error = self.target_speed_mps - out["speed_mps"]
        acceleration = out["acceleration_mps2"]
        jerk = (acceleration - self.previous_acceleration) / self.dt_s

        # Dimensionless reward terms. Coefficients are explicit design choices,
        # not empirically validated human-comfort or safety thresholds.
        error_n = speed_error / self.max_speed
        accel_n = acceleration / max(self.params.max_accel_mps2, self.params.max_decel_mps2)
        jerk_n = jerk / 20.0
        overspeed_n = max(0.0, -speed_error) / self.max_speed
        effort_n = abs(u)
        command_delta = u - self.previous_command
        previous_phi = -abs(previous_speed_error) / self.max_speed
        next_phi = -abs(speed_error) / self.max_speed
        reward_gamma = float(self.sim.get("reward_gamma", 0.99))
        potential_shaping = float(self.sim.get("potential_shaping_scale", 3.0)) * (
            reward_gamma * next_phi - previous_phi
        )
        terms = {
            "tracking_cost": 2.0 * abs(error_n),
            "acceleration_cost": 0.02 * accel_n**2,
            "jerk_cost": 0.02 * jerk_n**2,
            "actuation_cost": 0.01 * effort_n**2,
            "command_change_cost": 0.015 * command_delta**2,
            "overspeed_cost": 0.50 * overspeed_n,
            "potential_shaping_reward": potential_shaping,
        }
        reward = -float(sum(v for k, v in terms.items() if k != "potential_shaping_reward")) + potential_shaping
        self.previous_acceleration = acceleration
        self.previous_action = int(action_index)
        self.previous_command = u
        self.step_count += 1
        terminated = False  # This task has no terminal goal/failure state.
        truncated = self.step_count >= self.episode_steps
        info = {
            **out, **terms,
            "target_speed_mps": self.target_speed_mps,
            "speed_error_mps": speed_error,
            "absolute_error_mps": abs(speed_error),
            "jerk_mps3": jerk,
            "signed_command": u,
            "reward": reward,
            "mass_kg": self.mass_kg,
            "road_grade_pct": self.grade_pct,
            "step": self.step_count,
        }
        self.last_info = info
        return self._observation(), reward, terminated, truncated, info

    def close(self):
        return None


class VehicleContinuousSpeedEnv(VehicleSpeedEnv):
    """Continuous signed-command adapter used for baseline controller evaluation."""
    def __init__(self, config: dict | None = None, regime: str = "train"):
        super().__init__(config=config, regime=regime)
        self.action_space = spaces.Box(low=np.asarray([-1.0], dtype=np.float32),
                                       high=np.asarray([1.0], dtype=np.float32),
                                       shape=(1,), dtype=np.float32)

    def step(self, action):
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (1,) or not self.action_space.contains(arr):
            raise ValueError("Continuous action must be a float32 array with shape (1,) in [-1, 1]")
        u = float(arr[0])
        action_index = int(np.argmin(np.abs(ACTION_LEVELS - u)))
        return self._step_command(u, action_index)
