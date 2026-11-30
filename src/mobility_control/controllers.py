"""Interpretable non-learning baselines sharing DQN's discrete actuator set."""
from __future__ import annotations
import numpy as np
from .env import ACTION_LEVELS


def nearest_action(signed_command: float) -> int:
    return int(np.argmin(np.abs(ACTION_LEVELS - np.clip(signed_command, -1.0, 1.0))))


def pd_policy(observation: np.ndarray, kp: float, kd: float) -> int:
    # Observation indexes: speed, target, error, acceleration, grade, mass, throttle, brake, prior command.
    error_mps = float(observation[2]) * 33.33
    accel_mps2 = float(observation[3]) * 5.5
    command = kp * error_mps - kd * accel_mps2
    return nearest_action(command)


def bang_bang_policy(observation: np.ndarray) -> int:
    error_mps = float(observation[2]) * 33.33
    accel = float(observation[3]) * 5.5
    command = 1.0 if error_mps > 1.2 else 0.67 if error_mps > 0.45 else (
        -1.0 if error_mps < -1.2 else -0.67 if error_mps < -0.45 else 0.0
    )
    # Small damping around the target reduces repeated throttle/brake switching.
    if abs(error_mps) < 0.45 and abs(accel) < 0.15:
        command = 0.0
    return nearest_action(command)


def pd_command(observation: np.ndarray, kp: float, kd: float) -> np.ndarray:
    """Continuous signed command used when evaluating all methods on one action interface."""
    error_mps = float(observation[2]) * 33.33
    accel_mps2 = float(observation[3]) * 5.5
    return np.asarray([np.clip(kp * error_mps - kd * accel_mps2, -1.0, 1.0)], dtype=np.float32)


def bang_bang_command(observation: np.ndarray) -> np.ndarray:
    error_mps = float(observation[2]) * 33.33
    command = 1.0 if error_mps > 1.2 else 0.67 if error_mps > 0.45 else (
        -1.0 if error_mps < -1.2 else -0.67 if error_mps < -0.45 else 0.0
    )
    return np.asarray([command], dtype=np.float32)


def coast_command(observation: np.ndarray) -> np.ndarray:
    """Zero signed command: no requested drive or braking."""
    return np.asarray([0.0], dtype=np.float32)
