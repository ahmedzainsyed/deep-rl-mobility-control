import numpy as np
import pytest
from mobility_control.env import VehicleSpeedEnv, ACTION_LEVELS, OBSERVATION_NAMES, GYMNASIUM_AVAILABLE


def test_gymnasium_style_reset_and_step_contract():
    env = VehicleSpeedEnv({"simulation": {"episode_steps": 3, "sensor_noise_std": 0.0}})
    obs, info = env.reset(seed=7)
    assert obs.shape == (len(OBSERVATION_NAMES),) == (13,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert "mass_kg" in info and "road_grade_pct" in info
    # Every randomized plant parameter is exposed as a normalized context feature.
    assert len(obs) == 13
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    result = env.step(3)
    assert len(result) == 5
    next_obs, reward, terminated, truncated, step_info = result
    assert env.observation_space.contains(next_obs)
    assert np.isfinite(reward)
    assert terminated is False and truncated is False
    assert "tracking_cost" in step_info


def test_time_limit_is_truncated_not_terminal():
    env = VehicleSpeedEnv({"simulation": {"episode_steps": 1, "sensor_noise_std": 0.0}})
    env.reset(seed=3)
    _, _, terminated, truncated, _ = env.step(3)
    assert not terminated and truncated


def test_reset_is_reproducible():
    env = VehicleSpeedEnv({"simulation": {"sensor_noise_std": 0.0}})
    obs1, info1 = env.reset(seed=123)
    obs2, info2 = env.reset(seed=123)
    np.testing.assert_allclose(obs1, obs2)
    assert info1["mass_kg"] == info2["mass_kg"]
    assert info1["road_grade_pct"] == info2["road_grade_pct"]


def test_invalid_action_raises():
    env = VehicleSpeedEnv({"simulation": {"sensor_noise_std": 0.0}})
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(99)


def test_action_map_is_symmetric_and_discrete():
    assert len(ACTION_LEVELS) == 21
    assert ACTION_LEVELS[0] == -ACTION_LEVELS[-1]
    assert ACTION_LEVELS[10] == 0


@pytest.mark.skipif(not GYMNASIUM_AVAILABLE, reason="Install Gymnasium to run its official checker")
def test_official_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env
    env = VehicleSpeedEnv({"simulation": {"sensor_noise_std": 0.0}})
    check_env(env, skip_render_check=True)


def test_continuous_env_accepts_signed_command():
    from mobility_control.env import VehicleContinuousSpeedEnv
    env = VehicleContinuousSpeedEnv({"simulation": {"episode_steps": 2, "sensor_noise_std": 0.0}})
    obs, _ = env.reset(seed=11)
    next_obs, reward, terminated, truncated, info = env.step(np.asarray([0.25], dtype=np.float32))
    assert env.observation_space.contains(next_obs)
    assert np.isfinite(reward)
    assert -1.0 <= info["signed_command"] <= 1.0
    assert not terminated and not truncated
    with pytest.raises(ValueError):
        env.step(np.asarray([2.0], dtype=np.float32))


def test_randomized_plant_parameters_are_exposed_in_context_observation():
    env = VehicleSpeedEnv({"simulation": {"sensor_noise_std": 0.0}})
    obs, info = env.reset(seed=314)
    params = info["vehicle_parameters"]
    expected_context = np.asarray([
        (params["drag_area_m2"] - 0.66) / 0.18,
        (params["rolling_resistance"] - 0.0125) / 0.0045,
        (params["max_power_w"] / 1000.0 - 105.0) / 30.0,
        (params["max_brake_force_n"] - 9000.0) / 2200.0,
    ], dtype=np.float32)
    np.testing.assert_allclose(obs[9:13], expected_context, atol=1e-6)
    assert np.all(expected_context >= -1.0) and np.all(expected_context <= 1.0)
