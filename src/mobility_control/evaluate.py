"""Held-out evaluation, baseline tuning and paired scenario statistics."""
from __future__ import annotations
import numpy as np
import pandas as pd

from .env import VehicleSpeedEnv, VehicleContinuousSpeedEnv, ACTION_LEVELS
from .controllers import pd_command, pd_policy, bang_bang_command, coast_command


def run_episode(env: VehicleSpeedEnv, policy, seed: int, controller: str,
                policy_seed: int | str = "baseline"):
    obs, reset_info = env.reset(seed=seed)
    rows = []
    done = False
    while not done:
        action = policy(obs)
        # Preserve continuous float32 actions for controllers; the discrete DQN
        # is explicitly mapped to the same signed-command interface for evaluation.
        if isinstance(action, (np.ndarray, list, tuple)):
            action = np.asarray(action, dtype=np.float32)
            action_index = int(np.argmin(np.abs(ACTION_LEVELS - float(action[0]))))
        else:
            action = int(action)
            action_index = action
        obs, reward, terminated, truncated, info = env.step(action)
        info["action_index"] = action_index
        rows.append(info)
        done = terminated or truncated
    d = pd.DataFrame(rows)
    err = d["speed_error_mps"].to_numpy(dtype=float)
    speed = d["speed_mps"].to_numpy(dtype=float)
    accel = d["acceleration_mps2"].to_numpy(dtype=float)
    jerk = d["jerk_mps3"].to_numpy(dtype=float)
    cmd = d["signed_command"].to_numpy(dtype=float)
    distance_km = float(d["distance_m"].iloc[-1] / 1000.0)
    propulsion_wh = float(d["propulsion_energy_j"].sum() / 3600.0)
    brake_wh = float(d["dissipated_brake_energy_j"].sum() / 3600.0)
    within = np.abs(err) <= 1.0
    settling = np.nan
    # First time at which all remaining samples remain inside the 1 m/s band.
    suffix = np.logical_and.accumulate(within[::-1])[::-1]
    idx = np.flatnonzero(suffix)
    if len(idx):
        settling = float(idx[0] * env.dt_s)
    changes = int(np.sum(np.abs(np.diff(np.sign(cmd))) > 0))
    metrics = {
        "regime": env.regime, "controller": controller, "policy_seed": str(policy_seed),
        "scenario_seed": int(seed), "target_speed_mps": reset_info["target_speed_mps"],
        "mass_kg": reset_info["mass_kg"], "road_grade_pct": reset_info["road_grade_pct"],
        "mae_mps": float(np.mean(np.abs(err))),
        "rmse_mps": float(np.sqrt(np.mean(err ** 2))),
        "p95_abs_error_mps": float(np.quantile(np.abs(err), 0.95)),
        "max_abs_error_mps": float(np.max(np.abs(err))),
        "overspeed_fraction": float(np.mean(err < -0.5)),
        "within_1mps_fraction": float(np.mean(within)),
        "settling_time_s": settling,
        "rms_acceleration_mps2": float(np.sqrt(np.mean(accel ** 2))),
        "rms_jerk_mps3": float(np.sqrt(np.mean(jerk ** 2))),
        "mean_abs_jerk_mps3": float(np.mean(np.abs(jerk))),
        "command_switches": changes,
        "propulsion_energy_proxy_wh": propulsion_wh,
        "propulsion_energy_proxy_wh_per_km": propulsion_wh / distance_km if distance_km > 1e-6 else np.nan,
        "dissipated_brake_energy_wh": brake_wh,
        "distance_km": distance_km,
        "episode_return": float(d["reward"].sum()),
        "episode_steps": int(len(d)),
    }
    d.insert(0, "time_s", np.arange(len(d)) * env.dt_s)
    return metrics, d


def tune_pd(config: dict, seeds: list[int]) -> dict:
    """Grid-search PD gains on validation seeds only; do not use the test set."""
    env = VehicleContinuousSpeedEnv(config, regime="train")
    gains = [(kp, kd) for kp in (0.08, 0.12, 0.16, 0.20, 0.24, 0.28)
             for kd in (0.04, 0.08, 0.12, 0.16, 0.20, 0.24)]
    scores = []
    for kp, kd in gains:
        returns = []
        for seed in seeds:
            metrics, _ = run_episode(env, lambda obs: pd_command(obs, kp, kd), seed, "PD")
            returns.append(metrics["episode_return"])
        scores.append({"kp": kp, "kd": kd, "validation_mean_return": float(np.mean(returns))})
    env.close()
    scores.sort(key=lambda x: x["validation_mean_return"], reverse=True)
    return {"kp": scores[0]["kp"], "kd": scores[0]["kd"], "validation_mean_return": scores[0]["validation_mean_return"],
            "grid_results": scores}


def paired_bootstrap(dqn_df: pd.DataFrame, baseline_df: pd.DataFrame,
                     metric: str, n_resamples: int, seed: int = 2026) -> dict:
    # Average across independently trained DQN policies for each matched scenario.
    # Two-way paired bootstrap: resample scenario seeds and independent DQN
    # training seeds. This captures both scenario sampling and policy-training
    # variability, rather than treating the five learned policies as one model.
    dqn_wide = dqn_df.pivot_table(index="scenario_seed", columns="policy_seed",
                                  values=metric, aggfunc="mean")
    base = baseline_df.groupby("scenario_seed")[metric].mean()
    common = sorted(set(dqn_wide.index) & set(base.index))
    dqn_wide = dqn_wide.loc[common].sort_index(axis=1)
    base_values = base.loc[common].to_numpy(dtype=float)
    policy_values = dqn_wide.to_numpy(dtype=float)
    differences = policy_values.mean(axis=1) - base_values
    rng = np.random.default_rng(seed)
    n_scenarios, n_policies = policy_values.shape
    scenario_idx = rng.integers(0, n_scenarios, size=(n_resamples, n_scenarios))
    policy_idx = rng.integers(0, n_policies, size=(n_resamples, n_policies))
    sampled_dqn = policy_values[scenario_idx[:, :, None], policy_idx[:, None, :]]
    sampled_base = base_values[scenario_idx]
    samples = (sampled_dqn.mean(axis=(1, 2)) - sampled_base.mean(axis=1))
    return {
        "metric": metric,
        "difference_definition": "DQN minus baseline; negative favours DQN for error/cost metrics",
        "n_paired_scenarios": len(common), "n_policy_training_seeds": n_policies,
        "mean_paired_difference": float(differences.mean()),
        "ci95_hierarchical_bootstrap": [float(np.quantile(samples, .025)),
                                         float(np.quantile(samples, .975))],
        "fraction_scenarios_dqn_better": float(np.mean(differences < 0)),
    }


def run_evaluation(agents: dict, config: dict, out_dir: Path, regime: str,
                   seed_start: int, n_episodes: int, pd_gains: dict):
    rows, traces = [], {}
    seeds = [seed_start + i for i in range(n_episodes)]
    for seed in seeds:
        for (controller_name, model_seed), agent in agents.items():
            env = VehicleContinuousSpeedEnv(config, regime=regime)
            if controller_name == "Double DQN":
                policy = lambda obs, a=agent: np.asarray([ACTION_LEVELS[a.act(obs, 0.0)]], dtype=np.float32)
            else:
                policy = lambda obs, a=agent: a.act(obs, deterministic=True)
            metrics, trace = run_episode(env, policy, seed, controller_name, model_seed)
            rows.append(metrics)
            if seed == seeds[0] and model_seed == sorted(
                [key[1] for key in agents if key[0] == controller_name]
            )[0]:
                traces[controller_name] = trace
            env.close()
        env = VehicleContinuousSpeedEnv(config, regime=regime)
        metrics, trace = run_episode(env, lambda obs: pd_command(obs, pd_gains["kp"], pd_gains["kd"]),
                                     seed, "Tuned PD")
        rows.append(metrics)
        if seed == seeds[0]: traces["Tuned PD"] = trace
        env.close()
        env = VehicleContinuousSpeedEnv(config, regime=regime)
        metrics, trace = run_episode(
            env,
            lambda obs: np.asarray([ACTION_LEVELS[pd_policy(obs, pd_gains["kp"], pd_gains["kd"])]],
                                    dtype=np.float32),
            seed, "Quantized PD")
        rows.append(metrics)
        if seed == seeds[0]: traces["Quantized PD"] = trace
        env.close()
        env = VehicleContinuousSpeedEnv(config, regime=regime)
        metrics, trace = run_episode(env, bang_bang_command, seed, "Bang-bang")
        rows.append(metrics)
        if seed == seeds[0]: traces["Bang-bang"] = trace
        env.close()
        env = VehicleContinuousSpeedEnv(config, regime=regime)
        metrics, trace = run_episode(env, coast_command, seed, "Coast")
        rows.append(metrics)
        if seed == seeds[0]: traces["Coast"] = trace
        env.close()
    df = pd.DataFrame(rows)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(table_dir / f"evaluation_{regime}.csv", index=False)
    for controller, trace in traces.items():
        trace.to_csv(table_dir / f"trajectory_{regime}_{controller.lower().replace(' ', '_')}.csv", index=False)

    summary = (df.groupby(["regime", "controller"])
               .agg({m: ["mean", "std"] for m in ["mae_mps", "rmse_mps", "p95_abs_error_mps",
                    "overspeed_fraction", "within_1mps_fraction", "rms_acceleration_mps2",
                    "rms_jerk_mps3", "command_switches", "propulsion_energy_proxy_wh_per_km", "episode_return"]})
               .reset_index())
    summary.to_csv(table_dir / f"summary_{regime}.csv", index=False)
    return df, traces
