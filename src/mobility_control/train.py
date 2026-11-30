"""Seeded Double-DQN training loop with explicit time-limit bootstrapping."""
from __future__ import annotations
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from .agent import DoubleDQNAgent
from .env import VehicleSpeedEnv, ACTION_LEVELS, OBSERVATION_NAMES


def train_one(seed: int, cfg: dict, output_dir: Path):
    sim_cfg = cfg["simulation"]
    agent_cfg = cfg["agent"]
    exp_cfg = cfg["experiment"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = VehicleSpeedEnv(cfg, regime="train")
    obs, _ = env.reset(seed=seed)
    agent = DoubleDQNAgent(len(obs), env.action_space.n, agent_cfg, seed)
    episodes = int(exp_cfg["training_episodes_per_seed"])
    total_steps = episodes * int(sim_cfg["episode_steps"])
    warmup = int(agent_cfg["learning_starts"])
    freq = int(agent_cfg["train_frequency"])
    decay_steps = int(agent_cfg["epsilon_decay_steps"])
    eps_start = float(agent_cfg["epsilon_start"])
    eps_end = float(agent_cfg["epsilon_end"])
    rows = []
    global_step = 0
    started = time.time()

    for ep in range(episodes):
        obs, reset_info = env.reset(seed=seed * 10_000 + ep)
        done = False
        episode_return = 0.0
        errors = []
        jerks = []
        while not done:
            frac = min(1.0, global_step / max(1, decay_steps))
            epsilon = eps_start + frac * (eps_end - eps_start)
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            # Gymnasium time-limit truncation is not an MDP terminal; bootstrap through it.
            agent.replay.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            episode_return += reward
            errors.append(info["absolute_error_mps"])
            jerks.append(info["jerk_mps3"])
            global_step += 1
            done = terminated or truncated
            if global_step >= warmup and global_step % freq == 0:
                agent.optimize()
        rows.append({
            "seed": seed, "episode": ep + 1, "return": episode_return,
            "mae_mps": float(np.mean(errors)), "rms_jerk_mps3": float(np.sqrt(np.mean(np.square(jerks)))),
            "epsilon_end": epsilon, "steps": len(errors),
            "mass_kg": reset_info["mass_kg"], "grade_pct": reset_info["road_grade_pct"],
            "target_speed_mps": reset_info["target_speed_mps"],
        })
        if (ep + 1) % 100 == 0:
            print(f"seed={seed} episode={ep+1}/{episodes} return={episode_return:.3f} "
                  f"MAE={np.mean(errors):.3f} m/s epsilon={epsilon:.3f}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / f"training_seed_{seed}.csv", index=False)
    np.save(output_dir / f"loss_seed_{seed}.npy", np.asarray(agent.loss_history, dtype=np.float32))
    metadata = {
        "algorithm": "Double DQN", "seed": seed, "training_episodes": episodes,
        "environment_steps": global_step, "gradient_updates": agent.gradient_steps,
        "observation_names": OBSERVATION_NAMES, "action_levels": ACTION_LEVELS.tolist(),
        "gamma": agent.gamma, "wall_time_seconds": time.time() - started,
        "device": str(agent.device),
    }
    agent.save(output_dir / f"double_dqn_seed_{seed}.pt", metadata)
    env.close()
    return agent, frame, metadata
